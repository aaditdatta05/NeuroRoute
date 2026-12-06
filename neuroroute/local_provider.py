import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter

from neuroroute.config import Settings
from neuroroute.providers import Model, ProviderError, Reply


LOCAL_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix='local-model')
DEFAULT_REVISIONS = {
    'HuggingFaceTB/SmolLM2-135M-Instruct': '12fd25f77366fa6b3b4b768ec3050bf629380bac',
    'HuggingFaceTB/SmolLM2-360M-Instruct': 'a10cc1512eabd3dde888204e902eca88bddb4951',
}


class LocalProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.models = {}
        self.revisions: dict[str, str] = {}

    def warm(self, models: list[Model]) -> None:
        for model in models:
            LOCAL_POOL.submit(self._load, model.id).result()

    def _load(self, model_id: str):
        if model_id in self.models:
            return self.models[model_id]
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.set_num_threads(self.settings.local_cpu_threads)
            revision = self.settings.local_model_revision or DEFAULT_REVISIONS.get(model_id, 'main')
            options = {
                'cache_dir': str(self.settings.model_cache), 'revision': revision,
                'trust_remote_code': False,
            }

            def load_pair(offline):
                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=offline, **options)
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, local_files_only=offline, use_safetensors=True, **options
                ).eval()
                return tokenizer, model

            try:
                tokenizer, model = load_pair(True)
            except OSError:
                if self.settings.local_model_offline:
                    raise
                tokenizer, model = load_pair(False)
            self.revisions[model_id] = getattr(model.config, '_commit_hash', None) or revision
            self.models[model_id] = (tokenizer, model)
            return self.models[model_id]
        except (ImportError, OSError, ValueError, RuntimeError):
            raise ProviderError('Could not load the local language model. Check model ID, cached weights, and dependencies.') from None

    async def generate(
        self, model: Model, instructions: str, prompt: str, output_limit: int, timeout: float
    ) -> Reply:
        loop = asyncio.get_running_loop()
        stop = Event()
        deadline = perf_counter() + timeout
        try:
            return await loop.run_in_executor(
                LOCAL_POOL, self._generate, model, instructions, prompt, output_limit, deadline, stop
            )
        finally:
            stop.set()

    def _generate(
        self, spec: Model, instructions: str, prompt: str, limit: int, deadline: float, stop: Event
    ) -> Reply:
        import torch
        from transformers import StoppingCriteria

        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop.is_set() or perf_counter() >= deadline

        if stop.is_set() or perf_counter() >= deadline:
            raise TimeoutError('Local model deadline reached.')
        tokenizer, model = self._load(spec.id)
        if stop.is_set() or perf_counter() >= deadline:
            raise TimeoutError('Local model deadline reached.')
        messages = [{'role': 'system', 'content': instructions}, {'role': 'user', 'content': prompt}]
        data = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt'
        )
        input_tokens = data['input_ids'].shape[-1]
        if input_tokens + limit > spec.context:
            raise ProviderError('Input and output ceiling exceed this local model context.')
        with torch.inference_mode():
            result = model.generate(
                **data, max_new_tokens=limit, do_sample=False, stopping_criteria=[Deadline()]
            )
        if stop.is_set() or perf_counter() >= deadline:
            raise TimeoutError('Local model deadline reached.')
        generated = result[0, input_tokens:]
        return Reply(
            text=tokenizer.decode(generated, skip_special_tokens=True).strip(),
            input_tokens=input_tokens, output_tokens=generated.shape[-1],
        )
