from dataclasses import dataclass, field
from typing import Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from neuroroute.config import Settings
from neuroroute.schemas import Capability


class ProviderError(RuntimeError):
    pass


class TransientProviderError(ProviderError):
    pass


@dataclass(frozen=True)
class Model:
    role: str
    id: str
    provider: str
    context: int
    capabilities: frozenset[Capability]
    input_price: float | None
    output_price: float | None
    available: bool
    estimated_latency_rank: int
    modalities: tuple[str, ...] = field(default=('text',))

    def cost(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.input_price is None or self.output_price is None:
            return None
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000


class Reply(BaseModel):
    text: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class Provider(Protocol):
    async def generate(
        self, model: Model, instructions: str, prompt: str, output_limit: int, timeout: float
    ) -> Reply: ...


class MockProvider:
    async def generate(
        self, model: Model, instructions: str, prompt: str, output_limit: int, timeout: float
    ) -> Reply:
        return Reply(text=f'Deterministic mock response from {model.id}.')


class CompatibleProvider:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    async def generate(
        self, model: Model, instructions: str, prompt: str, output_limit: int, timeout: float
    ) -> Reply:
        key = self.settings.api_key
        if not key:
            raise ProviderError('Set NEUROROUTE_API_KEY to enable the live provider.')
        url = str(self.settings.endpoint).rstrip('/') + '/chat/completions'
        payload = {
            'model': model.id,
            'messages': [{'role': 'system', 'content': instructions}, {'role': 'user', 'content': prompt}],
            'max_completion_tokens': output_limit,
        }
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
                response = await client.post(
                    url, json=payload, headers={'Authorization': f'Bearer {key.get_secret_value()}'}
                )
                response.raise_for_status()
                result = response.json()
            usage = result.get('usage') or {}
            return Reply(
                text=result['choices'][0]['message']['content'],
                input_tokens=usage.get('prompt_tokens'),
                output_tokens=usage.get('completion_tokens'),
            )
        except httpx.TimeoutException:
            raise TimeoutError('The model provider timed out.') from None
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            kind = TransientProviderError if status == 429 or status >= 500 else ProviderError
            raise kind(f'Model provider returned HTTP {status}.') from None
        except httpx.RequestError:
            raise TransientProviderError('Could not reach the model provider.') from None
        except (KeyError, IndexError, AttributeError, TypeError, ValidationError, ValueError):
            raise ProviderError('The model provider returned an invalid response.') from None


class Registry:
    def __init__(self, settings: Settings):
        self.is_mock = settings.provider == 'mock'
        if settings.provider == 'local':
            from neuroroute.local_provider import LocalProvider

            self.provider: Provider = LocalProvider(settings)
        else:
            self.provider = MockProvider() if self.is_mock else CompatibleProvider(settings)
        language = frozenset({Capability.LANGUAGE})
        reasoning = language | {Capability.REASONING, Capability.MATH, Capability.CODING}
        capabilities = {
            'fast': language,
            'capable': reasoning,
            'verifier': reasoning | {Capability.VERIFICATION},
        }
        self.models: dict[str, Model] = {}
        for rank, (role, supported) in enumerate(capabilities.items()):
            model_id = getattr(settings, f'{role}_model')
            context = settings.fast_context if role == 'fast' else settings.capable_context
            if settings.provider == 'local' and model_id == f'mock-{role}':
                size = '360M' if role == 'capable' else '135M'
                model_id = f'HuggingFaceTB/SmolLM2-{size}-Instruct'
                context = min(context, 8192)
            hosted = settings.provider == 'openai-compatible'
            input_price = getattr(settings, f'{role}_input_price') if hosted else None
            output_price = getattr(settings, f'{role}_output_price') if hosted else None
            available = not hosted or (bool(settings.api_key) and not model_id.startswith('mock-'))
            self.models[role] = Model(
                role, model_id, settings.provider, context, supported, input_price, output_price,
                available, rank,
            )
