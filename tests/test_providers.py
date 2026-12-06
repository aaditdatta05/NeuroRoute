import asyncio

import httpx
import pytest

from neuroroute.config import Settings
from neuroroute.providers import CompatibleProvider, ProviderError, Registry


def test_mock_is_deterministic_and_separate():
    registry = Registry(Settings())
    model = registry.models['fast']
    first = asyncio.run(registry.provider.generate(model, '', 'hello', 100, 1))
    second = asyncio.run(registry.provider.generate(model, '', 'hello', 100, 1))
    assert first == second
    assert 'mock' in first.text
    assert model.cost(1, 1) is None


def test_live_adapter_maps_usage_and_redacts_error_details():
    settings = Settings(provider='openai-compatible', api_key='demo-key', capable_model='model')
    model = Registry(settings).models['capable']

    def respond(request):
        assert request.url.path == '/v1/chat/completions'
        assert request.headers['Authorization'] == 'Bearer demo-key'
        return httpx.Response(200, json={
            'choices': [{'message': {'content': 'Answer'}}],
            'usage': {'prompt_tokens': 12, 'completion_tokens': 3},
        })

    adapter = CompatibleProvider(settings, httpx.MockTransport(respond))
    reply = asyncio.run(adapter.generate(model, 'help', 'prompt', 100, 1))
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ('Answer', 12, 3)

    failing = CompatibleProvider(settings, httpx.MockTransport(
        lambda request: httpx.Response(401, text='demo-key')
    ))
    with pytest.raises(ProviderError, match=r'^Model provider returned HTTP 401\.$'):
        asyncio.run(failing.generate(model, '', 'prompt', 100, 1))


def test_live_models_require_explicit_configuration():
    assert not Registry(Settings(provider='openai-compatible')).models['capable'].available


def test_local_provider_resolves_distinct_execution_models():
    registry = Registry(Settings(provider='local'))
    assert registry.models['capable'].id != registry.models['fast'].id
    assert registry.models['capable'].id != registry.models['verifier'].id
    assert registry.models['capable'].available
    assert registry.models['capable'].cost(10, 10) is None
