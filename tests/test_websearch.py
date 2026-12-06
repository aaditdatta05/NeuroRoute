import asyncio

import httpx
from pydantic import SecretStr

from neuroroute.schemas import Status
from neuroroute.tools import ToolInput, ToolRegistry
from neuroroute.websearch import brave_search


def test_web_search_normalizes_citations_and_handles_http_failure():
    def respond(request):
        assert request.headers['X-Subscription-Token'] == 'example'
        assert request.url.params['q'] == 'Recent Atlas changes'
        return httpx.Response(200, json={'web': {'results': [
            {'title': 'Atlas', 'url': 'https://example.com/atlas', 'description': '<b>Atlas</b> changes &amp; dates'},
            {'title': 'Ignore', 'url': 'file:///example', 'description': 'Unexpected URL'},
        ]}})

    registry = ToolRegistry()
    query = ToolInput(text='Recent Atlas changes')
    registry.tools['web'] = brave_search(SecretStr('example'), httpx.MockTransport(respond))
    result = asyncio.run(registry.invoke('web', query))
    assert result.status == Status.COMPLETED
    source, = result.output.sources
    assert source.id.startswith('W')
    assert source.text == 'Atlas changes & dates'

    registry.tools['web'] = brave_search(SecretStr('example'), httpx.MockTransport(
        lambda request: httpx.Response(500, text='example')
    ))
    assert asyncio.run(registry.invoke('web', query)).status == Status.FAILED

    def time_out(request):
        raise httpx.ReadTimeout('timed out', request=request)

    registry.tools['web'] = brave_search(SecretStr('example'), httpx.MockTransport(time_out))
    timed_out = asyncio.run(registry.invoke('web', query))
    assert timed_out.status == Status.FAILED
    assert timed_out.error == 'Web search timed out.'
