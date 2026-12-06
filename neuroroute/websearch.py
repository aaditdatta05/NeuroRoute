import hashlib
import html
import re
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from neuroroute.schemas import Source
from neuroroute.tools import Tool, ToolError, ToolInput, ToolOutput


def brave_search(key: SecretStr, transport: httpx.AsyncBaseTransport | None = None) -> Tool:
    async def search(data: ToolInput) -> ToolOutput:
        query = ' '.join(data.text.split()[:50])[:400]
        try:
            async with httpx.AsyncClient(timeout=8, transport=transport) as client:
                response = await client.get(
                    'https://api.search.brave.com/res/v1/web/search',
                    params={'q': query, 'count': 5, 'safesearch': 'moderate'},
                    headers={'X-Subscription-Token': key.get_secret_value()},
                )
                response.raise_for_status()
            results = (response.json().get('web') or {}).get('results', [])
            sources = []
            for item in results[:5]:
                url = item['url']
                parsed = urlsplit(url)
                if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
                    continue
                text = html.unescape(re.sub(r'<[^>]*>', '', item.get('description', ''))).strip()
                if text:
                    identity = hashlib.sha256(url.encode()).hexdigest()[:12]
                    sources.append(Source(id=f'W{identity}', name=item['title'][:200], text=text[:900], url=url))
            return ToolOutput(sources=sources)
        except httpx.TimeoutException:
            raise ToolError('Web search timed out.') from None
        except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError):
            raise ToolError('Web search provider failed or returned an invalid response.') from None

    return Tool('Search the web and return attributed snippets.', search)
