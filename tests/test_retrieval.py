import json
from io import BytesIO

import httpx
import pytest

from neuroroute.config import BudgetLimits, Settings
from neuroroute.evaluation import date_excerpt
from neuroroute.providers import CompatibleProvider, Reply
from neuroroute.retrieval import chunk, extract
from neuroroute.schemas import Pathway, Request, Source, Status
from neuroroute.service import NeuroRoute
from neuroroute.tools import ToolError


class FixtureEncoder:
    def encode(self, texts):
        return [
            [float('atlas' in text.lower()), float('music' in text.lower()), 0.1]
            for text in texts
        ]


def test_document_formats_and_chunk_bounds():
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 10 10 Td (Atlas schedule) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    page[NameObject('/Resources')] = DictionaryObject({
        NameObject('/Font'): DictionaryObject({
            NameObject('/F1'): DictionaryObject({
                NameObject('/Type'): NameObject('/Font'),
                NameObject('/Subtype'): NameObject('/Type1'),
                NameObject('/BaseFont'): NameObject('/Helvetica'),
            }),
        }),
    })
    data = BytesIO()
    writer.write(data)

    assert extract('notes.pdf', data.getvalue()) == [(1, 'Atlas schedule')]
    assert extract('notes.TXT', b'Notes') == [(None, 'Notes')]
    assert extract('notes.md', b'# Atlas') == [(None, '# Atlas')]
    with pytest.raises(ToolError):
        extract('bad.txt', b'\xff')
    chunks = chunk('some text ' * 300, 250, 80)
    assert len(chunks) > 1 and all(len(text) <= 250 for text in chunks)


def test_persistent_index_route_and_citations(tmp_path):
    settings = Settings(data_dir=tmp_path)
    service = NeuroRoute(settings, FixtureEncoder())
    doc = service.documents.ingest('report.txt', b'Atlas releases on September 9.')
    irrelevant = service.documents.ingest('music.md', b'Music notes about tempos.')
    service.store.engine.dispose()
    service = NeuroRoute(settings, FixtureEncoder())

    sources = service.documents.search('What is the Atlas release date?', (doc, irrelevant))
    assert [source.name for source in sources] == ['report.txt']

    class Grounded:
        async def generate(self, model, instructions, prompt, output_limit, timeout):
            assert 'September 9' in prompt
            assert 'tempos' not in prompt
            assert '"id": "D1"' in prompt
            return Reply(text='September 9 [D1]')

    service.executor.registry.provider = Grounded()
    trace = service.executor.run(Request(prompt='What is the Atlas release date?', documents=(doc, irrelevant)))
    assert trace.routes[0].pathway == Pathway.RETRIEVAL
    assert trace.status == Status.COMPLETED
    assert trace.assessment.evidence_coverage == 1
    assert trace.usage.tool_calls == 1
    assert trace.answer == f'September 9 [{sources[0].id}]'

    trace = service.executor.run(Request(prompt='What is the Atlas release date?', documents=('missing',)))
    assert trace.status == Status.UNCERTAIN
    assert trace.usage.model_calls == 0
    assert any(event.error for event in trace.events)


@pytest.mark.parametrize(('reply', 'success'), [('[D1]', True), ('[D99]', False), ('NONE', False)])
def test_citation_repair_preserves_draft_and_checks_labels(tmp_path, reply, success):
    settings = Settings(data_dir=tmp_path, budget=BudgetLimits(model_calls=2))
    service = NeuroRoute(settings, FixtureEncoder())
    doc = service.documents.ingest('report.txt', b'Atlas releases on September 9.')

    class Provider:
        async def generate(self, model, instructions, prompt, output_limit, timeout):
            if output_limit == 24:
                assert 'The launch is on September 9.' in prompt
                return Reply(text=reply)
            return Reply(text='The launch is on September 9.')

    service.executor.registry.provider = Provider()
    trace = service.executor.run(Request(prompt='What does the report say about Atlas?', documents=(doc,)))
    assert trace.status == (Status.COMPLETED if success else Status.UNCERTAIN)
    expected = f'The launch is on September 9. [{trace.sources[0].id}]' if success else 'The launch is on September 9.'
    assert trace.answer == expected
    assert trace.usage.model_calls == 2
    assert trace.usage.escalations == 0


def test_hosted_transport_uses_same_citation_repair(tmp_path):
    settings = Settings(data_dir=tmp_path, provider='openai-compatible', api_key='test', capable_model='answer')
    service = NeuroRoute(settings, FixtureEncoder())
    doc = service.documents.ingest('report.txt', b'Atlas releases on September 9.')
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload)
        answer = '[D1]' if len(calls) == 2 else 'The launch is on September 9.'
        return httpx.Response(200, json={
            'choices': [{'message': {'content': answer}}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 6},
        })

    service.executor.registry.provider = CompatibleProvider(settings, httpx.MockTransport(respond))
    trace = service.executor.run(Request(prompt='What does the report say about Atlas?', documents=(doc,)))
    assert trace.status == Status.COMPLETED
    assert trace.usage.input_tokens == 40
    assert calls[1]['max_completion_tokens'] == 24
    assert trace.answer.endswith(f'[{trace.sources[0].id}]')


def test_date_repair_quotes_unique_support_without_a_second_model_call(tmp_path):
    service = NeuroRoute(Settings(data_dir=tmp_path), FixtureEncoder())
    doc = service.documents.ingest('report.txt', b'Atlas releases on September 9. Training starts October 14.')

    class Provider:
        async def generate(self, model, instructions, prompt, output_limit, timeout):
            return Reply(text='The release is on September 9. Training starts October 14.')

    service.executor.registry.provider = Provider()
    trace = service.executor.run(Request(prompt='When does Atlas release?', documents=(doc,)))
    assert trace.status == Status.COMPLETED
    assert trace.answer == f'Atlas releases on September 9. [{trace.sources[0].id}]'
    assert trace.usage.model_calls == 1

    sources = trace.sources + [Source(id='D999', name='Other', text='Atlas releases on September 15.')]
    assert date_excerpt('When does Atlas release?', 'September 9.', sources) is None
    assert date_excerpt('When does Atlas release?', 'September 19.', trace.sources) is None
    tentative = [Source(id='D99', name='Draft', text='Atlas might release on September 9.')]
    assert date_excerpt('When does Atlas release?', 'September 9.', tentative) is None
