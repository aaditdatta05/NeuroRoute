from pathlib import Path

from streamlit.testing.v1 import AppTest

from neuroroute.retrieval import SentenceEncoder
from neuroroute.schemas import Mode, Pathway
from neuroroute.ui import graph_for


def test_all_pages_and_calculator_request(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROROUTE_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('NEUROROUTE_PROVIDER', 'mock')
    monkeypatch.setattr(SentenceEncoder, 'encode', lambda self, texts: [[1.0, 0.0] for _ in texts])
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=15).run()
    assert not app.exception
    assert any('No requests recorded' in item.value for item in app.info)

    app.switch_page('pages/playground.py').run()
    assert not app.exception
    app.text_area[0].set_value('Calculate (12 + 5) * 2')
    app.button[0].click().run()
    assert not app.exception
    assert any(item.value == '34' for item in app.markdown)
    service, _, _ = app.session_state['page_context']
    trace = service.store.get(app.session_state['last_trace'])
    assert trace.usage.tool_calls == 1
    assert sum('fillcolor=' in line for line in graph_for(trace).body) == len(trace.events)

    app.radio[0].set_value(Mode.BASELINE)
    app.button[0].click().run()
    assert not app.exception
    assert service.store.model_usage('mock') == {'mock-capable': 1}

    app.switch_page('pages/overview.py').run()
    assert not app.exception
    assert app.metric[0].value == '2'
    for path, title in [('execution_graph', 'Execution Graph'), ('analytics', 'Routing Analytics')]:
        app.switch_page(f'pages/{path}.py').run()
        assert not app.exception
        assert app.title[0].value == title

    app.switch_page('pages/benchmarks.py').run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(service.store.recent_benchmarks()) == 1

    app.switch_page('pages/settings.py').run()
    assert not app.exception
    app.slider[0].set_value(0.8)
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state['settings'].quality_threshold == 0.8


def test_playground_upload_persists_the_selected_source(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROROUTE_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('NEUROROUTE_PROVIDER', 'mock')
    monkeypatch.setattr(SentenceEncoder, 'encode', lambda self, texts: [[1.0, 0.0] for _ in texts])
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py').run()
    app.switch_page('pages/playground.py').run()
    app.file_uploader[0].upload('atlas.txt', b'Atlas releases September 9.', 'text/plain')
    app.text_area[0].set_value('When does Atlas release?')
    app.button[0].click().run()
    assert not app.exception
    service, _, _ = app.session_state['page_context']
    trace = service.store.get(app.session_state['last_trace'])
    assert trace.routes[0].pathway == Pathway.RETRIEVAL
    assert trace.sources[0].name == 'atlas.txt'
    app.button(key='replay_alternate_route').click().run()
    assert not app.exception
    replay = service.store.get(app.session_state['playground_replay_trace'])
    assert replay.request.mode == Mode.BASELINE
    assert replay.request.documents == trace.request.documents
    assert replay.request.prompt == trace.request.prompt
    assert replay.sources == trace.sources
    assert len(service.store.recent()) == 2


def test_puzzle_replay_and_edited_limit(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROROUTE_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('NEUROROUTE_PROVIDER', 'mock')
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=15).run()
    app.switch_page('pages/playground.py').run()
    app.button(key='load_selection_puzzle').click().run()
    assert not app.exception
    puzzle = app.text_area(key='playground_prompt').value
    assert 'weight limit of 7' in puzzle
    app.form_submit_button[0].click().run()
    assert not app.exception
    app.button(key='replay_alternate_route').click().run()
    assert not app.exception
    service, _, _ = app.session_state['page_context']
    adaptive = service.store.get(app.session_state['last_trace'])
    baseline = service.store.get(app.session_state['playground_replay_trace'])
    assert 'A + B' in adaptive.answer and 'C + D' in adaptive.answer
    assert adaptive.usage.model_calls == 0 and baseline.usage.model_calls == 1
    assert [metric.value for metric in app.metric if metric.label == 'Model calls'] == ['0', '1']
    app.run()
    assert not app.exception and len(service.store.recent()) == 2

    app.text_area(key='playground_prompt').set_value(puzzle.replace('limit of 7', 'limit of 6'))
    app.form_submit_button[0].click().run()
    assert not app.exception
    changed = service.store.get(app.session_state['last_trace'])
    assert 'Maximum value: 13' in changed.answer
    assert app.session_state.get('playground_replay_trace') is None
