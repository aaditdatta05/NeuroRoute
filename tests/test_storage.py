from concurrent.futures import ThreadPoolExecutor

from neuroroute.schemas import Event, Request, Status, Trace
from neuroroute.storage import Store


def test_concurrent_writes_survive_reopening(tmp_path):
    path = tmp_path / 'traces.db'
    store = Store(path)
    traces = [
        Trace(request=Request(prompt=f'Request {index}'), provider='mock', events=[
            Event(component='Classification', status=Status.COMPLETED),
            Event(component='Model', status=Status.RUNNING),
        ])
        for index in range(16)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(store.save, traces))
    traces[0].events[1].status = Status.FAILED
    store.save(traces[0])
    store.engine.dispose()

    reopened = Store(path)
    assert len(reopened.recent()) == 16
    assert len(reopened.recent(5)) == 5
    for trace in traces:
        assert reopened.get(trace.id) == trace
    assert reopened.get('unknown') is None
