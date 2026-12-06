import pytest

from neuroroute.benchmark import BenchmarkRun, grade, relative_gain, run_benchmark
from neuroroute.benchmark_cases import CASES
from neuroroute.config import Settings
from neuroroute.schemas import Mode, Pathway, Request, Trace
from neuroroute.service import NeuroRoute


class Encoder:
    def encode(self, texts):
        return [[float('atlas' in text.lower()), 0.5] for text in texts]


@pytest.mark.parametrize(('answer', 'correct'), [
    ('12 + 5 = 17\n17 * 2 = 34', True),
    ('**Final answer: 17 * 2 = 34**', True),
    ('17 * 2 = 35', False),
    ('34 or 35', False),
    ('The result is not 34.', False),
])
def test_numeric_grade_accepts_final_equation_result(answer, correct):
    case = next(case for case in CASES if case.id == 'math')
    trace = Trace(request=Request(prompt=case.prompt), provider='mock', answer=answer)
    assert grade(case, trace) == [correct]


def test_paired_runs_use_same_inputs_record_failures_and_reopen(tmp_path):
    settings = Settings(data_dir=tmp_path)
    service = NeuroRoute(settings, Encoder())
    run = run_benchmark(service, settings, 2)
    assert len(run.results) == len(CASES) * 4
    for index in range(0, len(run.results), 2):
        first, second = run.results[index:index + 2]
        assert first.case_id == second.case_id
        assert first.trace.request.prompt == second.trace.request.prompt
        assert first.trace.request.documents == second.trace.request.documents
        assert {first.mode, second.mode} == set(Mode)
        baseline = first if first.mode == Mode.BASELINE else second
        assert baseline.trace.routes[0].pathway == Pathway.BASELINE
        assert baseline.trace.routes[0].model == 'capable'
    assert run.results[0].mode != run.results[len(CASES) * 2].mode
    adaptive = run.summary(Mode.ADAPTIVE)
    assert adaptive.runs == len(CASES) * 2
    assert adaptive.total_cost is None
    assert adaptive.success_rate == 3 / len(CASES)
    solved = [item for item in run.results if item.mode == Mode.ADAPTIVE and item.case_id == 'complex']
    assert all(item.passed and item.trace.usage.model_calls == 0 for item in solved)
    assert run.summary(Mode.BASELINE).success_rate == 0
    assert relative_gain(None, None) is None
    assert relative_gain(10, 7) == 0.3
    service.store.engine.dispose()
    reopened = NeuroRoute(settings, Encoder()).store.recent_benchmarks()
    assert BenchmarkRun.model_validate_json(reopened[0]) == run
