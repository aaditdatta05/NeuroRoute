import argparse
import platform
import re
import statistics
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from neuroroute.benchmark_cases import CASES, DATASET_VERSION, Case
from neuroroute.config import Settings
from neuroroute.evaluation import CITATION, matches_number
from neuroroute.local_provider import LocalProvider
from neuroroute.providers import ProviderError
from neuroroute.schemas import Mode, Request, Status, Trace
from neuroroute.service import NeuroRoute


class CaseResult(BaseModel):
    case_id: str
    repetition: int
    order: int
    mode: Mode
    score: float
    passed: bool
    criteria: list[bool]
    trace: Trace


class Summary(BaseModel):
    runs: int
    quality: float
    success_rate: float
    avg_latency_ms: float
    median_latency_ms: float
    avg_cost: float | None
    total_cost: float | None
    escalation_rate: float


class BenchmarkRun(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_version: str = DATASET_VERSION
    provider: str
    config: dict
    runtime: dict[str, str]
    repetitions: int
    cases: tuple[Case, ...]
    results: list[CaseResult]

    def summary(self, mode: Mode) -> Summary:
        traces = [item for item in self.results if item.mode == mode]
        latency = [item.trace.latency_ms for item in traces]
        costs = [item.trace.usage.estimated_cost for item in traces]
        known = all(cost is not None for cost in costs) and self.provider != 'mock'
        return Summary(
            runs=len(traces), quality=statistics.mean(item.score for item in traces),
            success_rate=statistics.mean(item.passed for item in traces),
            avg_latency_ms=statistics.mean(latency), median_latency_ms=statistics.median(latency),
            avg_cost=statistics.mean(costs) if known else None, total_cost=sum(costs) if known else None,
            escalation_rate=statistics.mean(item.trace.usage.escalations > 0 for item in traces),
        )


def grade(case: Case, trace: Trace) -> list[bool]:
    text = re.sub(r'\s+', ' ', trace.answer.casefold())
    checks = [
        any(re.search(r'(?<!\w)' + re.escape(phrase.casefold()) + r'(?!\w)', text) for phrase in alternatives)
        for alternatives in case.criteria
    ]
    if case.expected_number is not None:
        checks.append(matches_number(trace.answer, case.expected_number))
    if case.needs_citation:
        citations = set(CITATION.findall(trace.answer))
        checks.append(bool(citations) and citations <= {item.id for item in trace.sources})
    return checks


def run_benchmark(
    service: NeuroRoute, settings: Settings, repetitions: int = 1, cases: tuple[Case, ...] = CASES,
) -> BenchmarkRun:
    if not 1 <= repetitions <= 10 or not cases:
        raise ValueError('Run a nonempty dataset between 1 and 10 times.')
    registry = service.executor.registry
    if not registry.models['capable'].available:
        raise ProviderError('Configure the capable model and provider credentials before benchmarking.')
    provider = registry.provider
    if isinstance(provider, LocalProvider):
        provider.warm(list(registry.models.values()))
    documents = {
        case.id: service.documents.ingest(f'{case.id}.txt', case.document.encode())
        for case in cases if case.document is not None
    }
    baseline_first = (Mode.BASELINE, Mode.ADAPTIVE)
    results = []
    for repetition in range(1, repetitions + 1):
        for index, case in enumerate(cases):
            modes = baseline_first if (repetition + index) % 2 else baseline_first[::-1]
            for mode in modes:
                request = Request(prompt=case.prompt, mode=mode, documents=(documents[case.id],) if case.id in documents else ())
                trace = service.executor.run(request)
                checks = grade(case, trace)
                results.append(CaseResult(
                    case_id=case.id, repetition=repetition, order=len(results) + 1, mode=mode, criteria=checks,
                    score=statistics.mean(checks) if checks else 0,
                    passed=bool(checks) and all(checks) and trace.status == Status.COMPLETED,
                    trace=trace,
                ))
    config = settings.model_dump(mode='json')
    config['resolved_models'] = {role: model.id for role, model in registry.models.items()}
    if isinstance(provider, LocalProvider):
        config['resolved_revisions'] = provider.revisions
    run = BenchmarkRun(
        provider=settings.provider, config=config, runtime=runtime_versions(),
        repetitions=repetitions, cases=cases, results=results,
    )
    service.store.save_benchmark(run.id, run.created_at.isoformat(), run.model_dump_json())
    return run


def runtime_versions() -> dict[str, str]:
    details = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ('neuroroute', 'httpx', 'faiss-cpu', 'sentence-transformers', 'transformers', 'torch'):
        try:
            details[name] = version(name)
        except PackageNotFoundError:
            continue
    return details


def relative_gain(baseline: float | None, adaptive: float | None) -> float | None:
    if baseline is None or adaptive is None or baseline <= 0:
        return None
    return (baseline - adaptive) / baseline


def main() -> None:
    parser = argparse.ArgumentParser(description='Run the NeuroRoute paired benchmark.')
    parser.add_argument('--repetitions', type=int, default=1)
    parser.add_argument('--output', type=Path, help='Write raw benchmark JSON to this path.')
    args = parser.parse_args()
    settings = Settings.from_env()
    run = run_benchmark(NeuroRoute(settings), settings, args.repetitions)
    if args.output:
        args.output.write_text(run.model_dump_json(indent=2), encoding='utf-8')
    print(f'{run.provider} run {run.id}')
    for mode in Mode:
        print(mode.value, run.summary(mode).model_dump_json())


if __name__ == '__main__':
    main()
