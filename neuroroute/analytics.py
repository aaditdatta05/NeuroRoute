import statistics
from collections import defaultdict
from dataclasses import dataclass

from neuroroute.schemas import Status, Trace


@dataclass(frozen=True)
class Metrics:
    count: int
    latency_ms: float | None
    cost: float | None
    quality: float | None
    escalation_rate: float | None
    success_rate: float | None


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def summarize(traces: list[Trace]) -> Metrics:
    finished = [trace for trace in traces if trace.status != Status.RUNNING]
    costs = [trace.usage.estimated_cost for trace in finished]
    return Metrics(
        count=len(finished),
        latency_ms=mean([trace.latency_ms for trace in finished]),
        cost=sum(costs) if costs and all(cost is not None for cost in costs)
        and all(trace.provider != 'mock' for trace in finished) else None,
        quality=mean([trace.assessment.answer_confidence for trace in finished if trace.assessment]),
        escalation_rate=mean([float(trace.usage.escalations > 0) for trace in finished]),
        success_rate=mean([float(trace.status == Status.COMPLETED) for trace in finished]),
    )


def by_path(traces: list[Trace]) -> dict[str, list[Trace]]:
    groups = defaultdict(list)
    for trace in traces:
        groups[trace.routes[0].pathway.value if trace.routes else 'unrouted'].append(trace)
    return dict(groups)
