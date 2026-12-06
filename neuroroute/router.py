from dataclasses import dataclass

from neuroroute.classifier import python_expression
from neuroroute.config import Settings
from neuroroute.providers import Model, Registry
from neuroroute.schemas import Capability as Cap
from neuroroute.schemas import Classification, Level, Mode, Pathway, Request, Route
from neuroroute.selection import parse_selection


class RoutingError(RuntimeError):
    pass


@dataclass(frozen=True)
class Policy:
    pathway: Pathway
    trigger: Cap
    explanation: str


POLICY = (
    Policy(Pathway.VERIFIED, Cap.VERIFICATION, 'Risk, complexity, or an explicit verification request warrants an independent check.'),
    Policy(Pathway.RETRIEVAL, Cap.RETRIEVAL, 'The answer needs evidence from an external source.'),
    Policy(Pathway.TOOL, Cap.TOOL, 'The request contains an expression that can be evaluated directly.'),
    Policy(Pathway.REASONING, Cap.REASONING, 'The task features warrant a model with reasoning capability.'),
    Policy(Pathway.FAST, Cap.LANGUAGE, 'The request is short and has a low assessed risk.'),
)
MODEL_CAPS = {Cap.LANGUAGE, Cap.REASONING, Cap.MATH, Cap.CODING}


def select_route(
    request: Request, classification: Classification, registry: Registry, settings: Settings,
    *, escalation: str | None = None,
) -> Route:
    caps = classification.capabilities
    if request.mode == Mode.BASELINE:
        route = Route(
            pathway=Pathway.BASELINE, model='capable', retrieval=bool(request.documents),
            explanation='Fixed baseline uses the configured capable model for every request.',
        )
        require_model(registry.models['capable'], classification, settings)
        return route

    if classification.risk == Level.LOW and Cap.RETRIEVAL not in caps and parse_selection(request.prompt):
        return Route(
            pathway=Pathway.TOOL, tool='selection',
            explanation='The selection problem can be verified by enumerating all candidate combinations.',
        )

    policy = next(item for item in POLICY if item.trigger in caps)
    pathway = Pathway.VERIFIED if escalation else policy.pathway
    if pathway == Pathway.TOOL:
        tool = 'python' if python_expression(request.prompt) else 'calculator'
        return Route(pathway=pathway, tool=tool, explanation=f'{policy.explanation} Selected {tool}.')
    roles = ('fast', 'capable', 'verifier') if pathway == Pathway.FAST else ('capable', 'verifier')
    candidates = [
        model for role in roles if (model := registry.models[role]).available
        and (caps & MODEL_CAPS) <= model.capabilities and eligible(model, classification, settings)
    ]
    if not candidates:
        raise RoutingError('No configured model meets the route requirements and budget.')
    selected = min(candidates, key=lambda model: model_rank(model, classification))
    tool = None
    if Cap.TOOL in caps:
        tool = 'python' if python_expression(request.prompt) else 'calculator'
    elif Cap.WEB in caps:
        tool = 'web'
    reason = f'Escalating to independent verification after {escalation}.' if escalation else policy.explanation
    return Route(
        pathway=pathway, model=selected.role, retrieval=Cap.RETRIEVAL in caps and Cap.WEB not in caps,
        verification=pathway == Pathway.VERIFIED, tool=tool,
        explanation=f'{reason} Selected {selected.id} from available models within the route constraints.',
    )


def eligible(model: Model, classification: Classification, settings: Settings) -> bool:
    output = output_limit(classification, settings)
    input_tokens = classification.estimated_input_tokens + 128
    cost = model.cost(input_tokens, output)
    cap = settings.budget.max_cost
    return (
        model.available and input_tokens + output <= model.context
        and (cap is None or (cost is not None and cost <= cap))
    )


def require_model(model: Model, classification: Classification, settings: Settings) -> None:
    baseline = classification.model_copy(update={'expected_output_tokens': settings.budget.output_tokens})
    if not eligible(model, baseline, settings):
        raise RoutingError('The fixed model is unavailable or exceeds the context or budget limit.')


def output_limit(classification: Classification, settings: Settings) -> int:
    return min(settings.budget.output_tokens, classification.expected_output_tokens)


def model_rank(model: Model, classification: Classification) -> tuple[int, float, int]:
    cost = model.cost(classification.estimated_input_tokens, classification.expected_output_tokens)
    capability_rank = 0
    if classification.complexity != Level.LOW and model.role == 'verifier':
        capability_rank = 1
    return (capability_rank, cost if cost is not None else float('inf'), model.estimated_latency_rank)
