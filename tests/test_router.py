from dataclasses import replace

import pytest

from neuroroute.classifier import classify
from neuroroute.config import BudgetLimits, Settings
from neuroroute.providers import Registry
from neuroroute.router import RoutingError, select_route
from neuroroute.schemas import Mode, Pathway, Request


@pytest.mark.parametrize(('prompt', 'documents', 'path'), [
    ('What is a tree?', (), Pathway.FAST),
    ('Compare FIFO and LIFO.', (), Pathway.REASONING),
    ('What was the conclusion?', ('report-1',), Pathway.RETRIEVAL),
    ('Calculate 2+2', (), Pathway.TOOL),
    ('Independently verify this result.', (), Pathway.VERIFIED),
])
def test_path_policy(prompt, documents, path):
    request = Request(prompt=prompt, documents=documents)
    settings = Settings()
    route = select_route(request, classify(request, settings), Registry(settings), settings)
    assert route.pathway == path
    assert route.explanation


def test_unavailability_and_context_fall_back():
    request = Request(prompt='hello')
    settings = Settings()
    registry = Registry(settings)
    classification = classify(request, settings)
    registry.models['fast'] = replace(registry.models['fast'], available=False)
    assert select_route(request, classification, registry, settings).model == 'capable'
    registry.models['fast'] = replace(registry.models['fast'], available=True, context=128)
    assert select_route(request, classification, registry, settings).model == 'capable'


def test_budget_and_fixed_model():
    request = Request(prompt='hello')
    settings = Settings(budget=BudgetLimits(max_cost=0.001))
    registry = Registry(settings)
    classification = classify(request, settings)
    registry.models['fast'] = replace(registry.models['fast'], input_price=100, output_price=100)
    registry.models['capable'] = replace(registry.models['capable'], input_price=1, output_price=1)
    assert select_route(request, classification, registry, settings).model == 'capable'
    registry.models['capable'] = replace(registry.models['capable'], available=False)
    with pytest.raises(RoutingError):
        select_route(request.model_copy(update={'mode': Mode.BASELINE}), classification, registry, settings)
