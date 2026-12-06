import asyncio

import pytest

from neuroroute.evaluation import assess
from neuroroute.schemas import Source, Status
from neuroroute.tools import ToolError, ToolInput, ToolRegistry, interpret


@pytest.mark.parametrize('expression', [
    'open("secret")', '__import__("os")', '(1).__class__', '[i for i in [1]]',
    '2**999999', '1/0', '9' * 513,
])
def test_arithmetic_interpreter_rejects_unsafe_inputs(expression):
    with pytest.raises(ToolError):
        interpret(expression, aggregates=True)


def test_calculator_validation():
    registry = ToolRegistry()
    calc = asyncio.run(registry.invoke('calculator', ToolInput(text='(12 + 5) * 2')))
    assert calc.output.value == 34
    assert assess('34', threshold=0.65, tool=calc).status == Status.COMPLETED
    assert assess('35', threshold=0.65, tool=calc).status == Status.UNCERTAIN
    python = asyncio.run(registry.invoke('python', ToolInput(text='sum([4, 8, 12])')))
    assert python.output.value == 24


def test_evidence_and_verifier_are_independent_signals():
    evidence = [Source(id='Dabc-1', name='Report', text='Revenue increased by 6%.')]
    result = assess('It increased by 6%. [Dabc-1]', threshold=0.65, evidence_required=True,
                    verification_required=True, verification=False, sources=evidence)
    assert result.evidence_coverage == 1
    assert result.verification is False
    assert result.status == Status.UNCERTAIN
    result = assess('6% [D123-1]', threshold=0.65, evidence_required=True, sources=evidence)
    assert result.evidence_coverage == 0
    assert result.status == Status.UNCERTAIN
