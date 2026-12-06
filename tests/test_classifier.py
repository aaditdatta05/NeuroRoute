import pytest

from neuroroute.classifier import classify
from neuroroute.config import Settings
from neuroroute.schemas import Capability, Level, Request, Task


@pytest.mark.parametrize(('prompt', 'documents', 'task', 'capability'), [
    ('What is an octopus?', (), Task.GENERAL, Capability.LANGUAGE),
    ('Calculate (12 + 5) * 2', (), Task.MATH, Capability.TOOL),
    ('Run Python expression: 2**5', (), Task.TOOL, Capability.TOOL),
    ('Summarize the findings.', ('report-1',), Task.DOCUMENT, Capability.RETRIEVAL),
    ('Write a Python function', (), Task.CODING, Capability.CODING),
    ('Find the latest research studies online', (), Task.RESEARCH, Capability.WEB),
])
def test_type_and_capability(prompt, documents, task, capability):
    result = classify(Request(prompt=prompt, documents=documents), Settings())
    assert result.task == task
    assert capability in result.capabilities


def test_risk_and_multiple_constraints():
    result = classify(Request(prompt='Diagnose this. Compare A? Derive B? Justify C?'), Settings())
    assert result.risk == Level.HIGH
    assert result.complexity == Level.HIGH
    assert Capability.VERIFICATION in result.capabilities
