from pydantic import ValidationError
import pytest

from neuroroute.config import BudgetLimits, Settings
from neuroroute.schemas import Request, Trace


@pytest.mark.parametrize('prompt', ['', '  ', 'x' * 24001])
def test_invalid_prompts(prompt):
    with pytest.raises(ValidationError):
        Request(prompt=prompt)


@pytest.mark.parametrize('kwargs', [{'seconds': 0}, {'model_calls': 0}, {'max_cost': -1}])
def test_invalid_budget(kwargs):
    with pytest.raises(ValidationError):
        BudgetLimits(**kwargs)


def test_settings_precedence_and_secret_exclusion(tmp_path, monkeypatch):
    env = tmp_path / '.env'
    env.write_text('NEUROROUTE_API_KEY=example\nNEUROROUTE_BUDGET_MODEL_CALLS=2\n')
    monkeypatch.setenv('NEUROROUTE_BUDGET_MODEL_CALLS', '3')
    settings = Settings.from_env(env)
    assert settings.budget.model_calls == 3
    assert 'api_key' not in settings.model_dump()
    assert 'example' not in repr(settings)


def test_trace_round_trip():
    trace = Trace(request=Request(prompt='Hello'), provider='mock')
    assert Trace.model_validate_json(trace.model_dump_json()) == trace
