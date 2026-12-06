import asyncio
from dataclasses import replace

from neuroroute.budget import Budget, BudgetError
from neuroroute.config import BudgetLimits, Settings
from neuroroute.executor import Executor
from neuroroute.providers import Registry, Reply, TransientProviderError
from neuroroute.schemas import Pathway, Request, Status, Usage
from neuroroute.storage import Store
import pytest


@pytest.mark.parametrize(('prompt', 'path', 'model'), [
    ('What is a tree?', Pathway.FAST, 'fast'),
    ('Compare FIFO and LIFO.', Pathway.REASONING, 'capable'),
])
def test_basic_pipeline_records_model_and_eval(tmp_path, prompt, path, model):
    store = Store(tmp_path / 'traces.db')
    result = Executor(Settings(), store).run(Request(prompt=prompt))
    assert result.routes[0].pathway == path
    assert result.routes[0].model == model
    assert result.status == Status.COMPLETED
    assert result.usage.model_calls == 1
    assert result.usage.estimated_tokens
    assert result.usage.estimated_cost is None
    assert store.get(result.id) == result


class Scripted:
    def __init__(self, replies):
        self.replies = iter(replies)

    async def generate(self, model, instructions, prompt, output_limit, timeout):
        return Reply(text=next(self.replies), input_tokens=20, output_tokens=5)


def test_escalation_and_verification(tmp_path):
    settings = Settings(quality_threshold=0.85)
    registry = Registry(settings)
    registry.provider = Scripted(['Draft answer', 'Updated answer', 'PASS'])
    executor = Executor(settings, Store(tmp_path / 'traces.db'), registry)
    trace = executor.run(Request(prompt='What is an oak?'))
    assert trace.usage.escalations == 1
    assert trace.usage.model_calls == 3
    assert trace.assessment.verification is True
    assert trace.status == Status.COMPLETED
    assert trace.usage.input_tokens == 60
    assert not trace.usage.estimated_tokens


def test_call_limit_prevents_escalation(tmp_path):
    settings = Settings(quality_threshold=0.85, budget=BudgetLimits(model_calls=1))
    trace = Executor(settings, Store(tmp_path / 'traces.db')).run(Request(prompt='What is oak?'))
    assert trace.status == Status.UNCERTAIN
    assert trace.usage.model_calls == 1
    assert trace.usage.escalations == 0


def test_budget_reservation_and_reconciliation():
    limits = BudgetLimits(max_cost=0.001)
    usage = Usage()
    budget = Budget(limits, usage)
    model = replace(Registry(Settings()).models['fast'], input_price=1, output_price=10)
    with pytest.raises(BudgetError):
        budget.reserve(model, 'go', 'hello', 200)
    assert usage.model_calls == 0
    estimate = budget.reserve(model, 'go', 'hello', 10)
    budget.record(model, estimate, Reply(text='answer', input_tokens=12, output_tokens=4), 10)
    assert usage.estimated_cost == pytest.approx(52 / 1_000_000)


class Slow:
    async def generate(self, model, instructions, prompt, output_limit, timeout):
        await asyncio.Event().wait()


def test_timeout_persists_terminal_state(tmp_path):
    settings = Settings(budget=BudgetLimits(seconds=0.15))
    registry = Registry(settings)
    registry.provider = Slow()
    store = Store(tmp_path / 'traces.db')
    trace = Executor(settings, store, registry).run(Request(prompt='hello'))
    assert trace.status == Status.TIMED_OUT
    assert store.get(trace.id) == trace


def test_external_cancellation_persists_terminal_state(tmp_path):
    settings = Settings()
    registry = Registry(settings)
    store = Store(tmp_path / 'traces.db')

    async def cancel():
        started = asyncio.Event()

        class Cancellable:
            async def generate(self, model, instructions, prompt, output_limit, timeout):
                started.set()
                await asyncio.Event().wait()

        registry.provider = Cancellable()
        task = asyncio.create_task(Executor(settings, store, registry).execute(Request(prompt='hello')))
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())
    trace = store.get(store.recent()[0].id)
    assert trace.status == Status.CANCELLED
    assert trace.events[-1].status == Status.CANCELLED


def test_calculator_uses_numeric_result_without_a_model_call(tmp_path):
    settings = Settings(provider='openai-compatible', budget=BudgetLimits(max_cost=0))
    trace = Executor(settings, Store(tmp_path / 'traces.db')).run(Request(prompt='Calculate (5+7)*3'))
    assert trace.answer == '36'
    assert trace.status == Status.COMPLETED
    assert trace.usage.tool_calls == 1
    assert trace.usage.model_calls == 0


def test_transient_retry_consumes_model_budget(tmp_path):
    class Flaky:
        calls = 0

        async def generate(self, model, instructions, prompt, output_limit, timeout):
            self.calls += 1
            if self.calls == 1:
                raise TransientProviderError('Temporary failure.')
            return Reply(text='Recovered', input_tokens=15, output_tokens=2)

    settings = Settings(budget=BudgetLimits(model_calls=2, retries=1))
    registry = Registry(settings)
    registry.provider = Flaky()
    trace = Executor(settings, Store(tmp_path / 'traces.db'), registry).run(Request(prompt='Hello'))
    assert trace.answer == 'Recovered'
    assert trace.usage.retries == 1
    assert trace.usage.model_calls == 2
    assert [event.status for event in trace.events if event.component.startswith('Model')] == [
        Status.FAILED, Status.COMPLETED,
    ]
