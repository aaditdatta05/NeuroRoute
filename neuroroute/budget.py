from time import perf_counter

from neuroroute.config import BudgetLimits
from neuroroute.providers import Model, Reply
from neuroroute.schemas import Usage


class BudgetError(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    return max(1, (len(text.encode('utf-8')) + 3) // 4)


class Budget:
    def __init__(self, limits: BudgetLimits, usage: Usage):
        self.limits = limits
        self.usage = usage
        self.started = perf_counter()

    def remaining(self) -> float:
        seconds = self.limits.seconds - (perf_counter() - self.started)
        if seconds <= 0:
            raise TimeoutError('Execution deadline reached.')
        return seconds

    def reserve(self, model: Model, instructions: str, prompt: str, output_limit: int) -> int:
        self.remaining()
        if self.usage.model_calls >= self.limits.model_calls:
            raise BudgetError('Model-call limit reached.')
        estimated_input = estimate_tokens(instructions) + estimate_tokens(prompt) + 24
        if estimated_input + output_limit > model.context:
            raise BudgetError('The prepared input exceeds the estimated model context limit.')
        cap = self.limits.max_cost
        reservation = model.cost(estimated_input, output_limit)
        current = self.usage.estimated_cost
        if cap is not None and (reservation is None or current is None or current + reservation > cap):
            raise BudgetError('The next call exceeds the estimated cost limit.')
        self.usage.model_calls += 1
        return estimated_input

    def record(self, model: Model, estimated_input: int, reply: Reply | None, output_limit: int) -> None:
        if reply is None:
            estimate_output = output_limit
            actual_input = actual_output = None
        else:
            estimate_output = estimate_tokens(reply.text)
            actual_input, actual_output = reply.input_tokens, reply.output_tokens
        input_tokens = actual_input if actual_input is not None else estimated_input
        output_tokens = actual_output if actual_output is not None else estimate_output
        self.usage.estimated_tokens |= actual_input is None or actual_output is None
        self.usage.input_tokens += input_tokens
        self.usage.output_tokens += output_tokens
        cost = model.cost(input_tokens, output_tokens)
        if cost is None or self.usage.estimated_cost is None:
            self.usage.estimated_cost = None
        else:
            self.usage.estimated_cost += cost
