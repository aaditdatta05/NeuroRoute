import ast
import math
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter

from pydantic import BaseModel, Field

from neuroroute.schemas import Source, Status
from neuroroute.selection import parse_selection, solve_selection


class ToolError(RuntimeError):
    pass


class ToolInput(BaseModel):
    text: str = Field(min_length=1, max_length=24000)
    documents: tuple[str, ...] = ()


class ToolOutput(BaseModel):
    value: float | int | None = None
    answer: str | None = None
    sources: list[Source] = Field(default_factory=list)


class ToolRun(BaseModel):
    name: str
    status: Status
    duration_ms: float
    output: ToolOutput | None = None
    error: str | None = None


@dataclass(frozen=True)
class Tool:
    description: str
    run: Callable[[ToolInput], Awaitable[ToolOutput]]
    input_schema: type[ToolInput] = ToolInput
    output_schema: type[ToolOutput] = ToolOutput


class ToolRegistry:
    def __init__(self):
        self.tools = {
            'calculator': Tool('Evaluate an arithmetic expression.', self.calculate),
            'python': Tool('Evaluate a bounded subset of Python expressions.', self.python),
            'selection': Tool('Find optimal selections in a bounded weight and value problem.', self.selection),
        }

    async def invoke(self, name: str, input_data: ToolInput) -> ToolRun:
        start = perf_counter()
        tool = self.tools.get(name)
        if tool is None:
            return ToolRun(name=name, status=Status.FAILED, duration_ms=0, error='Tool is not configured.')
        try:
            output = await tool.run(input_data)
        except ToolError as exc:
            return ToolRun(name=name, status=Status.FAILED,
                           duration_ms=(perf_counter() - start) * 1000, error=str(exc))
        return ToolRun(name=name, status=Status.COMPLETED, duration_ms=(perf_counter() - start) * 1000, output=output)

    @staticmethod
    async def calculate(input_data: ToolInput) -> ToolOutput:
        return ToolOutput(value=interpret(input_data.text))

    @staticmethod
    async def python(input_data: ToolInput) -> ToolOutput:
        return ToolOutput(value=interpret(input_data.text, aggregates=True))

    @staticmethod
    async def selection(input_data: ToolInput) -> ToolOutput:
        selection = parse_selection(input_data.text)
        if selection is None:
            raise ToolError('Selection problem is unsupported or exceeds tool limits.')
        return ToolOutput(answer=solve_selection(selection))


BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
AGGREGATES = {'sum': sum, 'min': min, 'max': max, 'len': len}


def interpret(expression: str, *, aggregates: bool = False) -> float | int:
    if len(expression) > 512:
        raise ToolError('Expression exceeds the 512-character limit.')
    try:
        tree = ast.parse(expression.strip(), mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ToolError('Expression exceeds the 64-node limit.')
        return _evaluate(tree.body, aggregates)
    except (ArithmeticError, SyntaxError, ValueError, RecursionError):
        raise ToolError('Invalid arithmetic expression or numeric range.') from None


def _evaluate(node: ast.AST, aggregates: bool) -> float | int:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _evaluate(node.operand, aggregates)
        value = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = (_evaluate(child, aggregates) for child in (node.left, node.right))
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ToolError('Exponent magnitude exceeds 12.')
        value = BINARY[type(node.op)](left, right)
    elif (aggregates and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in AGGREGATES and not node.keywords and len(node.args) == 1
          and isinstance(node.args[0], (ast.List, ast.Tuple))):
        values = [_evaluate(child, aggregates) for child in node.args[0].elts]
        value = AGGREGATES[node.func.id](values)
    else:
        raise ToolError('Expression uses a construct outside the arithmetic allowlist.')
    if type(value) not in (float, int) or not math.isfinite(value) or abs(value) > 1e15:
        raise ToolError('Result exceeds the supported numeric range.')
    return value
