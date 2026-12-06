from pydantic import BaseModel

from neuroroute.schemas import Capability, Task


DATASET_VERSION = '1.0.1'
SELECTION_PROMPT = (
    'Independently verify this optimization puzzle. Pick exactly two different items to maximize value '
    'under a total weight limit of 7. A has weight 4 and value 8, B has weight 3 and value 6, '
    'C has weight 2 and value 5, and D has weight 5 and value 9. Explain ties.'
)


class Case(BaseModel):
    id: str
    prompt: str
    expected_task: Task
    capabilities: tuple[Capability, ...]
    criteria: tuple[tuple[str, ...], ...] = ()
    reference: str
    expected_number: float | None = None
    document: str | None = None
    needs_citation: bool = False


CASES = (
    Case(id='simple', prompt='What is the capital of Japan? Answer briefly.',
         expected_task=Task.GENERAL, capabilities=(Capability.LANGUAGE,),
         criteria=(('Tokyo',),), reference='Tokyo'),
    Case(id='math', prompt='Calculate (12 + 5) * 2',
         expected_task=Task.MATH, capabilities=(Capability.REASONING, Capability.MATH, Capability.TOOL),
         reference='34', expected_number=34),
    Case(id='coding',
         prompt='Write a Python function named is_even that returns whether an integer is divisible by two.',
         expected_task=Task.CODING, capabilities=(Capability.CODING, Capability.REASONING),
         criteria=(('def is_even',), ('% 2', '%2'), ('== 0', '==0')),
         reference='def is_even(n): return n % 2 == 0'),
    Case(id='document', prompt='What is the launch date for the Atlas project in the supplied document?',
         expected_task=Task.DOCUMENT, capabilities=(Capability.RETRIEVAL,),
         document='The Atlas project will launch on September 9. A retrospective is scheduled for October 14.',
         criteria=(('September 9', '9 September', 'Sep 9'),), needs_citation=True, reference='September 9 with citation'),
    Case(id='research',
         prompt='In research studies, why can correlation fail to establish causation? Discuss one source of bias.',
         expected_task=Task.RESEARCH, capabilities=(Capability.REASONING,),
         criteria=(('confound', 'third variable', 'common cause'), ('causation', 'causal', 'cause')),
         reference='A confounding variable may influence both variables and create a noncausal association.'),
    Case(id='tool', prompt='Run Python expression: sum([4, 8, 12])',
         expected_task=Task.TOOL, capabilities=(Capability.TOOL,), reference='24', expected_number=24),
    Case(id='complex', prompt=SELECTION_PROMPT,
         expected_task=Task.GENERAL, capabilities=(Capability.REASONING, Capability.VERIFICATION),
         criteria=(('a and b', 'a+b', 'a + b', 'a, b'), ('c and d', 'c+d', 'c + d', 'c, d'), ('14',)),
         reference='A+B and C+D each weigh 7 and yield value 14. Both are optimal.'),
)
