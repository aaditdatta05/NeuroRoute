import re

from neuroroute.config import Settings
from neuroroute.schemas import Capability as Cap
from neuroroute.schemas import Classification, Level, Request, Task


ARITHMETIC = re.compile(r'\(?[+-]?\d+(?:\.\d+)?(?:[\d. ()+*/%-]*\d)?\)?')
WORD = re.compile(r"[\w']+")
CATEGORY_SIGNALS = {
    Task.CODING: {'python', 'function', 'code', 'debug', 'algorithm', 'javascript', 'script'},
    Task.RESEARCH: {'research', 'studies', 'literature', 'sources', 'evidence', 'papers'},
    Task.DOCUMENT: {'document', 'attachment', 'uploaded', 'pdf', 'report'},
    Task.DATA: {'dataset', 'csv', 'correlation', 'dataframe', 'statistics', 'histogram'},
    Task.MATH: {'calculate', 'equation', 'integral', 'percent', 'probability', 'multiply', 'solve'},
    Task.INFORMATION: {'latest', 'today', 'current', 'lookup', 'recent'},
    Task.TOOL: {'execute', 'calculator', 'run', 'compute'},
    Task.MULTIMODAL: {'image', 'photo', 'screenshot', 'audio', 'video'},
}
REASONING = {'compare', 'derive', 'prove', 'evaluate', 'design', 'tradeoffs', 'justify', 'analyze'}
HIGH_RISK = {'diagnose', 'dosage', 'prescribe', 'lawsuit', 'investment', 'emergency'}
VERIFY = {'verify', 'double-check', 'independently'}
WEB = {'web', 'online', 'latest', 'today', 'current'}


def arithmetic_expression(prompt: str) -> str | None:
    text = prompt.strip().rstrip('?.=')
    text = re.sub(r'^(?:what is|calculate|compute|evaluate|use the calculator to compute)\s+', '', text, flags=re.I)
    if ARITHMETIC.fullmatch(text) and any(op in text.lstrip('+-') for op in '+-*/%'):
        return text
    return None


def python_expression(prompt: str) -> str | None:
    match = re.fullmatch(r'\s*(?:run|evaluate|execute) (?:the )?(?:python )?expression:\s*(.+?)\s*', prompt, re.I)
    return match.group(1) if match else None


def classify(request: Request, settings: Settings) -> Classification:
    words = WORD.findall(request.prompt.lower())
    vocabulary = set(words)
    arithmetic = arithmetic_expression(request.prompt)
    python = python_expression(request.prompt)
    ranked = sorted(
        ((len(vocabulary & signals), task) for task, signals in CATEGORY_SIGNALS.items()),
        key=lambda item: item[0],
        reverse=True,
    )
    strength, task = ranked[0]
    if not strength:
        task = Task.GENERAL
    if arithmetic:
        task = Task.MATH
    elif python:
        task = Task.TOOL
    elif request.documents:
        task = Task.DOCUMENT

    risk = Level.HIGH if vocabulary & HIGH_RISK else Level.LOW
    if risk == Level.LOW and vocabulary & {'legal', 'medical', 'financial', 'contract'}:
        risk = Level.MEDIUM
    constraints = request.prompt.count('\n') + request.prompt.count('?') + len(vocabulary & REASONING)
    complexity = Level.LOW
    if len(words) > settings.fast_word_limit * 3 or constraints >= 4:
        complexity = Level.HIGH
    elif len(words) > settings.fast_word_limit or constraints >= 2 or vocabulary & REASONING:
        complexity = Level.MEDIUM
    if task in {Task.CODING, Task.RESEARCH, Task.DATA, Task.DOCUMENT} and complexity == Level.LOW:
        complexity = Level.MEDIUM

    capabilities = {Cap.LANGUAGE}
    if task in {Task.MATH, Task.CODING}:
        capabilities.add(Cap.MATH if task == Task.MATH else Cap.CODING)
    if complexity != Level.LOW or task == Task.MATH:
        capabilities.add(Cap.REASONING)
    if request.documents or task == Task.DOCUMENT:
        capabilities.add(Cap.RETRIEVAL)
    elif vocabulary & WEB and task in {Task.RESEARCH, Task.INFORMATION}:
        capabilities.update({Cap.RETRIEVAL, Cap.WEB})
    if arithmetic or python:
        capabilities.add(Cap.TOOL)
    if complexity == Level.HIGH or risk != Level.LOW or vocabulary & VERIFY:
        capabilities.add(Cap.VERIFICATION)

    return Classification(
        task=task, complexity=complexity, risk=risk, capabilities=capabilities,
        estimated_input_tokens=max(1, (len(request.prompt.encode('utf-8')) + 3) // 4),
        expected_output_tokens={Level.LOW: 128, Level.MEDIUM: 512, Level.HIGH: 1024}[complexity],
        required_context=request.documents,
        budget_tier=Level.HIGH if risk == Level.HIGH else complexity,
        routing_confidence=0.9 if arithmetic or python or request.documents else min(0.8, 0.55 + 0.08 * strength),
    )
