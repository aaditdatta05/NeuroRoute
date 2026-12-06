import math
import re
from collections.abc import Sequence

from neuroroute.schemas import Assessment, Source, Status
from neuroroute.tools import ToolRun


CITATION = re.compile(r'\[((?:D|W)[0-9a-f]+(?:-\d+)?)\]', re.I)
NUMBER = r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?'
NUMERIC = re.compile(NUMBER, re.I)
EQUATION_RESULT = re.compile(rf'[\d\s.,()+*/%\-−×÷=]+\s*=\s*({NUMBER})\s*\.?', re.I)
NEGATED_RESULT = re.compile(r'\b(?:not|incorrect|wrong|never|no)\b', re.I)
DATE = re.compile(
    r'\b(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)'
    r'\s+\d{1,2}(?:,\s+\d{4})?|\d{4}-\d{2}-\d{2})\b', re.I,
)
DATE_QUERY = re.compile(r'^(?:when\b|what (?:is|was) (?:the )?[^?.!]*\bdate\b)', re.I)
TENTATIVE_DATE = re.compile(r'\b(?:not|never|may|might|could|tentative|unconfirmed|cancelled|canceled)\b', re.I)
QUERY_FILLER = {
    'when', 'what', 'the', 'does', 'did', 'was', 'will', 'would', 'date', 'for', 'from',
    'with', 'supplied', 'provided', 'document', 'report', 'source', 'file', 'project',
}
UNCERTAIN = re.compile(r"\b(?:insufficient (?:evidence|information)|cannot (?:determine|verify)|i (?:am unsure|don.t know))\b", re.I)


def matches_number(answer: str, expected: float) -> bool:
    line = answer.strip().splitlines()[-1].strip(' `*_') if answer.strip() else ''
    if NEGATED_RESULT.search(line) or re.search(r'\d\s*/\s*\d(?!.*=)', line):
        return False
    line = re.sub(r'^(?:(?:final )?(?:answer|result)\s*[:=]\s*)', '', line, flags=re.I)
    equation = EQUATION_RESULT.fullmatch(line)
    matches = [equation[1]] if equation else NUMERIC.findall(line)
    return len(matches) == 1 and math.isclose(
        float(matches[0].replace(',', '')), expected, rel_tol=1e-6, abs_tol=1e-9
    )


def date_excerpt(question: str, draft: str, sources: Sequence[Source]) -> tuple[str, str] | None:
    if not DATE_QUERY.match(question) or re.search(r'\b(?:and|or|also)\b|[.!?]\s+\S', question, re.I):
        return None
    terms = set(re.findall(r'[a-z]{3,}', question.lower())) - QUERY_FILLER
    if len(terms) < 2:
        return None
    draft_dates = {date.casefold() for date in DATE.findall(draft)}
    matches = {}
    for source in sources:
        for sentence in re.split(r'(?<=[.!?])\s+', source.text):
            dates = DATE.findall(sentence)
            if len(dates) != 1 or not all(re.search(rf'\b{term}(?:es|s|ed)?\b', sentence, re.I) for term in terms):
                continue
            matches.setdefault(sentence.casefold(), (sentence, source.id, dates[0].casefold()))
    if len(matches) == 1:
        sentence, source_id, date = next(iter(matches.values()))
        if date in draft_dates and not sentence.endswith('?') and not TENTATIVE_DATE.search(sentence):
            return sentence, source_id
    return None


def assess(
    answer: str,
    *,
    threshold: float,
    evidence_required: bool = False,
    verification_required: bool = False,
    verification: bool | None = None,
    sources: Sequence[Source] = (),
    tool: ToolRun | None = None,
) -> Assessment:
    findings: list[str] = []
    score = 0.75
    coverage = None
    if not answer.strip() or UNCERTAIN.search(answer):
        findings.append('The answer is empty or reports insufficient information.')
        score = 0.0
    if evidence_required:
        citations = set(CITATION.findall(answer))
        known = {source.id for source in sources}
        coverage = len(citations & known) / len(citations) if citations else 0.0
        if not known or not citations or coverage < 1:
            findings.append('The answer lacks valid citations for the required evidence.')
            score = min(score, 0.35)
        else:
            score = min(score + 0.1, 1.0)
    if tool is not None:
        if tool.status != Status.COMPLETED or tool.output is None:
            findings.append('A required tool failed.')
            score = 0.0
        elif tool.output.value is not None:
            if matches_number(answer, tool.output.value):
                if not findings:
                    score = 0.95
            else:
                findings.append('The answer does not match the computed result.')
                score = min(score, 0.25)
        elif tool.output.answer is not None and answer.strip() == tool.output.answer and not findings:
            score = 0.95
    if verification_required:
        if verification is True and not findings:
            score = max(score, 0.9)
        elif verification is not True:
            findings.append('Independent verification did not confirm the answer.')
            score = min(score, 0.4)
    return Assessment(
        status=Status.COMPLETED if not findings and score >= threshold else Status.UNCERTAIN,
        answer_confidence=score, evidence_coverage=coverage, verification=verification, findings=findings,
    )
