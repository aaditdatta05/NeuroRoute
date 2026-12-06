from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Task(StrEnum):
    GENERAL = 'general'
    MATH = 'math'
    CODING = 'coding'
    RESEARCH = 'research'
    DOCUMENT = 'document'
    DATA = 'data'
    INFORMATION = 'information'
    TOOL = 'tool'
    MULTIMODAL = 'multimodal'


class Level(StrEnum):
    LOW = 'low'
    MEDIUM = 'medium'
    HIGH = 'high'


class Capability(StrEnum):
    LANGUAGE = 'language'
    REASONING = 'reasoning'
    RETRIEVAL = 'retrieval'
    CODING = 'coding'
    MATH = 'math'
    TOOL = 'tool'
    VERIFICATION = 'verification'
    WEB = 'web'


class Pathway(StrEnum):
    FAST = 'fast'
    REASONING = 'reasoning'
    RETRIEVAL = 'retrieval'
    TOOL = 'tool'
    VERIFIED = 'verified'
    BASELINE = 'baseline'


class Mode(StrEnum):
    ADAPTIVE = 'adaptive'
    BASELINE = 'baseline'


class Status(StrEnum):
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    SKIPPED = 'skipped'
    ESCALATED = 'escalated'
    UNCERTAIN = 'uncertain'
    TIMED_OUT = 'timed_out'
    CANCELLED = 'cancelled'


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=24000)
    mode: Mode = Mode.ADAPTIVE
    documents: tuple[str, ...] = Field(default=(), max_length=20)

    @field_validator('documents')
    @classmethod
    def valid_document_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value or len(value) > 128 for value in values):
            raise ValueError('Invalid document ID')
        return values


class Classification(BaseModel):
    task: Task
    complexity: Level
    risk: Level
    capabilities: frozenset[Capability]
    estimated_input_tokens: int = Field(gt=0)
    expected_output_tokens: int = Field(gt=0)
    required_context: tuple[str, ...] = ()
    budget_tier: Level
    routing_confidence: float = Field(ge=0, le=1)


class Route(BaseModel):
    pathway: Pathway
    model: str | None = None
    explanation: str
    retrieval: bool = False
    verification: bool = False
    tool: str | None = None


class Source(BaseModel):
    id: str
    name: str
    text: str
    page: int | None = None
    relevance: float | None = None
    url: str | None = None


class Assessment(BaseModel):
    status: Status
    answer_confidence: float = Field(ge=0, le=1)
    evidence_coverage: float | None = Field(default=None, ge=0, le=1)
    verification: bool | None = None
    findings: list[str] = Field(default_factory=list)


class Usage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    escalations: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    estimated_cost: float | None = 0.0
    estimated_tokens: bool = False


class Event(BaseModel):
    component: str
    status: Status
    duration_ms: float = Field(default=0, ge=0)
    input_summary: str = ''
    output_summary: str = ''
    error: str | None = None


class Trace(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    request: Request
    provider: str
    status: Status = Status.RUNNING
    classification: Classification | None = None
    routes: list[Route] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    answer: str = ''
    assessment: Assessment | None = None
    sources: list[Source] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = Field(default=0, ge=0)
    error: str | None = None
