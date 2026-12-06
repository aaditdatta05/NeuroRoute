import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, model_validator


class BudgetLimits(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    seconds: float = Field(default=40.0, gt=0, le=300)
    model_calls: int = Field(default=4, ge=1, le=12)
    escalations: int = Field(default=1, ge=0, le=3)
    retries: int = Field(default=1, ge=0, le=3)
    max_cost: float | None = Field(default=None, ge=0)
    output_tokens: int = Field(default=1024, ge=64, le=8192)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    provider: Literal['mock', 'local', 'openai-compatible'] = 'mock'
    endpoint: HttpUrl = HttpUrl('https://api.openai.com/v1')
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    fast_model: str = Field(default='mock-fast', min_length=1)
    capable_model: str = Field(default='mock-capable', min_length=1)
    verifier_model: str = Field(default='mock-verifier', min_length=1)
    fast_context: int = Field(default=8192, ge=1024)
    capable_context: int = Field(default=32768, ge=1024)
    fast_input_price: float | None = Field(default=None, ge=0)
    fast_output_price: float | None = Field(default=None, ge=0)
    capable_input_price: float | None = Field(default=None, ge=0)
    capable_output_price: float | None = Field(default=None, ge=0)
    verifier_input_price: float | None = Field(default=None, ge=0)
    verifier_output_price: float | None = Field(default=None, ge=0)
    quality_threshold: float = Field(default=0.65, ge=0, le=1)
    fast_word_limit: int = Field(default=30, ge=3, le=200)
    retrieval_threshold: float = Field(default=0.35, ge=0, le=1)
    embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2'
    embedding_revision: str = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    embedding_offline: bool = False
    model_cache: Path = Path('.neuroroute/hf-cache/hub')
    local_model_revision: str | None = None
    local_model_offline: bool = False
    local_cpu_threads: int = Field(default=4, ge=1, le=16)
    chunk_chars: int = Field(default=750, ge=200, le=1500)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    brave_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    data_dir: Path = Path('.neuroroute')
    budget: BudgetLimits = Field(default_factory=BudgetLimits)

    @model_validator(mode='after')
    def validate_settings(self) -> 'Settings':
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError('Chunk overlap must be smaller than the chunk size.')
        if self.endpoint.username or self.endpoint.password or self.endpoint.query or self.endpoint.fragment:
            raise ValueError('Provider endpoint must omit credentials, query strings, and fragments.')
        return self

    @classmethod
    def from_env(cls, path: Path = Path('.env')) -> 'Settings':
        values = {**dotenv_values(path), **os.environ}
        fields = cls._environment_values(values, cls.model_fields, 'NEUROROUTE_')
        fields['budget'] = cls._environment_values(values, BudgetLimits.model_fields, 'NEUROROUTE_BUDGET_')
        return cls.model_validate(fields)

    @staticmethod
    def _environment_values(values: dict, fields: dict, prefix: str) -> dict[str, str]:
        return {
            field: values[key]
            for field in fields
            if (key := f'{prefix}{field.upper()}') in values and values[key] not in (None, '')
        }
