import asyncio
import hashlib
import json
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import PurePath
from threading import Lock
from typing import Protocol

from sqlalchemy import Column, LargeBinary, String, Table, select
from sqlalchemy.dialects.sqlite import insert

from neuroroute.config import Settings
from neuroroute.schemas import Source
from neuroroute.storage import Store, metadata
from neuroroute.tools import Tool, ToolError, ToolInput, ToolOutput


indices = Table(
    'document_indices', metadata,
    Column('id', String, primary_key=True),
    Column('fingerprint', String, nullable=False),
    Column('sources', String, nullable=False),
    Column('faiss_index', LargeBinary, nullable=False),
)
RETRIEVAL_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='retrieval')


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]): ...


class SentenceEncoder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.lock = Lock()

    def encode(self, texts: Sequence[str]):
        with self.lock:
            if self.model is None:
                from sentence_transformers import SentenceTransformer

                options = dict(revision=self.settings.embedding_revision, cache_folder=str(self.settings.model_cache),
                               trust_remote_code=False, device='cpu')
                try:
                    self.model = SentenceTransformer(self.settings.embedding_model, local_files_only=True, **options)
                except OSError:
                    if self.settings.embedding_offline:
                        raise
                    self.model = SentenceTransformer(self.settings.embedding_model, **options)
            return self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def extract(name: str, body: bytes) -> list[tuple[int | None, str]]:
    if not body or len(body) > 10_000_000:
        raise ToolError('Upload a non-empty file no larger than 10 MB.')
    extension = PurePath(name).suffix.lower()
    if extension in {'.txt', '.md'}:
        try:
            return [(None, body.decode('utf-8-sig'))]
        except UnicodeError:
            raise ToolError('TXT and Markdown uploads must be UTF-8.') from None
    if extension == '.pdf':
        from pypdf import PdfReader

        try:
            reader = PdfReader(BytesIO(body))
            if reader.is_encrypted or len(reader.pages) > 100:
                raise ToolError('Upload an unencrypted PDF with at most 100 pages.')
            return [(number, page.extract_text() or '') for number, page in enumerate(reader.pages, 1)]
        except ToolError:
            raise
        except Exception:
            raise ToolError('Could not extract text from the PDF.') from None
    raise ToolError('Upload a PDF, TXT, or Markdown file.')


def chunk(text: str, size: int, overlap: int) -> list[str]:
    clean = re.sub(r'\s+', ' ', text).strip()
    result = []
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(' ', end - min(80, (size - overlap) // 2), end)
            if boundary > start + overlap:
                end = boundary
        result.append(clean[start:end].strip())
        if end == len(clean):
            break
        start = end - overlap
    return result


class Documents:
    def __init__(self, settings: Settings, store: Store, encoder: Encoder | None = None):
        self.settings = settings
        self.store = store
        self.encoder = encoder or SentenceEncoder(settings)
        self.fingerprint = json.dumps([
            settings.embedding_model, settings.embedding_revision, settings.chunk_chars, settings.chunk_overlap,
        ])
        indices.create(store.engine, checkfirst=True)

    def ingest(self, name: str, body: bytes) -> str:
        import faiss

        name = PurePath(name.replace('\\', '/')).name[:240]
        identity = hashlib.sha256(name.encode() + b'\0' + self.fingerprint.encode() + b'\0' + body).hexdigest()
        with self.store.engine.connect() as connection:
            if connection.scalar(select(indices.c.id).where(indices.c.id == identity)):
                return identity
        sources = []
        for page, text in extract(name, body):
            for item in chunk(text, self.settings.chunk_chars, self.settings.chunk_overlap):
                if len(sources) >= 1000:
                    raise ToolError('This document exceeds 1,000 text chunks.')
                sources.append(Source(id=f'D{identity[:12]}-{len(sources) + 1}', name=name, text=item, page=page))
        if not sources:
            raise ToolError('No extractable text was found. Scanned PDFs require OCR before upload.')
        vectors = self._vectors([item.text for item in sources])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        with self.store.engine.begin() as connection:
            connection.execute(insert(indices).values(
                id=identity, fingerprint=self.fingerprint,
                sources=json.dumps([item.model_dump() for item in sources], ensure_ascii=False),
                faiss_index=faiss.serialize_index(index).tobytes(),
            ).on_conflict_do_nothing(index_elements=['id']))
        return identity

    def search(self, query: str, document_ids: tuple[str, ...], count: int = 4) -> list[Source]:
        import faiss
        import numpy as np

        if not document_ids:
            return []
        with self.store.engine.connect() as connection:
            rows = connection.execute(select(indices).where(indices.c.id.in_(set(document_ids)))).all()
        if len(rows) != len(set(document_ids)) or any(row.fingerprint != self.fingerprint for row in rows):
            raise ToolError('A selected document is missing or needs indexing with the current settings.')
        vector = self._vectors([query[:3000]])
        results = []
        for row in rows:
            index = faiss.deserialize_index(np.frombuffer(row.faiss_index, dtype=np.uint8))
            scores, positions = index.search(vector, min(count, index.ntotal))
            chunks = json.loads(row.sources)
            for score, position in zip(scores[0], positions[0], strict=True):
                if position >= 0 and score >= self.settings.retrieval_threshold:
                    results.append(Source.model_validate({**chunks[position], 'relevance': float(score)}))
        return sorted(results, key=lambda item: (-item.relevance, item.id))[:count]

    def as_tool(self) -> Tool:
        async def retrieve(data: ToolInput) -> ToolOutput:
            loop = asyncio.get_running_loop()
            try:
                sources = await loop.run_in_executor(RETRIEVAL_POOL, self.search, data.text, data.documents)
            except ToolError:
                raise
            except Exception:
                raise ToolError('Document search failed. Check embedding model availability.') from None
            return ToolOutput(sources=sources)

        return Tool('Search selected document indexes for relevant excerpts.', retrieve)

    def _vectors(self, texts: Sequence[str]):
        import faiss
        import numpy as np

        try:
            vectors = np.ascontiguousarray(self.encoder.encode(texts), dtype=np.float32)
        except Exception:
            raise ToolError('Embedding failed. Check that the configured model is available.') from None
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ToolError('Embedding provider returned invalid vectors.')
        faiss.normalize_L2(vectors)
        return vectors
