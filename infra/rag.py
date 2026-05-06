"""Per-persona RAG store backed by ChromaDB.

Each persona has its own Chroma collection (`persona_<name>`). Documents are
chunked and embedded once at ingest time; runtime queries return the top-k
nearest chunks.

Embedding function defaults to OpenAI text-embedding-3-small. Tests can
inject a deterministic FakeEmbedding to run offline.

The store is fail-safe: if a persona has no collection yet, query() returns []
so BaseAgent can degrade gracefully to "no RAG context for this turn".
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from infra.config import Settings
from infra.logger import RunLogger


COLLECTION_PREFIX = "persona_"
DEFAULT_K = 3
MAX_CHUNK_CHARS = 1400
MIN_CHUNK_CHARS = 80


@dataclass
class Chunk:
    text: str
    source: str
    distance: float


class FakeEmbedding:
    """Deterministic, content-derived embedding for offline tests.
    Produces a 16-dim vector seeded by SHA-256 of the input string.

    Implements the subset of chromadb.EmbeddingFunction the runtime calls:
        __call__(input)        — used at ingest (.add / .upsert)
        embed_query(input)     — used at query (.query)
        name(), is_legacy()    — Chroma's introspection hooks
    """

    @staticmethod
    def name() -> str:
        return "fake_embedding"

    def is_legacy(self) -> bool:
        return False

    def __call__(self, input) -> list[list[float]]:
        if isinstance(input, str):
            input = [input]
        return [self._embed(s) for s in input]

    def embed_query(self, input) -> list[list[float]]:
        # Chroma's rust binding expects Sequence[Sequence[float]] for query
        # embeddings, so wrap in the same list-of-lists shape as __call__.
        if isinstance(input, str):
            input = [input]
        return [self._embed(s) for s in input]

    def _embed(self, s: str) -> list[float]:
        h = hashlib.sha256(s.encode("utf-8")).digest()
        # 16 floats in [-1, 1] derived from the digest bytes.
        return [((b / 255.0) * 2.0 - 1.0) for b in h[:16]]


class RAGStore:
    def __init__(
        self,
        persist_dir: Path,
        settings: Settings | None = None,
        logger: RunLogger | None = None,
        embedding_function=None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.logger = logger
        self._client = None
        self._embed = embedding_function
        self._collections: dict[str, object] = {}

    def _client_lazy(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def _embed_lazy(self):
        if self._embed is not None:
            return self._embed
        # Default: OpenAI text-embedding-3-small via the bundled helper.
        from chromadb.utils import embedding_functions
        if not self.settings or not self.settings.openai_api_key:
            # No API key — fall back to fake (lets the system keep running).
            self._embed = FakeEmbedding()
            self._log("rag_embed_fallback", level="WARNING",
                      payload={"reason": "no_openai_key", "using": "fake"})
        else:
            self._embed = embedding_functions.OpenAIEmbeddingFunction(
                api_key=self.settings.openai_api_key,
                model_name="text-embedding-3-small",
            )
        return self._embed

    def collection_name(self, persona: str) -> str:
        return COLLECTION_PREFIX + persona.lower()

    def collection(self, persona: str):
        if persona in self._collections:
            return self._collections[persona]
        client = self._client_lazy()
        col = client.get_or_create_collection(
            name=self.collection_name(persona),
            embedding_function=self._embed_lazy(),
        )
        # Cache the live handle so subsequent query()/ingest() calls share the
        # in-memory embedding-function instance (Chroma's persisted config
        # cannot reconstruct a custom EmbeddingFunction on its own).
        self._collections[persona] = col
        return col

    def has_chunks(self, persona: str) -> bool:
        try:
            return self.collection(persona).count() > 0
        except Exception:
            return False

    def chunk_count(self, persona: str) -> int:
        try:
            return self.collection(persona).count()
        except Exception:
            return 0

    def ingest_files(self, persona: str, files: Iterable[Path]) -> int:
        """Read each file, chunk it, add to the collection. Returns chunks added."""
        docs = []
        for p in files:
            text = p.read_text(encoding="utf-8").strip()
            if not text:
                continue
            docs.append({"text": text, "source": p.name})
        return self.ingest(persona, docs)

    def ingest(self, persona: str, docs: list[dict]) -> int:
        """`docs` items: {"text": str, "source": str}. Re-ingesting is idempotent
        because chunk IDs are deterministic (sha256 of text)."""
        col = self.collection(persona)
        all_ids: list[str] = []
        all_texts: list[str] = []
        all_meta: list[dict] = []
        for d in docs:
            chunks = _chunk(d["text"])
            for ch in chunks:
                cid = hashlib.sha256(ch.encode("utf-8")).hexdigest()[:24]
                all_ids.append(cid)
                all_texts.append(ch)
                all_meta.append({"source": d.get("source", "unknown"),
                                 "persona": persona})
        if not all_ids:
            return 0
        col.upsert(ids=all_ids, documents=all_texts, metadatas=all_meta)
        self._log("rag_ingest", payload={
            "persona": persona, "docs": len(docs), "chunks": len(all_ids),
            "collection": self.collection_name(persona),
        })
        return len(all_ids)

    def query(self, persona: str, text: str, k: int = DEFAULT_K) -> list[Chunk]:
        if not self.has_chunks(persona):
            return []
        col = self.collection(persona)
        try:
            res = col.query(query_texts=[text], n_results=k)
        except Exception as e:
            self._log("rag_query_error", level="WARNING",
                      payload={"persona": persona, "error": str(e)})
            return []
        out: list[Chunk] = []
        if not res or not res.get("documents") or not res["documents"][0]:
            return out
        docs = res["documents"][0]
        metas = (res.get("metadatas") or [[{} for _ in docs]])[0]
        dists = (res.get("distances") or [[0.0 for _ in docs]])[0]
        for d, m, dist in zip(docs, metas, dists):
            out.append(Chunk(text=d, source=(m or {}).get("source", "?"),
                             distance=float(dist)))
        return out

    def _log(self, event: str, **kwargs) -> None:
        if self.logger:
            self.logger.event(event, component="rag", **kwargs)


# ---- chunking ---------------------------------------------------------------

_PARA_RE = re.compile(r"\n\s*\n+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _chunk(text: str) -> list[str]:
    """Paragraph-based chunking. If a paragraph is too long, split by sentence
    and greedily pack into <= MAX_CHUNK_CHARS chunks. Drop tiny fragments."""
    paras = [p.strip() for p in _PARA_RE.split(text) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > MAX_CHUNK_CHARS:
            # flush buffer first
            if buf:
                out.append(buf.strip())
                buf = ""
            for s in _greedy_pack_sentences(p):
                out.append(s)
            continue
        if len(buf) + len(p) + 2 <= MAX_CHUNK_CHARS:
            buf = (buf + "\n\n" + p) if buf else p
        else:
            out.append(buf.strip())
            buf = p
    if buf:
        out.append(buf.strip())
    return [c for c in out if len(c) >= MIN_CHUNK_CHARS]


def _greedy_pack_sentences(text: str) -> list[str]:
    sents = _SENT_RE.split(text)
    chunks: list[str] = []
    buf = ""
    for s in sents:
        if len(buf) + len(s) + 1 <= MAX_CHUNK_CHARS:
            buf = (buf + " " + s) if buf else s
        else:
            if buf:
                chunks.append(buf.strip())
            buf = s
    if buf:
        chunks.append(buf.strip())
    return chunks
