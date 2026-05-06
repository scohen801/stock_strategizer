"""RAG store: ingest + query roundtrip, fail-safe degradation, idempotent
re-ingest. Uses the deterministic FakeEmbedding so tests run offline."""
from pathlib import Path

import pytest

from infra.rag import FakeEmbedding, RAGStore


@pytest.fixture
def rag(tmp_path: Path):
    return RAGStore(persist_dir=tmp_path / "chroma",
                    embedding_function=FakeEmbedding())


def test_empty_collection_returns_no_results(rag):
    assert not rag.has_chunks("nobody")
    assert rag.query("nobody", "anything", k=3) == []


def test_ingest_and_query_roundtrip(rag):
    docs = [
        {"text": "The first principle is to know yourself before the market. "
                 "Self-knowledge precedes any meaningful investment thesis.",
         "source": "p1.txt"},
        {"text": "The second principle is to know the market structure. "
                 "Understanding flows separates the prepared from the surprised.",
         "source": "p2.txt"},
    ]
    n = rag.ingest("alpha", docs)
    assert n == 2
    assert rag.has_chunks("alpha")
    assert rag.chunk_count("alpha") == 2

    chunks = rag.query("alpha", "self knowledge", k=2)
    assert len(chunks) == 2
    sources = {c.source for c in chunks}
    assert sources == {"p1.txt", "p2.txt"}


def test_persona_isolation(rag):
    """Querying persona A must never return persona B's documents."""
    rag.ingest("alpha", [{
        "text": "alpha-only document content with enough words to pass the "
                "minimum chunk size threshold for indexing.",
        "source": "a.txt"}])
    rag.ingest("beta",  [{
        "text": "beta-only document content with enough words to pass the "
                "minimum chunk size threshold for indexing.",
        "source": "b.txt"}])
    chunks_a = rag.query("alpha", "any query")
    chunks_b = rag.query("beta",  "any query")
    assert all("alpha" in c.text for c in chunks_a)
    assert all("beta"  in c.text for c in chunks_b)


def test_re_ingest_is_idempotent(rag):
    docs = [{"text": "stable content for hashing — this paragraph has enough "
                     "characters to clear the minimum chunk threshold easily.",
             "source": "x.txt"}]
    rag.ingest("dupe", docs)
    rag.ingest("dupe", docs)
    rag.ingest("dupe", docs)
    assert rag.chunk_count("dupe") == 1


def test_long_document_chunks_into_pieces(tmp_path: Path):
    rag = RAGStore(persist_dir=tmp_path / "chroma",
                   embedding_function=FakeEmbedding())
    long_text = "\n\n".join([
        ("This is paragraph " + str(i) + ". " * 30)
        for i in range(20)
    ])
    n = rag.ingest("longy", [{"text": long_text, "source": "long.txt"}])
    assert n > 1
    assert rag.chunk_count("longy") == n


def test_ingest_files_reads_directory(tmp_path: Path):
    rag = RAGStore(persist_dir=tmp_path / "chroma",
                   embedding_function=FakeEmbedding())
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.txt").write_text(
        "Corpus document A: principles, philosophy, and the discipline of "
        "considered decisions made over long time horizons."
    )
    (d / "b.txt").write_text(
        "Corpus document B: a second voice, equally insightful, focused on "
        "the structural humility required by capital allocators."
    )
    n = rag.ingest_files("voice", sorted(d.glob("*.txt")))
    assert n == 2
    chunks = rag.query("voice", "principles", k=2)
    assert len(chunks) == 2


def test_query_handles_collection_with_no_results_for_query(rag):
    rag.ingest("agent", [{
        "text": "exact text match here — padded to clear the minimum chunk "
                "size threshold so the embedding pipeline has something to work with.",
        "source": "z.txt"}])
    # k larger than collection size — should still return what's available.
    chunks = rag.query("agent", "anything", k=10)
    assert len(chunks) == 1
