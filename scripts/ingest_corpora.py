"""One-time ingest of every persona's corpus into ChromaDB.

Run from the project root:
    python -m scripts.ingest_corpora              # all personas
    python -m scripts.ingest_corpora warren ray   # only those

Idempotent — re-running is a no-op for chunks already present (chunk IDs
are sha256 of the text). Embeddings come from text-embedding-3-small unless
no OPENAI_API_KEY is set, in which case it falls back to FakeEmbedding (the
RAG pipeline still works, just not as semantically rich).
"""
from __future__ import annotations

import sys
from pathlib import Path

from infra.config import REPO_ROOT, get_settings
from infra.rag import RAGStore


PERSONA_DIRS = {
    "warren": REPO_ROOT / "data/corpora/warren",
    "cathie": REPO_ROOT / "data/corpora/cathie",
    "ray":    REPO_ROOT / "data/corpora/ray",
    "jim":    REPO_ROOT / "data/corpora/jim",
    "reddit": REPO_ROOT / "data/corpora/reddit",
}


def main(argv: list[str]) -> int:
    settings = get_settings()
    chroma_dir = settings.paths.cache_dir / "chroma"
    rag = RAGStore(persist_dir=chroma_dir, settings=settings)

    targets = argv[1:] or list(PERSONA_DIRS.keys())
    bad = [p for p in targets if p not in PERSONA_DIRS]
    if bad:
        print(f"unknown persona(s): {bad}; valid: {list(PERSONA_DIRS)}", file=sys.stderr)
        return 1

    print(f"Embedding into Chroma at {chroma_dir}\n")
    grand_total = 0
    for persona in targets:
        d = PERSONA_DIRS[persona]
        files = sorted(p for p in d.glob("*.txt"))
        if not files:
            print(f"  {persona:<8} no .txt files in {d}, skipping")
            continue
        n = rag.ingest_files(persona, files)
        size = rag.chunk_count(persona)
        grand_total += n
        print(f"  {persona:<8} {len(files)} docs -> {n} chunks ingested "
              f"(collection size now: {size})")

    print(f"\nTotal new/updated chunks: {grand_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
