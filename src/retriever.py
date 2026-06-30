"""
retriever.py
Step 2 — Semantic retriever: embeds a query and fetches top-K chunks
from the FAISS vector store, with optional metadata filtering.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))  # ensure sibling modules resolve

from typing import List, Optional

import numpy as np

from build_index import FAISSVectorStore, Embedder, FAISS_INDEX_FILE, METADATA_FILE
from pdf_extractor import Chunk

# ── Singleton loader ──────────────────────────────────────────────────────────
_store: Optional[FAISSVectorStore] = None
_embedder: Optional[Embedder] = None


def get_retriever(
    index_path: Path = FAISS_INDEX_FILE,
    meta_path: Path = METADATA_FILE,
) -> tuple[FAISSVectorStore, Embedder]:
    """Lazy-load the FAISS store and embedder (shared across calls)."""
    global _store, _embedder
    if _store is None:
        _store = FAISSVectorStore.load(index_path, meta_path)
    if _embedder is None:
        _embedder = Embedder()
    return _store, _embedder


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    k: int = 5,
    source_filter: Optional[List[str]] = None,
) -> List[dict]:
    """
    Retrieve top-K chunks relevant to `query`.

    Args:
        query:         Natural language question.
        k:             Number of chunks to return.
        source_filter: Optional list of PDF filenames to restrict search to.

    Returns:
        List of dicts: [{chunk: Chunk, score: float}, ...]
        Sorted by descending cosine similarity score.
    """
    store, embedder = get_retriever()

    # Over-fetch if we need to filter by source
    fetch_k = k * 4 if source_filter else k
    query_vec = embedder.embed_query(query)
    results = store.search(query_vec, k=min(fetch_k, store.index.ntotal))

    if source_filter:
        results = [r for r in results if r["chunk"].source in source_filter]

    return results[:k]


def format_context(results: List[dict], max_chars: int = 4000) -> str:
    """
    Format retrieved chunks into a single context string for the prompt.
    Each chunk is prefixed with its source and page number.
    Truncates at max_chars to avoid overwhelming the LLM context window.
    """
    parts = []
    total_chars = 0

    for i, r in enumerate(results, 1):
        chunk: Chunk = r["chunk"]
        header = f"[Source {i}: {chunk.source}, Page {chunk.page}]"
        body = chunk.text.strip()
        entry = f"{header}\n{body}"

        if total_chars + len(entry) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 200:  # only add if meaningfully long
                parts.append(entry[:remaining] + "…")
            break

        parts.append(entry)
        total_chars += len(entry) + 2  # +2 for the separator

    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    # Quick smoke test
    query = "What is the attention mechanism in transformers?"
    results = retrieve(query, k=3)
    print(f"Query: {query}\n")
    for r in results:
        print(f"Score: {r['score']:.4f} | {r['chunk'].source} p{r['chunk'].page}")
        print(f"  {r['chunk'].text[:200]}...")
        print()