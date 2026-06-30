"""
build_index.py
Step 2 — Generate embeddings for all chunks and store them in a FAISS
vector database for efficient similarity search.

Embedding model: sentence-transformers/all-MiniLM-L6-v2
  - 384-dimensional dense vectors
  - Fast, lightweight, excellent for semantic similarity
  - Fully offline after first download

FAISS index type: IndexFlatIP (Inner Product / cosine after normalisation)
  - Exact nearest-neighbour search
  - For > 100k chunks, swap to IndexIVFFlat for speed
"""

import json
import pickle
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from pdf_extractor import Chunk, load_chunks, process_all_pdfs, save_chunks

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
EMBEDDINGS_DIR = ROOT / "embeddings"
CHUNKS_FILE = EMBEDDINGS_DIR / "chunks.json"
FAISS_INDEX_FILE = EMBEDDINGS_DIR / "faiss.index"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.pkl"

# ── Config ────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64   # chunks per embedding batch


# ── Embedder ──────────────────────────────────────────────────────────────────

class Embedder:
    """Thin wrapper around sentence-transformers for batched embedding."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"  Embedding dimension: {self.dim}")

    def embed(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """
        Embed a list of strings.
        Returns float32 numpy array of shape (len(texts), dim),
        L2-normalised for cosine similarity via inner product.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit vectors → IP == cosine
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns (1, dim) array."""
        return self.embed([query], show_progress=False)


# ── FAISS Index ───────────────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    Wraps a FAISS index with chunk metadata for retrieval.

    Storage layout:
      embeddings/faiss.index  — the raw FAISS index
      embeddings/metadata.pkl — list of Chunk objects (same order as index)
      embeddings/chunks.json  — human-readable chunk text (debug)
    """

    def __init__(self, dim: int):
        # IndexFlatIP: exact search, cosine similarity (vectors normalised)
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []
        self.dim = dim

    def add(self, chunks: list[Chunk], embeddings: np.ndarray):
        """Add chunks and their embeddings to the index."""
        assert len(chunks) == embeddings.shape[0], "Mismatch between chunks and embeddings"
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        print(f"  Index size: {self.index.ntotal} vectors")

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[dict]:
        """
        Retrieve the top-k most similar chunks.
        Returns list of dicts with keys: chunk, score.
        """
        scores, indices = self.index.search(query_embedding, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(score),
            })
        return results

    def save(self, index_path: Path = FAISS_INDEX_FILE, meta_path: Path = METADATA_FILE):
        """Persist index and metadata to disk."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with open(meta_path, "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"  Saved FAISS index → {index_path}")
        print(f"  Saved metadata   → {meta_path}")

    @classmethod
    def load(
        cls,
        index_path: Path = FAISS_INDEX_FILE,
        meta_path: Path = METADATA_FILE,
    ) -> "FAISSVectorStore":
        """Load index + metadata from disk."""
        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. Run build_index.py first."
            )
        index = faiss.read_index(str(index_path))
        with open(meta_path, "rb") as f:
            chunks = pickle.load(f)
        store = cls.__new__(cls)
        store.index = index
        store.chunks = chunks
        store.dim = index.d
        print(f"Loaded FAISS index: {index.ntotal} vectors, dim={index.d}")
        return store


# ── Build Pipeline ────────────────────────────────────────────────────────────

def build_index():
    """
    Full pipeline:
      1. Load or extract chunks from PDFs
      2. Generate embeddings in batches
      3. Build FAISS index
      4. Persist to disk
    """
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Get chunks ---
    if CHUNKS_FILE.exists():
        print(f"Loading existing chunks from {CHUNKS_FILE}")
        chunks = load_chunks(CHUNKS_FILE)
    else:
        print("No chunks file found. Running PDF extraction pipeline...")
        chunks = process_all_pdfs()
        save_chunks(chunks, CHUNKS_FILE)

    print(f"\nTotal chunks to embed: {len(chunks)}")

    # --- Step 2: Embed ---
    embedder = Embedder()
    texts = [c.text for c in chunks]

    print(f"\nGenerating embeddings (batch_size={BATCH_SIZE})...")
    embeddings = embedder.embed(texts)
    print(f"Embeddings shape: {embeddings.shape}")

    # --- Step 3: Build FAISS index ---
    print("\nBuilding FAISS index...")
    store = FAISSVectorStore(dim=embedder.dim)
    store.add(chunks, embeddings)

    # --- Step 4: Save ---
    print("\nSaving index to disk...")
    store.save()

    # --- Stats ---
    from collections import Counter
    by_source = Counter(c.source for c in chunks)
    print("\n" + "=" * 60)
    print("Index build complete!")
    print(f"Total vectors: {store.index.ntotal}")
    print("Vectors per document:")
    for src, cnt in sorted(by_source.items()):
        print(f"  {src}: {cnt}")

    return store, embedder


if __name__ == "__main__":
    build_index()
