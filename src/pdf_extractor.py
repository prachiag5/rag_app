"""
pdf_extractor.py
Step 1 — Extract raw text from PDFs and split into meaningful chunks
for embedding. Uses pdfminer.six for layout-aware extraction.

Chunking strategy:
  - Recursive character splitting with 512-token target and 50-token overlap
  - Cleans headers/footers, references, and excessive whitespace
  - Preserves document metadata (source file, page number, chunk index)
"""

import re
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer, LTChar, LTFigure

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
CHUNK_SIZE = 512        # target tokens (approx chars / 4)
CHUNK_OVERLAP = 50      # overlap in tokens
MIN_CHUNK_LEN = 100     # discard chunks shorter than this (chars)


@dataclass
class Chunk:
    chunk_id: str       # unique ID: "<filename>_p<page>_c<idx>"
    source: str         # original PDF filename
    page: int           # page number (1-based)
    chunk_index: int    # chunk index within the document
    text: str           # chunk text
    char_start: int     # character offset in full document text


# ── PDF Text Extraction ───────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: Path) -> List[dict]:
    """
    Extract text page by page using pdfminer.six.
    Returns list of {page, text} dicts.
    """
    pages = []
    try:
        for page_num, page_layout in enumerate(extract_pages(str(pdf_path)), 1):
            page_text_parts = []
            for element in page_layout:
                if isinstance(element, LTTextContainer):
                    text = element.get_text()
                    page_text_parts.append(text)
                # Skip figures and non-text elements
            page_text = " ".join(page_text_parts)
            page_text = clean_text(page_text)
            if len(page_text) > 50:  # skip near-empty pages
                pages.append({"page": page_num, "text": page_text})
    except Exception as e:
        print(f"  [WARN] pdfminer error on {pdf_path.name}: {e}")
        # Fallback to PyPDF2
        pages = extract_text_pypdf2(pdf_path)
    return pages


def extract_text_pypdf2(pdf_path: Path) -> List[dict]:
    """Fallback extractor using PyPDF2."""
    import PyPDF2
    pages = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            text = clean_text(text)
            if len(text) > 50:
                pages.append({"page": i, "text": text})
    return pages


# ── Text Cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove noise: headers, page numbers, excessive whitespace."""
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove isolated page numbers (e.g. "- 12 -" or just "12\n")
    text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.MULTILINE)
    # Collapse multiple spaces/newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Remove form-feed characters
    text = text.replace("\x0c", "\n")
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return text.strip()


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE * 4,   # chars (≈ tokens * 4)
    overlap: int = CHUNK_OVERLAP * 4,
) -> List[tuple]:
    """
    Recursive character splitter.
    Returns list of (chunk_text, char_start) tuples.

    Strategy: prefer sentence boundaries, fall back to word boundaries.
    """
    # Sentence-aware split
    separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
    return _recursive_split(text, 0, chunk_size, overlap, separators)


def _recursive_split(
    text: str,
    offset: int,
    chunk_size: int,
    overlap: int,
    separators: List[str],
) -> List[tuple]:
    chunks = []
    if len(text) <= chunk_size:
        if text.strip():
            chunks.append((text.strip(), offset))
        return chunks

    sep = separators[0] if separators else " "
    remaining_seps = separators[1:] if separators else []

    parts = text.split(sep) if sep else list(text)
    current = ""
    current_start = offset

    for part in parts:
        candidate = current + (sep if current else "") + part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                if len(current) > chunk_size and remaining_seps:
                    # Recurse with a finer separator
                    sub = _recursive_split(
                        current, current_start, chunk_size, overlap, remaining_seps
                    )
                    chunks.extend(sub)
                else:
                    chunks.append((current.strip(), current_start))
                # Overlap: keep last `overlap` chars as start of next chunk
                overlap_text = current[-overlap:] if overlap else ""
                current_start = offset + len(text) - len(part) - len(overlap_text)
                current = overlap_text + (sep if overlap_text else "") + part
            else:
                current = part
                current_start = offset + text.find(part)

    if current.strip():
        chunks.append((current.strip(), current_start))

    return chunks


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def process_pdf(pdf_path: Path) -> List[Chunk]:
    """Full pipeline: extract → clean → chunk → return Chunk objects."""
    print(f"  Processing: {pdf_path.name}")
    pages = extract_text_from_pdf(pdf_path)
    print(f"    Extracted {len(pages)} pages")

    all_chunks: List[Chunk] = []
    chunk_global_idx = 0

    for page_data in pages:
        page_num = page_data["page"]
        page_text = page_data["text"]

        raw_chunks = chunk_text(page_text)
        for chunk_text_content, char_start in raw_chunks:
            if len(chunk_text_content) < MIN_CHUNK_LEN:
                continue  # skip tiny fragments

            chunk_id = (
                f"{pdf_path.stem}_p{page_num:03d}_c{chunk_global_idx:04d}"
            )
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source=pdf_path.name,
                    page=page_num,
                    chunk_index=chunk_global_idx,
                    text=chunk_text_content,
                    char_start=char_start,
                )
            )
            chunk_global_idx += 1

    print(f"    Created {len(all_chunks)} chunks")
    return all_chunks


def process_all_pdfs(data_dir: Path = DATA_DIR) -> List[Chunk]:
    """Process all PDFs in data_dir and return combined chunks."""
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {data_dir}. Run download_pdfs.py first."
        )

    print(f"\nFound {len(pdf_files)} PDFs in {data_dir}")
    print("=" * 60)

    all_chunks = []
    for pdf_path in pdf_files:
        chunks = process_pdf(pdf_path)
        all_chunks.extend(chunks)

    print(f"\nTotal chunks created: {len(all_chunks)}")
    return all_chunks


def save_chunks(chunks: List[Chunk], output_path: Path):
    """Persist chunks as JSON for inspection/debugging."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2, ensure_ascii=False)
    print(f"Saved {len(chunks)} chunks → {output_path}")


def load_chunks(path: Path) -> List[Chunk]:
    """Load chunks from a JSON file."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [Chunk(**d) for d in raw]


if __name__ == "__main__":
    chunks = process_all_pdfs()
    save_chunks(chunks, DATA_DIR.parent / "embeddings" / "chunks.json")

    # Quick stats
    from collections import Counter
    by_source = Counter(c.source for c in chunks)
    print("\nChunks per document:")
    for src, cnt in by_source.items():
        print(f"  {src}: {cnt} chunks")
