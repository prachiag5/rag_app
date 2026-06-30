"""
download_pdfs.py
Step 1 — Download the 5 required ArXiv PDFs into the data/ directory.
"""

import os
import requests
from pathlib import Path
from tqdm import tqdm

PDF_SOURCES = [
    {
        "id": "1706.03762",
        "url": "https://arxiv.org/pdf/1706.03762.pdf",
        "title": "Attention Is All You Need (Transformer)",
        "filename": "transformer_attention.pdf",
    },
    {
        "id": "1810.04805",
        "url": "https://arxiv.org/pdf/1810.04805.pdf",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
        "filename": "bert.pdf",
    },
    {
        "id": "2005.14165",
        "url": "https://arxiv.org/pdf/2005.14165.pdf",
        "title": "Language Models are Few-Shot Learners (GPT-3)",
        "filename": "gpt3.pdf",
    },
    {
        "id": "1907.11692",
        "url": "https://arxiv.org/pdf/1907.11692.pdf",
        "title": "RoBERTa: A Robustly Optimized BERT Pretraining Approach",
        "filename": "roberta.pdf",
    },
    {
        "id": "1910.10683",
        "url": "https://arxiv.org/pdf/1910.10683.pdf",
        "title": "Exploring the Limits of Transfer Learning with T5",
        "filename": "t5.pdf",
    },
]

DATA_DIR = Path(__file__).parent.parent / "data"


def download_pdf(url: str, dest_path: Path, title: str) -> bool:
    """Download a single PDF with progress bar."""
    if dest_path.exists():
        print(f"  [SKIP] Already exists: {dest_path.name}")
        return True

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; RAG-Assignment-Bot/1.0; "
            "+https://arxiv.org)"
        )
    }
    try:
        resp = requests.get(url, headers=headers, stream=True, timeout=60)
        resp.raise_for_status()

        total = int(resp.headers.get("content-length", 0))
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        with open(dest_path, "wb") as f, tqdm(
            desc=f"  {dest_path.name}",
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))

        print(f"  [OK] Downloaded: {title}")
        return True

    except requests.RequestException as e:
        print(f"  [ERROR] Failed to download {url}: {e}")
        return False


def main():
    print("=" * 60)
    print("Downloading 5 ArXiv PDFs for RAG pipeline")
    print("=" * 60)

    success_count = 0
    for paper in PDF_SOURCES:
        dest = DATA_DIR / paper["filename"]
        print(f"\n[{paper['id']}] {paper['title']}")
        if download_pdf(paper["url"], dest, paper["title"]):
            success_count += 1

    print(f"\n{'=' * 60}")
    print(f"Downloaded {success_count}/{len(PDF_SOURCES)} PDFs to: {DATA_DIR}")

    if success_count < len(PDF_SOURCES):
        print("WARNING: Some PDFs failed. Check your internet connection.")
        print("You can manually place PDFs in the data/ directory with the")
        print("correct filenames listed in PDF_SOURCES above.")

    return success_count == len(PDF_SOURCES)


if __name__ == "__main__":
    main()
