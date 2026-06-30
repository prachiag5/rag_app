# RAG Application — Generative AI Fundamentals Assignment

## Overview

A fully local RAG (Retrieval-Augmented Generation) pipeline using **Ollama** for LLM inference,
**FAISS** for vector search, and **sentence-transformers** for embeddings. Includes conversational
memory (last 4 turns), a RAGAS-style self-evaluation framework, and a bonus real-time feedback loop.

## Architecture

```
PDFs (5 ArXiv papers)
      │
      ▼
 PDF Extractor (pdfminer.six)
      │
      ▼
 Text Chunker (recursive, 512 tokens, 50 overlap)
      │
      ▼
 Embedder (sentence-transformers: all-MiniLM-L6-v2)
      │
      ▼
 FAISS Vector Store  ◄──────── Query Embedding
      │
      ▼
 Top-K Retriever (k=5)
      │
      ▼
 Prompt Builder  ◄──── Conversation Memory (last 4 turns)
      │
      ▼
 Ollama LLM (llama3.2 / mistral)
      │
      ▼
 Response + Evaluation (RAGAS-style metrics)
      │
      ▼
 [BONUS] Feedback Loop → Memory Refinement
```

## Prerequisites

1. **Ollama** installed and running:
   ```bash
   # Install Ollama (Linux/Mac)
   curl -fsSL https://ollama.ai/install.sh | sh
   
   # Pull the model
   ollama pull llama3.2
   # OR for a lighter model:
   ollama pull mistral
   ```

2. **Python 3.9+** with dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

```bash
# 1. Download the 5 ArXiv PDFs
python src/download_pdfs.py

# 2. Build the vector database
python src/build_index.py

# 3. Run the chatbot interactively
python src/chatbot.py

# 4. Run the evaluation suite (10 questions)
python src/evaluate.py

# 5. Generate the final PDF report
python src/generate_report.py
```

## Project Structure

```
rag_app/
├── README.md
├── requirements.txt
├── data/                     # Downloaded PDFs stored here
├── embeddings/               # FAISS index + metadata
├── src/
│   ├── download_pdfs.py      # Step 1: Fetch the 5 ArXiv PDFs
│   ├── pdf_extractor.py      # Step 1: Extract & chunk text
│   ├── build_index.py        # Step 2: Embed + store in FAISS
│   ├── retriever.py          # Step 2: Semantic search
│   ├── llm_client.py         # Step 3: Ollama API wrapper
│   ├── memory.py             # Step 4: Sliding window memory
│   ├── rag_pipeline.py       # Core RAG orchestrator
│   ├── chatbot.py            # Interactive CLI bot
│   ├── evaluate.py           # Step 5: 10-question eval suite
│   └── generate_report.py    # Step 6: PDF report generator
├── tests/
│   └── test_pipeline.py      # Unit tests
└── reports/                  # Generated evaluation reports
```

## PDF Sources (ArXiv Papers)

| # | Paper | Topic |
|---|-------|-------|
| 1 | 1706.03762 | Attention Is All You Need (Transformer) |
| 2 | 1810.04805 | BERT |
| 3 | 2005.14165 | GPT-3 |
| 4 | 1907.11692 | RoBERTa |
| 5 | 1910.10683 | T5 |

## Evaluation Metrics (RAGAS-style)

- **Faithfulness**: Answer grounded in retrieved context
- **Answer Relevance**: Answer addresses the question  
- **Context Precision**: Retrieved chunks are relevant
- **Context Recall**: Key information is retrieved
