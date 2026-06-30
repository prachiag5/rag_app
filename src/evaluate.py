"""
evaluate.py
Step 5 — Automated evaluation suite.

Runs 10 predefined questions through the RAG pipeline and scores each
response using a self-devised RAGAS-style metric suite:

Metrics:
  1. Faithfulness       — Is the answer grounded in retrieved context?
  2. Answer Relevance   — Does the answer address the question?
  3. Context Precision  — Are retrieved chunks relevant to the question?
  4. Context Recall     — Were the key topics present in retrieved chunks?
  5. Response Quality   — ROUGE-L score vs. reference answer (if provided)

Each metric is scored 0.0–1.0. An overall composite score is computed.
Results are saved to reports/evaluation_results.json.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

from rouge_score import rouge_scorer

from rag_pipeline import RAGPipeline

REPORTS_DIR = Path(__file__).parent.parent / "reports"

# ── 10 Test Questions ─────────────────────────────────────────────────────────
# Cover all 5 papers, memory recall, and multi-turn context.

TEST_QUESTIONS = [
    {
        "id": 1,
        "question": "What is the main innovation introduced by the Transformer architecture in the paper 'Attention Is All You Need'?",
        "paper": "transformer_attention.pdf",
        "reference_keywords": ["self-attention", "attention", "recurrence", "convolution", "encoder", "decoder"],
        "reference_answer": "The Transformer replaces recurrence and convolutions entirely with self-attention mechanisms, enabling more parallelisation and achieving state-of-the-art results on translation tasks.",
    },
    {
        "id": 2,
        "question": "How does BERT's pre-training differ from previous language model pre-training approaches?",
        "paper": "bert.pdf",
        "reference_keywords": ["bidirectional", "masked", "MLM", "next sentence", "pre-training", "fine-tuning"],
        "reference_answer": "BERT pre-trains deeply bidirectional representations using Masked Language Modelling (MLM) and Next Sentence Prediction, unlike left-to-right or shallow bidirectional models.",
    },
    {
        "id": 3,
        "question": "What is few-shot learning and how does GPT-3 demonstrate it?",
        "paper": "gpt3.pdf",
        "reference_keywords": ["few-shot", "in-context", "examples", "prompts", "meta-learning"],
        "reference_answer": "Few-shot learning means providing a small number of examples in the prompt without parameter updates. GPT-3 demonstrates that large language models can perform tasks from just a few in-context examples.",
    },
    {
        "id": 4,
        "question": "What are the key differences between RoBERTa and the original BERT training procedure?",
        "paper": "roberta.pdf",
        "reference_keywords": ["dynamic masking", "training data", "longer", "NSP", "batch size", "byte-pair"],
        "reference_answer": "RoBERTa removes Next Sentence Prediction, uses dynamic masking, trains longer on more data with larger batches, and uses a byte-level BPE tokenizer.",
    },
    {
        "id": 5,
        "question": "Describe the T5 'Text-to-Text' framework and how it unifies NLP tasks.",
        "paper": "t5.pdf",
        "reference_keywords": ["text-to-text", "unified", "transfer", "encoder-decoder", "task prefix"],
        "reference_answer": "T5 frames every NLP task as converting input text to output text, using task-specific prefixes. This unifies classification, translation, summarisation, etc. under a single encoder-decoder model.",
    },
    {
        "id": 6,
        "question": "What is multi-head attention and why is it useful compared to single-head attention?",
        "paper": "transformer_attention.pdf",
        "reference_keywords": ["multi-head", "parallel", "subspaces", "different positions", "heads"],
        "reference_answer": "Multi-head attention runs multiple attention functions in parallel on different projected subspaces, allowing the model to jointly attend to information from different positions.",
    },
    {
        "id": 7,
        "question": "What scale of model and data was used to train GPT-3, and why does scale matter?",
        "paper": "gpt3.pdf",
        "reference_keywords": ["175 billion", "parameters", "tokens", "scaling", "compute"],
        "reference_answer": "GPT-3 has 175 billion parameters trained on hundreds of billions of tokens. Scale matters because larger models show improved few-shot performance without task-specific fine-tuning.",
    },
    {
        "id": 8,
        "question": "How do BERT and RoBERTa handle tokenisation, and what tokenizer do they use?",
        "paper": "bert.pdf",
        "reference_keywords": ["WordPiece", "BPE", "byte-pair", "subword", "tokenization", "vocabulary"],
        "reference_answer": "BERT uses WordPiece tokenisation with a 30k vocabulary. RoBERTa uses byte-level BPE with a 50k vocabulary, which handles any Unicode text without unknowns.",
    },
    {
        "id": 9,
        "question": "What downstream tasks were evaluated in the T5 paper and what was the performance outcome?",
        "paper": "t5.pdf",
        "reference_keywords": ["GLUE", "SuperGLUE", "SQuAD", "summarisation", "translation", "state-of-the-art"],
        "reference_answer": "T5 was evaluated on GLUE, SuperGLUE, CNN/DailyMail summarisation, WMT translation, and SQuAD Q&A, achieving state-of-the-art results across many benchmarks.",
    },
    {
        "id": 10,
        "question": "Across the papers you have discussed, what common theme exists regarding pre-training and fine-tuning in NLP?",
        "paper": "multiple",
        "reference_keywords": ["pre-training", "fine-tuning", "transfer learning", "representations", "downstream"],
        "reference_answer": "All papers share the theme of large-scale pre-training on unlabelled text to learn general representations, followed by fine-tuning on specific downstream tasks — a paradigm that defines modern NLP.",
    },
]


# ── Metric Implementations ────────────────────────────────────────────────────

@dataclass
class EvalResult:
    question_id: int
    question: str
    answer: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    context_recall: float
    rouge_l: float
    composite_score: float
    sources_used: list[str]
    latency_seconds: float


def score_faithfulness(answer: str, context: str) -> float:
    """
    Faithfulness: what fraction of answer sentences have support in context?
    Heuristic: check if key answer phrases appear in context.
    """
    if not answer or not context:
        return 0.0

    sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 20]
    if not sentences:
        return 0.5

    context_lower = context.lower()
    supported = 0

    for sentence in sentences:
        # Check if 3+ consecutive words from the sentence appear in context
        words = sentence.lower().split()
        if len(words) < 3:
            continue
        for i in range(len(words) - 2):
            trigram = " ".join(words[i:i+3])
            if trigram in context_lower:
                supported += 1
                break

    return round(supported / len(sentences), 3) if sentences else 0.5


def score_answer_relevance(question: str, answer: str) -> float:
    """
    Answer Relevance: do key question terms appear in the answer?
    Cosine-style overlap of question keywords vs answer keywords.
    """
    import re

    stop_words = {
        "what", "how", "why", "when", "where", "who", "which", "is", "are",
        "does", "do", "the", "a", "an", "and", "or", "in", "of", "to", "for",
        "by", "with", "that", "this", "it", "be", "was", "were"
    }

    def keywords(text: str) -> set:
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        return {w for w in words if w not in stop_words}

    q_kws = keywords(question)
    a_kws = keywords(answer)

    if not q_kws:
        return 0.5

    overlap = q_kws & a_kws
    return round(len(overlap) / len(q_kws), 3)


def score_context_precision(question: str, chunks: list[dict]) -> float:
    """
    Context Precision: what fraction of retrieved chunks are relevant
    to the question? (keyword overlap heuristic)
    """
    if not chunks:
        return 0.0

    import re
    stop_words = {"the", "a", "an", "and", "or", "is", "are", "in", "of", "to", "for"}

    q_words = set(re.findall(r'\b[a-z]{4,}\b', question.lower())) - stop_words
    if not q_words:
        return 0.5

    relevant = 0
    for r in chunks:
        chunk_text = r["chunk"].text.lower()
        chunk_words = set(re.findall(r'\b[a-z]{4,}\b', chunk_text)) - stop_words
        overlap_ratio = len(q_words & chunk_words) / len(q_words)
        if overlap_ratio > 0.2:
            relevant += 1

    return round(relevant / len(chunks), 3)


def score_context_recall(reference_keywords: list[str], context: str) -> float:
    """
    Context Recall: what fraction of expected reference keywords
    appear in the retrieved context?
    """
    if not reference_keywords or not context:
        return 0.0

    context_lower = context.lower()
    found = sum(1 for kw in reference_keywords if kw.lower() in context_lower)
    return round(found / len(reference_keywords), 3)


def score_rouge_l(answer: str, reference: str) -> float:
    """ROUGE-L F1 score between answer and reference answer."""
    if not reference:
        return 0.5  # neutral if no reference
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, answer)
    return round(scores["rougeL"].fmeasure, 3)


def composite_score(f, ar, cp, cr, rl) -> float:
    """Weighted composite of all metrics."""
    weights = [0.25, 0.25, 0.15, 0.20, 0.15]  # sum = 1.0
    return round(sum(w * s for w, s in zip(weights, [f, ar, cp, cr, rl])), 3)


# ── Evaluation Runner ─────────────────────────────────────────────────────────

def run_evaluation(model: str = "llama3.2") -> list[EvalResult]:
    """Run all 10 test questions and return scored EvalResult objects."""
    pipeline = RAGPipeline(model=model, stream=False, top_k=5, max_turns=4)
    results: list[EvalResult] = []

    print("\n" + "=" * 64)
    print("Running evaluation — 10 test questions")
    print("=" * 64)

    for q_data in TEST_QUESTIONS:
        qid = q_data["id"]
        question = q_data["question"]

        print(f"\n[Q{qid}/10] {question[:70]}...")
        t0 = time.time()
        rag_result = pipeline.query(question)
        latency = round(time.time() - t0, 2)

        answer = rag_result.answer
        context = rag_result.context_used
        chunks = rag_result.retrieved_chunks

        # Score
        f  = score_faithfulness(answer, context)
        ar = score_answer_relevance(question, answer)
        cp = score_context_precision(question, chunks)
        cr = score_context_recall(q_data["reference_keywords"], context)
        rl = score_rouge_l(answer, q_data.get("reference_answer", ""))
        cs = composite_score(f, ar, cp, cr, rl)

        print(
            f"  Faithfulness={f:.2f}  Relevance={ar:.2f}  "
            f"Precision={cp:.2f}  Recall={cr:.2f}  "
            f"ROUGE-L={rl:.2f}  → Composite={cs:.2f}  "
            f"({latency}s)"
        )

        sources = list({r["chunk"].source for r in chunks})
        results.append(EvalResult(
            question_id=qid,
            question=question,
            answer=answer,
            faithfulness=f,
            answer_relevance=ar,
            context_precision=cp,
            context_recall=cr,
            rouge_l=rl,
            composite_score=cs,
            sources_used=sources,
            latency_seconds=latency,
        ))

    # Summary
    print("\n" + "=" * 64)
    avg = lambda attr: round(sum(getattr(r, attr) for r in results) / len(results), 3)
    print(f"AVERAGE SCORES over {len(results)} questions:")
    print(f"  Faithfulness:      {avg('faithfulness')}")
    print(f"  Answer Relevance:  {avg('answer_relevance')}")
    print(f"  Context Precision: {avg('context_precision')}")
    print(f"  Context Recall:    {avg('context_recall')}")
    print(f"  ROUGE-L:           {avg('rouge_l')}")
    print(f"  Composite Score:   {avg('composite_score')}")
    print(f"  Avg Latency:       {avg('latency_seconds')}s")

    return results


def save_results(results: list[EvalResult], path: Path = None):
    """Persist evaluation results as JSON."""
    if path is None:
        path = REPORTS_DIR / "evaluation_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    avg = lambda attr: round(sum(getattr(r, attr) for r in results) / len(results), 3)
    output = {
        "summary": {
            "total_questions": len(results),
            "avg_faithfulness": avg("faithfulness"),
            "avg_answer_relevance": avg("answer_relevance"),
            "avg_context_precision": avg("context_precision"),
            "avg_context_recall": avg("context_recall"),
            "avg_rouge_l": avg("rouge_l"),
            "avg_composite_score": avg("composite_score"),
            "avg_latency_seconds": avg("latency_seconds"),
        },
        "results": [asdict(r) for r in results],
    }

    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nEvaluation results saved → {path}")
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama3.2")
    args = parser.parse_args()

    results = run_evaluation(model=args.model)
    save_results(results)
