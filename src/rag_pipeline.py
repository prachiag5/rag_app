"""
rag_pipeline.py
Core RAG orchestrator — ties together retriever, memory, and LLM.

Flow per query:
  1. Retrieve top-K chunks from FAISS (semantic search)
  2. Format context string from chunks
  3. Prepend feedback corrections if any (BONUS)
  4. Append conversation history (last 4 turns)
  5. Build prompt and call Ollama
  6. Record interaction in memory
  7. Return response + metadata

Usage:
    pipeline = RAGPipeline()
    result = pipeline.query("What is multi-head attention?")
    print(result["answer"])
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))  # ensure sibling modules resolve

from dataclasses import dataclass
from typing import Optional

from retriever import retrieve, format_context
from llm_client import OllamaClient, build_rag_prompt, DEFAULT_MODEL
from memory import ConversationMemory


# ── Result Container ──────────────────────────────────────────────────────────

@dataclass
class RAGResult:
    question: str
    answer: str
    retrieved_chunks: list[dict]   # [{chunk, score}, ...]
    context_used: str
    turn_id: int
    model: str


# ── Pipeline ──────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Args:
        model:     Ollama model name.
        top_k:     Number of chunks to retrieve per query.
        max_turns: Sliding window size for conversation memory.
        stream:    Whether to stream LLM output to stdout.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        top_k: int = 5,
        max_turns: int = 4,
        stream: bool = False,
    ):
        print("\nInitialising RAG Pipeline...")
        self.llm = OllamaClient(model=model)
        self.memory = ConversationMemory(max_turns=max_turns)
        self.top_k = top_k
        self.stream = stream
        print(f"  LLM:    {model} (Ollama)")
        print(f"  K:      {top_k} chunks retrieved")
        print(f"  Memory: {max_turns} turns")
        print("Pipeline ready.\n")

    # ── Core query ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        source_filter: Optional[list[str]] = None,
    ) -> RAGResult:
        """
        Process a user question end-to-end.

        Args:
            question:      The user's natural language question.
            source_filter: Optionally restrict retrieval to specific PDFs.

        Returns:
            RAGResult with answer, retrieved chunks, and metadata.
        """
        # 1. Retrieve relevant chunks
        results = retrieve(question, k=self.top_k, source_filter=source_filter)
        context = format_context(results)

        # 2. Build history string (last 4 turns)
        history = self.memory.get_history_text(include_feedback=True)

        # 3. [BONUS] Prepend any user corrections
        feedback_ctx = self.memory.get_feedback_context()
        if feedback_ctx:
            context = feedback_ctx + "\n\n" + context

        # 4. Build prompt and call LLM
        messages = build_rag_prompt(
            question=question,
            context=context,
            history=history,
        )
        answer = self.llm.chat(messages, stream=self.stream)

        # 5. Record in memory
        sources = [r["chunk"].source for r in results]
        interaction = self.memory.add_interaction(
            user_message=question,
            assistant_response=answer,
            retrieved_sources=sources,
        )

        return RAGResult(
            question=question,
            answer=answer,
            retrieved_chunks=results,
            context_used=context,
            turn_id=interaction.turn_id,
            model=self.llm.model,
        )

    # ── BONUS: Feedback ───────────────────────────────────────────────────────

    def provide_feedback(
        self,
        turn_id: int,
        score: int,
        note: Optional[str] = None,
    ):
        """
        [BONUS] Attach user feedback to the most recent (or specified) turn.
        This dynamically refines the conversation memory.

        Args:
            turn_id: The turn ID returned in RAGResult.
            score:   1 (poor) – 5 (excellent).
            note:    Optional correction text. If provided, this will be
                     injected into future prompts to avoid repeating errors.
        """
        if not 1 <= score <= 5:
            raise ValueError("Score must be between 1 and 5")
        self.memory.add_feedback(turn_id=turn_id, score=score, note=note)

    # ── Utility ───────────────────────────────────────────────────────────────

    def reset_memory(self):
        """Clear conversation history (start fresh session)."""
        self.memory.clear()
        print("[Memory cleared]")

    def get_session_stats(self) -> dict:
        """Return summary statistics for the current session."""
        avg_score = self.memory.get_average_feedback_score()
        return {
            "total_turns": len(self.memory),
            "model": self.llm.model,
            "average_feedback_score": avg_score,
            "memory_window": self.memory.max_turns,
        }

    def get_full_history(self) -> list[dict]:
        """Export full conversation history as list of dicts."""
        return self.memory.to_dict()


if __name__ == "__main__":
    pipeline = RAGPipeline(stream=True)

    # Test queries
    questions = [
        "What is the main contribution of the Transformer architecture?",
        "How does BERT differ from previous language models?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print("-" * 60)
        result = pipeline.query(q)
        print(f"\nSources used: {set(result.retrieved_chunks[i]['chunk'].source for i in range(len(result.retrieved_chunks)))}")

    print(f"\nSession stats: {pipeline.get_session_stats()}")