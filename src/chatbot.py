"""
chatbot.py
Step 4 — Interactive CLI conversational bot.

Features:
  - Streaming responses from Ollama
  - Sliding window memory (last 4 turns)
  - Source attribution per response
  - [BONUS] Real-time feedback collection after each response

Commands during chat:
  /sources   — show which PDFs were used in last response
  /memory    — display current conversation window
  /feedback  — rate + correct the last response (BONUS)
  /reset     — clear memory and start fresh
  /quit      — exit
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))  # ensure sibling modules resolve

from colorama import init, Fore, Style

from rag_pipeline import RAGPipeline, RAGResult

init(autoreset=True)  # initialise colorama for cross-platform colour output


def print_banner():
    print(Fore.CYAN + "=" * 64)
    print(Fore.CYAN + "  RAG Research Assistant — Powered by Ollama + FAISS")
    print(Fore.CYAN + "  Papers: Transformer | BERT | GPT-3 | RoBERTa | T5")
    print(Fore.CYAN + "=" * 64)
    print(Fore.YELLOW + "  Commands: /sources | /memory | /feedback | /reset | /quit")
    print(Fore.CYAN + "=" * 64 + Style.RESET_ALL)
    print()


def print_sources(result: RAGResult):
    """Pretty-print the sources used in the last answer."""
    print(Fore.BLUE + "\n📚 Sources retrieved:")
    seen = set()
    for r in result.retrieved_chunks:
        chunk = r["chunk"]
        key = f"{chunk.source} p{chunk.page}"
        if key not in seen:
            seen.add(key)
            print(
                Fore.BLUE
                + f"  [{r['score']:.3f}] {chunk.source}, page {chunk.page}"
            )
    print(Style.RESET_ALL)


def collect_feedback(pipeline: RAGPipeline, last_result: RAGResult):
    """[BONUS] Interactively collect feedback from the user."""
    print(Fore.YELLOW + "\n📝 Feedback on the last response:")

    while True:
        try:
            score_str = input(
                Fore.YELLOW + "  Rate 1–5 (1=poor, 5=excellent, Enter to skip): "
                + Style.RESET_ALL
            ).strip()
            if not score_str:
                return
            score = int(score_str)
            if 1 <= score <= 5:
                break
            print("  Please enter a number between 1 and 5.")
        except ValueError:
            print("  Invalid input.")

    note = input(
        Fore.YELLOW
        + "  Any correction or comment? (Enter to skip): "
        + Style.RESET_ALL
    ).strip() or None

    pipeline.provide_feedback(
        turn_id=last_result.turn_id,
        score=score,
        note=note,
    )
    print(Fore.GREEN + "  ✓ Feedback recorded. Future responses will reflect this." + Style.RESET_ALL)


def run_chatbot(model: str = "llama3.2"):
    print_banner()

    try:
        pipeline = RAGPipeline(model=model, stream=True, top_k=5, max_turns=4)
    except RuntimeError as e:
        print(Fore.RED + f"Error: {e}" + Style.RESET_ALL)
        sys.exit(1)

    last_result: RAGResult = None

    while True:
        try:
            user_input = input(Fore.GREEN + "\nYou: " + Style.RESET_ALL).strip()
        except (KeyboardInterrupt, EOFError):
            print(Fore.CYAN + "\n\nGoodbye!" + Style.RESET_ALL)
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────────────────────────────────────
        if user_input.lower() == "/quit":
            stats = pipeline.get_session_stats()
            print(Fore.CYAN + f"\nSession summary: {stats}" + Style.RESET_ALL)
            break

        elif user_input.lower() == "/sources":
            if last_result:
                print_sources(last_result)
            else:
                print(Fore.YELLOW + "No response yet.")
            continue

        elif user_input.lower() == "/memory":
            history = pipeline.memory.get_history_text()
            if history:
                print(Fore.MAGENTA + "\n🧠 Conversation memory (last 4 turns):")
                print(history + Style.RESET_ALL)
            else:
                print(Fore.YELLOW + "Memory is empty.")
            continue

        elif user_input.lower() == "/feedback":
            if last_result:
                collect_feedback(pipeline, last_result)
            else:
                print(Fore.YELLOW + "No response to rate yet.")
            continue

        elif user_input.lower() == "/reset":
            pipeline.reset_memory()
            last_result = None
            print(Fore.YELLOW + "Memory cleared. Starting fresh session.")
            continue

        # ── Query ─────────────────────────────────────────────────────────────
        print(Fore.CYAN + f"\nAssistant: " + Style.RESET_ALL, end="")
        try:
            result = pipeline.query(user_input)
            last_result = result

            # If not streaming, print the answer
            if not pipeline.stream:
                print(result.answer)

            # Hint about sources
            sources_count = len(set(r["chunk"].source for r in result.retrieved_chunks))
            print(
                Fore.BLUE
                + f"\n  [Retrieved from {sources_count} document(s) — type /sources for details]"
                + Style.RESET_ALL
            )

            # Hint about feedback bonus
            print(
                Fore.YELLOW
                + f"  [Type /feedback to rate this response]"
                + Style.RESET_ALL
            )

        except Exception as e:
            print(Fore.RED + f"\n[Error] {e}" + Style.RESET_ALL)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG Chatbot CLI")
    parser.add_argument(
        "--model",
        default="llama3.2",
        help="Ollama model to use (default: llama3.2)",
    )
    args = parser.parse_args()
    run_chatbot(model=args.model)