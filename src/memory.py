"""
memory.py
Step 4 — Conversational memory with sliding window of last 4 interactions.

Each "interaction" = one user turn + one assistant turn.
The memory also supports the bonus feature: real-time user feedback
that annotates interactions and influences the context window.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class Interaction:
    """A single user ↔ assistant exchange."""
    turn_id: int
    user_message: str
    assistant_response: str
    retrieved_sources: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # BONUS: feedback fields
    feedback_score: Optional[int] = None      # 1–5, set by user after response
    feedback_note: Optional[str] = None       # free-text user correction/note
    is_corrected: bool = False                # True if user provided correction


@dataclass
class FeedbackEntry:
    """Captures real-time user feedback for the bonus feature."""
    turn_id: int
    score: int           # 1 (poor) to 5 (excellent)
    note: Optional[str]  # optional correction or comment


# ── Memory Manager ────────────────────────────────────────────────────────────

class ConversationMemory:
    """
    Maintains a sliding window of the last `max_turns` interactions.

    Features:
      - add_interaction(): record a new exchange
      - get_history_text(): formatted string for the LLM prompt
      - add_feedback():     [BONUS] attach user feedback to past turn
      - get_feedback_context(): [BONUS] inject corrections into future prompts
    """

    def __init__(self, max_turns: int = 4):
        """
        Args:
            max_turns: Number of past interactions to retain in the
                       active context window. Assignment requires 4.
        """
        self.max_turns = max_turns
        self._history: list[Interaction] = []   # full history (not pruned)
        self._turn_counter = 0

    # ── Core API ─────────────────────────────────────────────────────────────

    def add_interaction(
        self,
        user_message: str,
        assistant_response: str,
        retrieved_sources: Optional[list[str]] = None,
    ) -> Interaction:
        """Record a new interaction and return it."""
        self._turn_counter += 1
        interaction = Interaction(
            turn_id=self._turn_counter,
            user_message=user_message,
            assistant_response=assistant_response,
            retrieved_sources=retrieved_sources or [],
        )
        self._history.append(interaction)
        return interaction

    def get_active_window(self) -> list[Interaction]:
        """Return the last `max_turns` interactions (the active context)."""
        return self._history[-self.max_turns:]

    def get_history_text(self, include_feedback: bool = True) -> str:
        """
        Format the active window as a readable string for the LLM prompt.

        If include_feedback is True and any past turns have corrections,
        those are highlighted so the model avoids repeating mistakes.
        """
        window = self.get_active_window()
        if not window:
            return ""

        parts = []
        for turn in window:
            # Truncate long responses in the history to save context
            response_preview = (
                turn.assistant_response[:400] + "…"
                if len(turn.assistant_response) > 400
                else turn.assistant_response
            )

            entry = f"User [{turn.turn_id}]: {turn.user_message}\n"
            entry += f"Assistant [{turn.turn_id}]: {response_preview}"

            # BONUS: inject feedback corrections
            if include_feedback and turn.is_corrected and turn.feedback_note:
                entry += (
                    f"\n  ⚠ User correction on this answer: {turn.feedback_note}"
                )

            parts.append(entry)

        return "\n\n".join(parts)

    def get_feedback_context(self) -> str:
        """
        [BONUS] Return a brief summary of all corrections the user has
        provided, to prepend to future prompts.
        """
        corrections = [
            t for t in self._history
            if t.is_corrected and t.feedback_note
        ]
        if not corrections:
            return ""

        lines = ["Previous user corrections (please incorporate):"]
        for t in corrections[-3:]:  # last 3 corrections
            lines.append(f"  - On '{t.user_message[:60]}…': {t.feedback_note}")
        return "\n".join(lines)

    # ── BONUS: Feedback API ───────────────────────────────────────────────────

    def add_feedback(self, turn_id: int, score: int, note: Optional[str] = None):
        """
        [BONUS] Attach user feedback to a specific turn.

        Args:
            turn_id: The turn to annotate (use the turn_id from Interaction).
            score:   1–5 quality rating from the user.
            note:    Optional correction or comment.
        """
        for interaction in self._history:
            if interaction.turn_id == turn_id:
                interaction.feedback_score = score
                interaction.feedback_note = note
                if note:
                    interaction.is_corrected = True
                print(
                    f"  [Memory] Feedback recorded for turn {turn_id}: "
                    f"score={score}" + (f", note='{note}'" if note else "")
                )
                return
        print(f"  [Memory] Turn {turn_id} not found.")

    def get_average_feedback_score(self) -> Optional[float]:
        """Return average user satisfaction score across rated interactions."""
        scored = [t.feedback_score for t in self._history if t.feedback_score]
        return sum(scored) / len(scored) if scored else None

    # ── Utility ───────────────────────────────────────────────────────────────

    def clear(self):
        """Reset memory (start a new session)."""
        self._history.clear()
        self._turn_counter = 0

    def to_dict(self) -> list[dict]:
        """Serialise full history for logging / report generation."""
        from dataclasses import asdict
        return [asdict(t) for t in self._history]

    def __len__(self) -> int:
        return len(self._history)

    def __repr__(self) -> str:
        return (
            f"ConversationMemory("
            f"turns={len(self)}, window={self.max_turns}, "
            f"active={len(self.get_active_window())})"
        )


if __name__ == "__main__":
    # Demo
    mem = ConversationMemory(max_turns=4)

    for i in range(6):
        mem.add_interaction(
            user_message=f"Question {i+1}: What is attention?",
            assistant_response=f"Answer {i+1}: Attention is a mechanism...",
        )

    print(f"Total turns: {len(mem)}")
    print(f"Active window: {len(mem.get_active_window())} turns")
    print("\nHistory text for LLM prompt:")
    print(mem.get_history_text())

    # Bonus feedback demo
    mem.add_feedback(turn_id=5, score=3, note="The answer missed the multi-head aspect")
    print("\nFeedback context:")
    print(mem.get_feedback_context())
