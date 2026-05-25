"""llm-conversation-trim: trim a conversation list to fit a token budget.

Preserves the system message and the most recent `keep_last` messages.
Drops oldest non-system, non-recent messages first. Zero runtime deps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


def _default_tokenizer(text: str) -> int:
    """Rough 1-token-per-4-chars heuristic, no external deps."""
    return len(text) // 4


@dataclass
class TrimResult:
    """Outcome of a single trim operation.

    Attributes:
        messages: New conversation list; input is never mutated.
        original_count: Number of messages before trimming.
        trimmed_count: Number of messages removed.
        tokens_before: Token total before trimming.
        tokens_after: Token total after trimming.
    """

    messages: list[dict]
    original_count: int
    trimmed_count: int
    tokens_before: int
    tokens_after: int


class ConversationTrimmer:
    """Trim a conversation list to fit a token budget.

    Args:
        max_tokens: Token budget ceiling.
        tokenizer: Callable that maps a string to an integer token count.
            Defaults to ``len(text) // 4``.
        keep_last: Minimum number of most-recent (non-system) messages to
            always preserve. Defaults to 2.
    """

    def __init__(
        self,
        max_tokens: int,
        tokenizer: Callable[[str], int] | None = None,
        keep_last: int = 2,
    ) -> None:
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        self._max_tokens = max_tokens
        self._tokenizer = tokenizer if tokenizer is not None else _default_tokenizer
        self._keep_last = keep_last

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def max_tokens(self) -> int:
        """Token budget ceiling."""
        return self._max_tokens

    @property
    def keep_last(self) -> int:
        """Minimum number of recent messages always preserved."""
        return self._keep_last

    def token_count(self, messages: list[dict]) -> int:
        """Total tokens for a message list."""
        return sum(self._tokenizer(msg.get("content", "")) for msg in messages)

    def fits(self, messages: list[dict]) -> bool:
        """Return True if the message list is within the token budget."""
        return self.token_count(messages) <= self._max_tokens

    # ------------------------------------------------------------------
    # Core trim
    # ------------------------------------------------------------------

    def trim(self, messages: list[dict]) -> TrimResult:
        """Trim *messages* to fit the token budget.

        Algorithm:
        1. Count total tokens for the original list.
        2. If already within budget, return unchanged.
        3. Build the removal candidate list: messages that are neither
           ``role == "system"`` nor among the last ``keep_last`` messages.
        4. Remove candidates from oldest to newest until the list fits
           or no candidates remain.
        5. Return a :class:`TrimResult`; the input list is never mutated.
        """
        original = list(messages)  # shallow copy so we never mutate caller's list
        original_count = len(original)
        tokens_before = self.token_count(original)

        if tokens_before <= self._max_tokens:
            return TrimResult(
                messages=original,
                original_count=original_count,
                trimmed_count=0,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
            )

        # Work on a mutable copy; we'll rebuild into `working`.
        working = list(original)

        # Identify the protected tail (keep_last most-recent messages).
        # We need stable indices relative to `working` as it shrinks,
        # so we collect candidate indices from right to left each iteration.
        while True:
            total = self.token_count(working)
            if total <= self._max_tokens:
                break

            # Recompute protected set on each pass (indices shift as we remove).
            protected_tail = set(range(max(0, len(working) - self._keep_last), len(working)))

            # Candidates: not system role, not in protected tail.
            candidates = [
                i
                for i, msg in enumerate(working)
                if msg.get("role") != "system" and i not in protected_tail
            ]

            if not candidates:
                # Nothing left to remove; cannot fit within budget.
                break

            # Remove the oldest candidate (lowest index).
            del working[candidates[0]]

        tokens_after = self.token_count(working)
        trimmed_count = original_count - len(working)

        return TrimResult(
            messages=working,
            original_count=original_count,
            trimmed_count=trimmed_count,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
        )


__all__ = ["ConversationTrimmer", "TrimResult"]
