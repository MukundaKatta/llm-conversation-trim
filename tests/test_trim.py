"""Tests for llm_conversation_trim.ConversationTrimmer.

This module is written for pytest. When pytest is not installed (for example a
plain ``python3 -m unittest discover -s tests`` run), it raises
``unittest.SkipTest`` at import time so that test discovery does not error out.
The equivalent stdlib-only coverage lives in ``test_trim_unittest.py``.
"""

from __future__ import annotations

import importlib.util

if importlib.util.find_spec("pytest") is None:  # pragma: no cover - import guard
    import unittest

    raise unittest.SkipTest("pytest is not installed; see test_trim_unittest.py")

import pytest

from llm_conversation_trim import ConversationTrimmer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def exact_tokenizer(text: str) -> int:
    """Token count == number of characters (deterministic for tests)."""
    return len(text)


# ---------------------------------------------------------------------------
# 1. Already fits: no change
# ---------------------------------------------------------------------------


def test_already_fits_no_trimming():
    trimmer = ConversationTrimmer(max_tokens=1000)
    msgs = [msg("user", "hello"), msg("assistant", "hi")]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == 0


def test_already_fits_messages_unchanged():
    trimmer = ConversationTrimmer(max_tokens=1000)
    msgs = [msg("user", "hello"), msg("assistant", "hi")]
    result = trimmer.trim(msgs)
    assert result.messages == msgs


def test_already_fits_token_fields_equal():
    trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
    msgs = [msg("user", "hi")]  # 2 chars → 2 tokens
    result = trimmer.trim(msgs)
    assert result.tokens_before == result.tokens_after == 2


# ---------------------------------------------------------------------------
# 2. Simple trim: oldest removed first
# ---------------------------------------------------------------------------


def test_oldest_removed_first():
    # Each message is 10 chars → 10 tokens with exact_tokenizer.
    trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [
        msg("user", "1234567890"),  # oldest, 10 tokens
        msg("user", "abcdefghij"),  # middle,  10 tokens
        msg("user", "ABCDEFGHIJ"),  # newest,  10 tokens → kept (keep_last=1)
    ]
    result = trimmer.trim(msgs)
    # 30 total; need to remove down to <=20. Remove oldest first.
    assert result.messages[0]["content"] == "abcdefghij"
    assert result.messages[-1]["content"] == "ABCDEFGHIJ"
    assert result.trimmed_count == 1


def test_removes_minimum_needed():
    # 3 messages × 10 tokens = 30; budget 25 → only 1 removal needed.
    trimmer = ConversationTrimmer(max_tokens=25, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [
        msg("user", "1234567890"),
        msg("user", "abcdefghij"),
        msg("user", "ABCDEFGHIJ"),
    ]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == 1


# ---------------------------------------------------------------------------
# 3. System message always preserved
# ---------------------------------------------------------------------------


def test_system_message_preserved():
    trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
    system = msg("system", "SSSSSSSSSS")  # 10 tokens
    old_user = msg("user", "UUUUUUUUUU")  # 10 tokens – candidate for removal
    new_user = msg("user", "NNNNNNNNNN")  # 10 tokens – protected (keep_last=1)
    result = trimmer.trim([system, old_user, new_user])
    roles = [m["role"] for m in result.messages]
    assert "system" in roles


def test_system_message_content_unchanged():
    trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
    system = msg("system", "SSSSSSSSSS")
    result = trimmer.trim([system, msg("user", "UUUUUUUUUU"), msg("user", "NNNNNNNNNN")])
    sys_msgs = [m for m in result.messages if m["role"] == "system"]
    assert len(sys_msgs) == 1
    assert sys_msgs[0]["content"] == "SSSSSSSSSS"


def test_system_not_removed_even_if_over_budget():
    # Only a system message that is already over budget – cannot trim further.
    trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer)
    msgs = [msg("system", "SSSSSSSSSS")]
    result = trimmer.trim(msgs)
    assert result.messages == msgs
    assert result.trimmed_count == 0


# ---------------------------------------------------------------------------
# 4. keep_last=2 (default): last 2 always preserved
# ---------------------------------------------------------------------------


def test_keep_last_two_preserved():
    trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=2)
    msgs = [
        msg("user", "1234567890"),  # oldest – candidate
        msg("user", "abcdefghij"),  # second-to-last – protected
        msg("user", "ABCDEFGHIJ"),  # last – protected
    ]
    result = trimmer.trim(msgs)
    assert result.messages[-2]["content"] == "abcdefghij"
    assert result.messages[-1]["content"] == "ABCDEFGHIJ"


def test_keep_last_two_oldest_dropped():
    trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=2)
    msgs = [
        msg("user", "1234567890"),
        msg("user", "abcdefghij"),
        msg("user", "ABCDEFGHIJ"),
    ]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == 1
    assert result.messages[0]["content"] != "1234567890"


# ---------------------------------------------------------------------------
# 5. keep_last=0: only system preserved; all others are candidates
# ---------------------------------------------------------------------------


def test_keep_last_zero_removes_all_non_system():
    # 3 non-system messages × 10 = 30; budget 5; only system kept.
    trimmer = ConversationTrimmer(max_tokens=5, tokenizer=exact_tokenizer, keep_last=0)
    msgs = [
        msg("system", "SYS"),  # 3 tokens – protected
        msg("user", "1234567890"),  # 10 tokens – candidate
        msg("user", "abcdefghij"),  # 10 tokens – candidate
    ]
    result = trimmer.trim(msgs)
    assert all(m["role"] == "system" for m in result.messages)


def test_keep_last_zero_trimmed_count():
    trimmer = ConversationTrimmer(max_tokens=5, tokenizer=exact_tokenizer, keep_last=0)
    msgs = [
        msg("system", "SYS"),
        msg("user", "1234567890"),
        msg("user", "abcdefghij"),
    ]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == 2


# ---------------------------------------------------------------------------
# 6. Custom tokenizer used
# ---------------------------------------------------------------------------


def test_custom_tokenizer_called():
    calls: list[str] = []

    def recording_tokenizer(text: str) -> int:
        calls.append(text)
        return len(text)

    trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=recording_tokenizer)
    trimmer.trim([msg("user", "hello")])
    assert "hello" in calls


def test_custom_tokenizer_drives_trim():
    # Make tokenizer return 100 for any text → always over budget.
    trimmer = ConversationTrimmer(max_tokens=50, tokenizer=lambda _: 100, keep_last=1)
    msgs = [msg("user", "a"), msg("user", "b"), msg("user", "c")]
    result = trimmer.trim(msgs)
    # Should trim as much as possible (stop when only keep_last + no candidates remain).
    assert result.trimmed_count >= 1


# ---------------------------------------------------------------------------
# 7. fits(): True when under budget, False when over
# ---------------------------------------------------------------------------


def test_fits_true_when_under():
    trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
    assert trimmer.fits([msg("user", "hi")]) is True


def test_fits_false_when_over():
    trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer)
    assert trimmer.fits([msg("user", "hello")]) is False


def test_fits_true_at_exactly_budget():
    trimmer = ConversationTrimmer(max_tokens=5, tokenizer=exact_tokenizer)
    assert trimmer.fits([msg("user", "hello")]) is True  # exactly 5 tokens


# ---------------------------------------------------------------------------
# 8. token_count(): correct sum
# ---------------------------------------------------------------------------


def test_token_count_sum():
    trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
    msgs = [msg("user", "hi"), msg("assistant", "hey")]
    assert trimmer.token_count(msgs) == 2 + 3


def test_token_count_empty():
    trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
    assert trimmer.token_count([]) == 0


# ---------------------------------------------------------------------------
# 9. TrimResult fields populated correctly
# ---------------------------------------------------------------------------


def test_result_tokens_before_gte_after():
    trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [msg("user", "1234567890"), msg("user", "abcdefghij"), msg("user", "ABCDEFGHIJ")]
    result = trimmer.trim(msgs)
    assert result.tokens_before >= result.tokens_after


def test_result_original_count_correct():
    trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [msg("user", "1234567890"), msg("user", "abcdefghij"), msg("user", "ABCDEFGHIJ")]
    result = trimmer.trim(msgs)
    assert result.original_count == 3


def test_result_trimmed_count_equals_length_diff():
    trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [msg("user", "1234567890"), msg("user", "abcdefghij"), msg("user", "ABCDEFGHIJ")]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == result.original_count - len(result.messages)


# ---------------------------------------------------------------------------
# 10. Input not mutated
# ---------------------------------------------------------------------------


def test_input_not_mutated():
    trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [msg("user", "1234567890"), msg("user", "abcdefghij"), msg("user", "ABCDEFGHIJ")]
    original_len = len(msgs)
    trimmer.trim(msgs)
    assert len(msgs) == original_len


# ---------------------------------------------------------------------------
# 11. Empty messages: no error, fits()=True
# ---------------------------------------------------------------------------


def test_empty_messages_no_error():
    trimmer = ConversationTrimmer(max_tokens=100)
    result = trimmer.trim([])
    assert result.trimmed_count == 0
    assert result.messages == []


def test_empty_messages_fits():
    trimmer = ConversationTrimmer(max_tokens=100)
    assert trimmer.fits([]) is True


# ---------------------------------------------------------------------------
# 12. Only system message: returns as-is even if over budget
# ---------------------------------------------------------------------------


def test_only_system_over_budget_returns_as_is():
    trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer)
    msgs = [msg("system", "This is a long system message")]
    result = trimmer.trim(msgs)
    assert result.messages == msgs


def test_only_system_trimmed_count_zero():
    trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer)
    msgs = [msg("system", "This is a long system message")]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == 0


# ---------------------------------------------------------------------------
# 13. Properties
# ---------------------------------------------------------------------------


def test_max_tokens_property():
    trimmer = ConversationTrimmer(max_tokens=512)
    assert trimmer.max_tokens == 512


def test_keep_last_property():
    trimmer = ConversationTrimmer(max_tokens=512, keep_last=5)
    assert trimmer.keep_last == 5


def test_default_keep_last_is_two():
    trimmer = ConversationTrimmer(max_tokens=512)
    assert trimmer.keep_last == 2


# ---------------------------------------------------------------------------
# 14. Invalid arguments
# ---------------------------------------------------------------------------


def test_negative_max_tokens_raises():
    with pytest.raises(ValueError):
        ConversationTrimmer(max_tokens=-1)


def test_negative_keep_last_raises():
    with pytest.raises(ValueError):
        ConversationTrimmer(max_tokens=100, keep_last=-1)


# ---------------------------------------------------------------------------
# 15. Default tokenizer (len // 4) sanity check
# ---------------------------------------------------------------------------


def test_default_tokenizer_used_when_none():
    trimmer = ConversationTrimmer(max_tokens=10)
    # 40 chars → 10 tokens with default tokenizer → exactly fits
    assert trimmer.fits([msg("user", "a" * 40)]) is True


def test_default_tokenizer_over_budget():
    trimmer = ConversationTrimmer(max_tokens=9)
    # 40 chars → 10 tokens → over budget
    assert trimmer.fits([msg("user", "a" * 40)]) is False


# ---------------------------------------------------------------------------
# 16. tokens_after reflects the trimmed list
# ---------------------------------------------------------------------------


def test_tokens_after_matches_trimmed_messages():
    trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=1)
    msgs = [
        msg("user", "1234567890"),
        msg("user", "abcdefghij"),
        msg("user", "ABCDEFGHIJ"),
    ]
    result = trimmer.trim(msgs)
    assert result.tokens_after == trimmer.token_count(result.messages)
    assert result.tokens_after <= trimmer.max_tokens


# ---------------------------------------------------------------------------
# 17. keep_last larger than the message count protects everything
# ---------------------------------------------------------------------------


def test_keep_last_larger_than_messages_removes_nothing():
    trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer, keep_last=10)
    msgs = [msg("user", "aaaaa"), msg("user", "bbbbb")]
    result = trimmer.trim(msgs)
    assert result.trimmed_count == 0
    assert result.messages == msgs


# ---------------------------------------------------------------------------
# 18. Message missing "content" key is treated as empty
# ---------------------------------------------------------------------------


def test_missing_content_treated_as_empty():
    trimmer = ConversationTrimmer(max_tokens=100, tokenizer=exact_tokenizer)
    assert trimmer.token_count([{"role": "user"}]) == 0


# ---------------------------------------------------------------------------
# 19. Custom tokenizer is also used by fits()
# ---------------------------------------------------------------------------


def test_custom_tokenizer_used_by_fits():
    trimmer = ConversationTrimmer(max_tokens=5, tokenizer=lambda _: 100)
    assert trimmer.fits([msg("user", "x")]) is False
