"""Standard-library ``unittest`` suite for :mod:`llm_conversation_trim`.

These tests mirror the pytest suite in :mod:`tests.test_trim` but use only the
Python standard library, so they run anywhere with::

    python3 -m unittest discover -s tests

without installing pytest or any other third-party dependency. They import and
exercise the real :class:`ConversationTrimmer` behaviour, not stubs.
"""

from __future__ import annotations

import os
import sys
import unittest
from collections.abc import Callable

# Make ``src/`` importable when the package is not installed (e.g. ``-m
# unittest`` run straight from a checkout). This mirrors the ``pythonpath``
# setting that pytest reads from pyproject.toml.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from llm_conversation_trim import ConversationTrimmer, TrimResult  # noqa: E402


def msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def exact_tokenizer(text: str) -> int:
    """Token count == number of characters (deterministic for tests)."""
    return len(text)


class AlreadyFitsTests(unittest.TestCase):
    def test_no_trimming_when_under_budget(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000)
        result = trimmer.trim([msg("user", "hello"), msg("assistant", "hi")])
        self.assertEqual(result.trimmed_count, 0)

    def test_messages_unchanged_when_under_budget(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000)
        msgs = [msg("user", "hello"), msg("assistant", "hi")]
        result = trimmer.trim(msgs)
        self.assertEqual(result.messages, msgs)

    def test_token_fields_equal_when_under_budget(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
        result = trimmer.trim([msg("user", "hi")])  # 2 chars -> 2 tokens
        self.assertEqual(result.tokens_before, 2)
        self.assertEqual(result.tokens_after, 2)

    def test_returns_trimresult_instance(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000)
        self.assertIsInstance(trimmer.trim([msg("user", "hi")]), TrimResult)


class SimpleTrimTests(unittest.TestCase):
    def test_oldest_removed_first(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [
            msg("user", "1234567890"),  # oldest, 10 tokens
            msg("user", "abcdefghij"),  # middle, 10 tokens
            msg("user", "ABCDEFGHIJ"),  # newest, 10 tokens -> kept
        ]
        result = trimmer.trim(msgs)
        self.assertEqual(result.messages[0]["content"], "abcdefghij")
        self.assertEqual(result.messages[-1]["content"], "ABCDEFGHIJ")
        self.assertEqual(result.trimmed_count, 1)

    def test_removes_only_minimum_needed(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=25, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [
            msg("user", "1234567890"),
            msg("user", "abcdefghij"),
            msg("user", "ABCDEFGHIJ"),
        ]
        self.assertEqual(trimmer.trim(msgs).trimmed_count, 1)

    def test_result_fits_budget_after_trim(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [msg("user", "1234567890"), msg("user", "abcdefghij"), msg("user", "ABCDEFGHIJ")]
        result = trimmer.trim(msgs)
        self.assertLessEqual(result.tokens_after, trimmer.max_tokens)


class SystemMessageTests(unittest.TestCase):
    def test_system_message_preserved(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
        result = trimmer.trim(
            [msg("system", "SSSSSSSSSS"), msg("user", "UUUUUUUUUU"), msg("user", "NNNNNNNNNN")]
        )
        self.assertIn("system", [m["role"] for m in result.messages])

    def test_system_message_content_unchanged(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
        result = trimmer.trim(
            [msg("system", "SSSSSSSSSS"), msg("user", "UUUUUUUUUU"), msg("user", "NNNNNNNNNN")]
        )
        sys_msgs = [m for m in result.messages if m["role"] == "system"]
        self.assertEqual(len(sys_msgs), 1)
        self.assertEqual(sys_msgs[0]["content"], "SSSSSSSSSS")

    def test_system_kept_even_when_in_middle_of_list(self) -> None:
        # A system message that is not the first element must still survive.
        trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [
            msg("user", "1234567890"),
            msg("system", "SSSSSSSSSS"),
            msg("user", "NNNNNNNNNN"),
        ]
        result = trimmer.trim(msgs)
        self.assertIn("system", [m["role"] for m in result.messages])
        self.assertEqual(result.trimmed_count, 1)

    def test_only_system_over_budget_returns_as_is(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer)
        msgs = [msg("system", "This is a long system message")]
        result = trimmer.trim(msgs)
        self.assertEqual(result.messages, msgs)
        self.assertEqual(result.trimmed_count, 0)


class KeepLastTests(unittest.TestCase):
    def test_keep_last_two_preserves_tail(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=2)
        msgs = [
            msg("user", "1234567890"),
            msg("user", "abcdefghij"),
            msg("user", "ABCDEFGHIJ"),
        ]
        result = trimmer.trim(msgs)
        self.assertEqual(result.messages[-2]["content"], "abcdefghij")
        self.assertEqual(result.messages[-1]["content"], "ABCDEFGHIJ")

    def test_keep_last_zero_removes_all_non_system(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=5, tokenizer=exact_tokenizer, keep_last=0)
        msgs = [
            msg("system", "SYS"),
            msg("user", "1234567890"),
            msg("user", "abcdefghij"),
        ]
        result = trimmer.trim(msgs)
        self.assertTrue(all(m["role"] == "system" for m in result.messages))
        self.assertEqual(result.trimmed_count, 2)

    def test_keep_last_larger_than_messages_removes_nothing(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer, keep_last=10)
        msgs = [msg("user", "aaaaa"), msg("user", "bbbbb")]
        result = trimmer.trim(msgs)
        self.assertEqual(result.trimmed_count, 0)
        self.assertEqual(result.messages, msgs)

    def test_default_keep_last_is_two(self) -> None:
        self.assertEqual(ConversationTrimmer(max_tokens=512).keep_last, 2)


class TokenizerTests(unittest.TestCase):
    def test_custom_tokenizer_called(self) -> None:
        calls: list[str] = []

        def recording_tokenizer(text: str) -> int:
            calls.append(text)
            return len(text)

        trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=recording_tokenizer)
        trimmer.trim([msg("user", "hello")])
        self.assertIn("hello", calls)

    def test_custom_tokenizer_drives_trim(self) -> None:
        # Every message reports 100 tokens -> always over a 50-token budget.
        trimmer: ConversationTrimmer = ConversationTrimmer(
            max_tokens=50, tokenizer=lambda _: 100, keep_last=1
        )
        msgs = [msg("user", "a"), msg("user", "b"), msg("user", "c")]
        self.assertGreaterEqual(trimmer.trim(msgs).trimmed_count, 1)

    def test_custom_tokenizer_used_by_fits(self) -> None:
        tok: Callable[[str], int] = lambda _: 100  # noqa: E731
        trimmer = ConversationTrimmer(max_tokens=5, tokenizer=tok)
        self.assertFalse(trimmer.fits([msg("user", "x")]))

    def test_default_tokenizer_is_len_div_four(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=10)
        # 40 chars -> 10 tokens with default tokenizer -> exactly fits.
        self.assertTrue(trimmer.fits([msg("user", "a" * 40)]))
        # 44 chars -> 11 tokens -> over the 10-token budget.
        self.assertFalse(trimmer.fits([msg("user", "a" * 44)]))


class HelperTests(unittest.TestCase):
    def test_fits_true_when_under(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
        self.assertTrue(trimmer.fits([msg("user", "hi")]))

    def test_fits_false_when_over(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1, tokenizer=exact_tokenizer)
        self.assertFalse(trimmer.fits([msg("user", "hello")]))

    def test_fits_true_at_exactly_budget(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=5, tokenizer=exact_tokenizer)
        self.assertTrue(trimmer.fits([msg("user", "hello")]))  # exactly 5 tokens

    def test_token_count_sum(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
        self.assertEqual(trimmer.token_count([msg("user", "hi"), msg("assistant", "hey")]), 5)

    def test_token_count_empty(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=1000, tokenizer=exact_tokenizer)
        self.assertEqual(trimmer.token_count([]), 0)

    def test_missing_content_treated_as_empty(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=100, tokenizer=exact_tokenizer)
        self.assertEqual(trimmer.token_count([{"role": "user"}]), 0)

    def test_max_tokens_property(self) -> None:
        self.assertEqual(ConversationTrimmer(max_tokens=512).max_tokens, 512)


class TrimResultTests(unittest.TestCase):
    def _trim(self) -> TrimResult:
        trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [
            msg("user", "1234567890"),
            msg("user", "abcdefghij"),
            msg("user", "ABCDEFGHIJ"),
        ]
        return trimmer.trim(msgs)

    def test_tokens_before_gte_after(self) -> None:
        result = self._trim()
        self.assertGreaterEqual(result.tokens_before, result.tokens_after)

    def test_original_count_correct(self) -> None:
        self.assertEqual(self._trim().original_count, 3)

    def test_trimmed_count_equals_length_diff(self) -> None:
        result = self._trim()
        self.assertEqual(result.trimmed_count, result.original_count - len(result.messages))

    def test_tokens_after_matches_messages(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=20, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [
            msg("user", "1234567890"),
            msg("user", "abcdefghij"),
            msg("user", "ABCDEFGHIJ"),
        ]
        result = trimmer.trim(msgs)
        self.assertEqual(result.tokens_after, trimmer.token_count(result.messages))


class InvariantTests(unittest.TestCase):
    def test_input_not_mutated(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=10, tokenizer=exact_tokenizer, keep_last=1)
        msgs = [
            msg("user", "1234567890"),
            msg("user", "abcdefghij"),
            msg("user", "ABCDEFGHIJ"),
        ]
        snapshot = [dict(m) for m in msgs]
        trimmer.trim(msgs)
        self.assertEqual(msgs, snapshot)

    def test_empty_messages_no_error(self) -> None:
        trimmer = ConversationTrimmer(max_tokens=100)
        result = trimmer.trim([])
        self.assertEqual(result.trimmed_count, 0)
        self.assertEqual(result.messages, [])

    def test_empty_messages_fits(self) -> None:
        self.assertTrue(ConversationTrimmer(max_tokens=100).fits([]))


class ValidationTests(unittest.TestCase):
    def test_negative_max_tokens_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConversationTrimmer(max_tokens=-1)

    def test_negative_keep_last_raises(self) -> None:
        with self.assertRaises(ValueError):
            ConversationTrimmer(max_tokens=100, keep_last=-1)

    def test_zero_max_tokens_is_allowed(self) -> None:
        # A zero budget is a valid (if extreme) configuration.
        trimmer = ConversationTrimmer(max_tokens=0, tokenizer=exact_tokenizer, keep_last=0)
        self.assertTrue(trimmer.fits([]))
        self.assertFalse(trimmer.fits([msg("user", "x")]))


if __name__ == "__main__":
    unittest.main()
