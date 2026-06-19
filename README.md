# llm-conversation-trim

[![CI](https://github.com/MukundaKatta/llm-conversation-trim/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-conversation-trim/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Trim a conversation list to fit a token budget while always preserving the
system message and the most recent messages. Zero runtime dependencies.**

LLM context windows are finite. When a conversation grows past your token
budget you have to drop messages — but not blindly: the system prompt and the
latest turns carry the most signal. `ConversationTrimmer` removes the oldest
non-system, non-recent messages first, stopping as soon as the conversation
fits. The input list is never mutated.

## Install

```bash
pip install llm-conversation-trim
```

Or from source:

```bash
pip install git+https://github.com/MukundaKatta/llm-conversation-trim.git
```

## Use

```python
from llm_conversation_trim import ConversationTrimmer

trimmer = ConversationTrimmer(max_tokens=4096)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi, how can I help?"},
    # ... many more turns ...
    {"role": "user", "content": "What did we decide earlier?"},
]

result = trimmer.trim(messages)

result.messages          # trimmed conversation, ready to send to the LLM
result.original_count    # number of messages before trimming
result.trimmed_count     # number of messages removed
result.tokens_before     # token total before trimming
result.tokens_after      # token total after trimming
```

`trim()` returns a `TrimResult`; the conversation you passed in is left
untouched.

## How it decides what to drop

1. Count the tokens of the whole conversation.
2. If it already fits the budget, return it unchanged.
3. Otherwise, remove messages that are **neither** the system message **nor**
   among the last `keep_last` messages, oldest first.
4. Stop as soon as the conversation fits — or when nothing else can be removed
   (the system message and the protected tail are never dropped, even if they
   alone exceed the budget).

```python
# keep_last controls how many recent messages are always preserved (default 2)
trimmer = ConversationTrimmer(max_tokens=4096, keep_last=4)
```

## Custom tokenizers

By default tokens are estimated with a dependency-free `len(text) // 4`
heuristic. Pass any `Callable[[str], int]` to use a real tokenizer:

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
trimmer = ConversationTrimmer(
    max_tokens=4096,
    tokenizer=lambda text: len(enc.encode(text)),
)
```

## Helpers

```python
trimmer.token_count(messages)   # total tokens for a message list
trimmer.fits(messages)          # True if within the token budget
trimmer.max_tokens              # the configured budget ceiling
trimmer.keep_last               # how many recent messages are preserved
```

## Typing

The package is [PEP 561](https://peps.python.org/pep-0561/) compliant: it ships
inline type hints and a `py.typed` marker, so `mypy` and `pyright` pick up the
types automatically when you depend on it.

## What it does NOT do

- No HTTP. It never talks to any LLM provider.
- No exact tokenization by default. The built-in estimate is a heuristic;
  supply a real tokenizer for byte-accurate budgets.
- No summarization. Dropped messages are removed, not condensed.

## Development

```bash
pip install -e ".[dev]"
pytest -v
ruff check .
```

The test suite also runs with the standard library alone — no pytest or other
third-party packages required:

```bash
python3 -m unittest discover -s tests
```

## License

MIT
