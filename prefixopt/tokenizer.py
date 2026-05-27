"""Tokenization utilities for prefix analysis."""

from __future__ import annotations
from typing import Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    """Protocol for tokenizers used by prefixopt."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


class WordTokenizer:
    """Whitespace tokenizer that assigns integer IDs to unique words.

    Useful as a zero-dependency fallback when tiktoken is unavailable.
    Prefix overlap measurements will be approximate (word-level rather
    than subword-level), but relative comparisons remain valid.
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._reverse: dict[int, str] = {}
        self._next_id: int = 0

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        for word in text.split():
            if word not in self._vocab:
                self._vocab[word] = self._next_id
                self._reverse[self._next_id] = word
                self._next_id += 1
            tokens.append(self._vocab[word])
        return tokens

    def decode(self, tokens: list[int]) -> str:
        return " ".join(self._reverse.get(t, "<UNK>") for t in tokens)


class TiktokenTokenizer:
    """Wrapper around tiktoken for accurate BPE tokenization.

    Uses cl100k_base by default, which covers GPT-4, Claude, and most
    modern LLMs with reasonable fidelity.
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken

        self._enc = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self._enc.decode(tokens)


def get_tokenizer(name: str = "tiktoken") -> Tokenizer:
    """Factory for tokenizers.

    Args:
        name: "tiktoken" (default, falls back to word-level if unavailable)
              or "word" for the simple whitespace tokenizer.
    """
    if name == "tiktoken":
        try:
            return TiktokenTokenizer()
        except (ImportError, Exception):
            return WordTokenizer()
    return WordTokenizer()
