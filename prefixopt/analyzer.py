"""Trie-based prefix analysis for prompt collections."""

from __future__ import annotations

import numpy as np

from .tokenizer import Tokenizer, get_tokenizer


def longest_common_prefix_length(a: list[int], b: list[int]) -> int:
    """Return the number of leading tokens shared by two sequences."""
    bound = min(len(a), len(b))
    for i in range(bound):
        if a[i] != b[i]:
            return i
    return bound


class PrefixAnalyzer:
    """Analyzes prefix sharing patterns across a collection of prompts.

    The core question this answers: given a set of prompts processed
    sequentially through an API with prefix caching, how much token
    overlap exists and how does request ordering affect cache hit rates?
    """

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self.tokenizer = tokenizer or get_tokenizer()

    def tokenize_all(self, prompts: list[str]) -> list[list[int]]:
        """Tokenize every prompt in the collection."""
        return [self.tokenizer.encode(p) for p in prompts]

    def pairwise_prefix_matrix(self, token_lists: list[list[int]]) -> np.ndarray:
        """Compute an NxN matrix where entry (i, j) is the longest common
        prefix length between prompts i and j.

        This matrix drives the batch optimizer: prompts with high overlap
        should be adjacent in the request sequence.
        """
        n = len(token_lists)
        matrix = np.zeros((n, n), dtype=np.int32)
        for i in range(n):
            for j in range(i + 1, n):
                lcp = longest_common_prefix_length(token_lists[i], token_lists[j])
                matrix[i, j] = lcp
                matrix[j, i] = lcp
        return matrix

    def sequential_cache_stats(
        self, token_lists: list[list[int]]
    ) -> dict[str, float | int]:
        """Compute cache statistics for prompts processed in their given order.

        Models a simple sequential cache: each request can reuse the prefix
        it shares with the immediately preceding request.
        """
        if not token_lists:
            return {
                "total_tokens": 0,
                "cache_hit_tokens": 0,
                "cache_hit_rate": 0.0,
                "avg_hit_length": 0.0,
            }

        total_tokens = sum(len(t) for t in token_lists)
        cache_hit_tokens = 0

        for i in range(1, len(token_lists)):
            lcp = longest_common_prefix_length(token_lists[i], token_lists[i - 1])
            cache_hit_tokens += lcp

        n_transitions = len(token_lists) - 1
        return {
            "total_tokens": total_tokens,
            "cache_hit_tokens": cache_hit_tokens,
            "cache_hit_rate": (
                cache_hit_tokens / total_tokens if total_tokens > 0 else 0.0
            ),
            "avg_hit_length": (
                cache_hit_tokens / n_transitions if n_transitions > 0 else 0.0
            ),
        }

    def collection_stats(self, prompts: list[str]) -> dict[str, float | int]:
        """Compute summary statistics for a prompt collection.

        Returns prompt count, total tokens, average prompt length,
        and pairwise prefix overlap metrics.
        """
        token_lists = self.tokenize_all(prompts)
        total_tokens = sum(len(t) for t in token_lists)
        avg_length = total_tokens / len(token_lists) if token_lists else 0

        if len(token_lists) > 1:
            matrix = self.pairwise_prefix_matrix(token_lists)
            upper = matrix[np.triu_indices_from(matrix, k=1)]
            avg_overlap = float(np.mean(upper))
            max_overlap = int(np.max(upper))
            median_overlap = float(np.median(upper))
        else:
            avg_overlap = 0.0
            max_overlap = 0
            median_overlap = 0.0

        return {
            "num_prompts": len(prompts),
            "total_tokens": total_tokens,
            "avg_prompt_length": avg_length,
            "avg_pairwise_prefix_overlap": avg_overlap,
            "max_pairwise_prefix_overlap": max_overlap,
            "median_pairwise_prefix_overlap": median_overlap,
        }
