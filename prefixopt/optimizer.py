"""Prompt reordering and template restructuring for prefix cache optimization."""

from __future__ import annotations

import numpy as np

from .analyzer import longest_common_prefix_length
from .tokenizer import Tokenizer, get_tokenizer


class BatchOptimizer:
    """Reorders a batch of prompts to maximize sequential prefix cache hits.

    Uses a greedy nearest-neighbor heuristic on the prefix overlap graph.
    Starting from a seed prompt, each step selects the unvisited prompt
    whose token prefix overlaps most with the current prompt. This is
    analogous to solving TSP with maximum-weight edges (prefix sharing)
    rather than minimum-weight edges (distance).

    For N prompts the algorithm runs in O(N^2 * L) time where L is the
    average prompt length in tokens. Practical for batches up to ~10K.
    """

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self.tokenizer = tokenizer or get_tokenizer()

    def optimize(
        self, prompts: list[str], seed: int = 0
    ) -> tuple[list[str], list[int]]:
        """Reorder prompts for maximum prefix cache hits.

        Args:
            prompts: List of prompt strings to reorder.
            seed: Index of the first prompt in the optimized order.

        Returns:
            A tuple of (reordered_prompts, original_indices) where
            original_indices[i] is the position of the i-th reordered
            prompt in the original list.
        """
        n = len(prompts)
        if n <= 1:
            return list(prompts), list(range(n))

        token_lists = [self.tokenizer.encode(p) for p in prompts]

        # Precompute pairwise prefix overlap lengths
        overlap = np.zeros((n, n), dtype=np.int32)
        for i in range(n):
            for j in range(i + 1, n):
                lcp = longest_common_prefix_length(token_lists[i], token_lists[j])
                overlap[i, j] = lcp
                overlap[j, i] = lcp

        # Greedy nearest-neighbor walk
        visited = np.zeros(n, dtype=bool)
        order: list[int] = [seed]
        visited[seed] = True

        for _ in range(n - 1):
            current = order[-1]
            row = overlap[current].copy()
            row[visited] = -1
            best_next = int(np.argmax(row))
            if row[best_next] < 0:
                # All remaining have zero overlap; pick the first unvisited
                best_next = int(np.argmin(visited))
            order.append(best_next)
            visited[best_next] = True

        reordered = [prompts[i] for i in order]
        return reordered, order

    def optimize_with_seed_search(
        self, prompts: list[str], n_seeds: int = 5
    ) -> tuple[list[str], list[int]]:
        """Try multiple seed prompts and return the best ordering.

        Tests n_seeds different starting points and picks the one that
        yields the highest total sequential prefix overlap.
        """
        if len(prompts) <= 1:
            return list(prompts), list(range(len(prompts)))

        token_lists = [self.tokenizer.encode(p) for p in prompts]
        best_score = -1
        best_result = (list(prompts), list(range(len(prompts))))

        seeds = np.linspace(0, len(prompts) - 1, min(n_seeds, len(prompts)), dtype=int)

        for seed in seeds:
            reordered, order = self.optimize(prompts, seed=int(seed))
            # Score: total sequential prefix overlap
            reordered_tokens = [token_lists[i] for i in order]
            score = sum(
                longest_common_prefix_length(reordered_tokens[i], reordered_tokens[i + 1])
                for i in range(len(reordered_tokens) - 1)
            )
            if score > best_score:
                best_score = score
                best_result = (reordered, order)

        return best_result


class TemplateOptimizer:
    """Restructures prompt templates so shared content leads.

    When multiple requests use the same template but with different
    variable content (user queries, document excerpts, etc.), placing
    static content at the front of the template maximizes the prefix
    shared across requests. Variable content goes last so that the
    prefix cache can serve the static portion from cache.
    """

    @staticmethod
    def optimize_parts(parts: list[dict]) -> list[dict]:
        """Reorder template parts for maximum prefix sharing.

        Each part should be a dict with:
          - "content": the text content
          - "type": "static" or "variable"
          - "label": (optional) descriptive label

        Static parts move to the front, sorted longest-first.
        Variable parts move to the back, preserving original order.
        """
        static = [p for p in parts if p.get("type") == "static"]
        variable = [p for p in parts if p.get("type") == "variable"]

        static.sort(key=lambda p: len(p.get("content", "")), reverse=True)
        return static + variable

    @staticmethod
    def restructure(
        system_prompt: str,
        few_shot_examples: str,
        user_query: str,
    ) -> str:
        """Build a prompt with static content first, variable content last.

        This is the simplest restructuring: system prompt and few-shot
        examples form a shared prefix, with the per-request user query
        appended at the end.
        """
        sections = []
        if system_prompt:
            sections.append(system_prompt)
        if few_shot_examples:
            sections.append(few_shot_examples)
        sections.append(user_query)
        return "\n\n".join(sections)
