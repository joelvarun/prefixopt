"""LRU prefix cache simulation with real-world cost modeling."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from .analyzer import longest_common_prefix_length
from .tokenizer import Tokenizer, get_tokenizer


@dataclass
class CostModel:
    """API pricing model for LLM inference.

    Prices are in dollars per million tokens. Cached tokens are billed
    at a reduced rate by all major providers.
    """

    name: str
    input_price_per_mtok: float
    cached_price_per_mtok: float
    output_price_per_mtok: float = 15.0

    def input_cost(self, tokens: int) -> float:
        """Cost for full-price input tokens."""
        return tokens * self.input_price_per_mtok / 1_000_000

    def cached_cost(self, tokens: int) -> float:
        """Cost for cache-hit input tokens."""
        return tokens * self.cached_price_per_mtok / 1_000_000

    def request_cost(self, total_tokens: int, cache_hit_tokens: int) -> float:
        """Total input cost for one request given its cache hit count."""
        miss_tokens = total_tokens - cache_hit_tokens
        return self.input_cost(miss_tokens) + self.cached_cost(cache_hit_tokens)

    @property
    def savings_ratio(self) -> float:
        """Fraction saved per cached token vs. full-price token."""
        return 1.0 - (self.cached_price_per_mtok / self.input_price_per_mtok)


# Real-world API pricing as of early 2026
ANTHROPIC_SONNET = CostModel(
    name="Claude 4 Sonnet",
    input_price_per_mtok=3.00,
    cached_price_per_mtok=0.30,
    output_price_per_mtok=15.00,
)

OPENAI_GPT4O = CostModel(
    name="GPT-4o",
    input_price_per_mtok=2.50,
    cached_price_per_mtok=1.25,
    output_price_per_mtok=10.00,
)

ANTHROPIC_OPUS = CostModel(
    name="Claude 4 Opus",
    input_price_per_mtok=15.00,
    cached_price_per_mtok=1.50,
    output_price_per_mtok=75.00,
)


@dataclass
class SimulationResult:
    """Aggregated results from a prefix cache simulation."""

    total_requests: int = 0
    total_input_tokens: int = 0
    total_cache_hits: int = 0
    total_cache_misses: int = 0
    total_cost: float = 0.0
    cost_without_cache: float = 0.0
    per_request_hits: list[int] = field(default_factory=list)
    per_request_costs: list[float] = field(default_factory=list)
    cumulative_costs: list[float] = field(default_factory=list)

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of total input tokens served from cache."""
        if self.total_input_tokens == 0:
            return 0.0
        return self.total_cache_hits / self.total_input_tokens

    @property
    def cost_savings_pct(self) -> float:
        """Percentage cost reduction compared to no caching."""
        if self.cost_without_cache == 0:
            return 0.0
        return (
            (self.cost_without_cache - self.total_cost) / self.cost_without_cache * 100
        )

    @property
    def avg_cache_hit_length(self) -> float:
        """Average number of cache-hit tokens per request."""
        if self.total_requests == 0:
            return 0.0
        return self.total_cache_hits / self.total_requests


class PrefixCache:
    """LRU cache storing token-level prefixes.

    Models the server-side prefix cache used by LLM API providers.
    On each request, the cache finds its stored entry with the longest
    common prefix. Matched tokens are cache hits (cheaper). The full
    request sequence then replaces or refreshes the cache entry.
    """

    def __init__(self, capacity: int = 50) -> None:
        self._entries: OrderedDict[int, list[int]] = OrderedDict()
        self._capacity = capacity
        self._next_id: int = 0

    def lookup(self, tokens: list[int]) -> int:
        """Return the number of leading tokens that match a cached entry."""
        best_match = 0
        best_key: int | None = None

        for key, cached_tokens in self._entries.items():
            lcp = longest_common_prefix_length(tokens, cached_tokens)
            if lcp > best_match:
                best_match = lcp
                best_key = key

        if best_key is not None:
            self._entries.move_to_end(best_key)

        return best_match

    def insert(self, tokens: list[int]) -> None:
        """Add or refresh a token sequence in the cache."""
        for key, cached in self._entries.items():
            if cached == tokens:
                self._entries.move_to_end(key)
                return

        if len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)

        self._entries[self._next_id] = list(tokens)
        self._next_id += 1

    def clear(self) -> None:
        """Remove all entries."""
        self._entries.clear()


class CacheSimulator:
    """Simulates prefix caching over a sequence of LLM API requests.

    Processes prompts in order, maintaining an LRU prefix cache. For each
    request, it computes the cache hit length, calculates the cost using
    the given pricing model, and records per-request and cumulative stats.
    """

    def __init__(
        self,
        cost_model: CostModel | None = None,
        cache_capacity: int = 50,
        tokenizer: Tokenizer | None = None,
        min_prefix_tokens: int = 0,
    ) -> None:
        self.cost_model = cost_model or ANTHROPIC_SONNET
        self.cache_capacity = cache_capacity
        self.tokenizer = tokenizer or get_tokenizer()
        self.min_prefix_tokens = min_prefix_tokens

    def simulate(self, prompts: list[str]) -> SimulationResult:
        """Run the cache simulation over a prompt sequence.

        Args:
            prompts: Ordered list of prompt strings to process.

        Returns:
            SimulationResult with per-request and aggregate statistics.
        """
        cache = PrefixCache(self.cache_capacity)
        result = SimulationResult()
        cumulative = 0.0

        for prompt in prompts:
            tokens = self.tokenizer.encode(prompt)
            n_tokens = len(tokens)

            hit_length = cache.lookup(tokens)
            if hit_length < self.min_prefix_tokens:
                hit_length = 0

            cost = self.cost_model.request_cost(n_tokens, hit_length)
            cost_no_cache = self.cost_model.input_cost(n_tokens)

            cache.insert(tokens)

            result.total_requests += 1
            result.total_input_tokens += n_tokens
            result.total_cache_hits += hit_length
            result.total_cache_misses += n_tokens - hit_length
            result.total_cost += cost
            result.cost_without_cache += cost_no_cache
            result.per_request_hits.append(hit_length)
            result.per_request_costs.append(cost)
            cumulative += cost
            result.cumulative_costs.append(cumulative)

        return result
