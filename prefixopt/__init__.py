"""prefixopt: Prompt structure optimizer for LLM API prefix cache hit rates."""

from .analyzer import PrefixAnalyzer, longest_common_prefix_length
from .optimizer import BatchOptimizer, TemplateOptimizer
from .simulator import (
    CacheSimulator,
    CostModel,
    SimulationResult,
    ANTHROPIC_SONNET,
    OPENAI_GPT4O,
)
from .tokenizer import get_tokenizer, TiktokenTokenizer, WordTokenizer

__all__ = [
    "PrefixAnalyzer",
    "BatchOptimizer",
    "TemplateOptimizer",
    "CacheSimulator",
    "CostModel",
    "SimulationResult",
    "ANTHROPIC_SONNET",
    "OPENAI_GPT4O",
    "get_tokenizer",
    "TiktokenTokenizer",
    "WordTokenizer",
    "longest_common_prefix_length",
]
