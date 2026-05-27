"""End-to-end demo of prefixopt: analyze, optimize, and simulate.

Generates a realistic workload, shows prefix overlap statistics before
and after optimization, and compares API costs using the cache simulator.

Run from the repo root:
    python -m examples.demo
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prefixopt import (
    PrefixAnalyzer,
    BatchOptimizer,
    CacheSimulator,
    ANTHROPIC_SONNET,
    OPENAI_GPT4O,
)
from examples.workload_generator import generate_workload


def main() -> None:
    print("=" * 64)
    print("prefixopt demo: prefix cache optimization for LLM API calls")
    print("=" * 64)

    # Step 1: Generate a realistic workload
    print("\n[1] Generating workload (500 requests, 5 categories x 3 variants)...")
    workload = generate_workload(n_requests=500, seed=42)
    print(f"    Requests: {len(workload.prompts)}")
    print(f"    Unique prefix families: {workload.num_unique_prefixes}")

    # Show template distribution
    from collections import Counter

    dist = Counter(workload.template_ids)
    for tpl, count in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"    {tpl}: {count} requests ({count / len(workload.prompts) * 100:.0f}%)")

    # Step 2: Analyze original (random) ordering
    analyzer = PrefixAnalyzer()
    print("\n[2] Analyzing prefix overlap in original order...")
    original_tokens = analyzer.tokenize_all(workload.prompts)
    original_stats = analyzer.sequential_cache_stats(original_tokens)
    print(f"    Total tokens: {original_stats['total_tokens']:,}")
    print(f"    Cache hit tokens: {original_stats['cache_hit_tokens']:,}")
    print(f"    Cache hit rate: {original_stats['cache_hit_rate']:.1%}")
    print(f"    Avg hit length: {original_stats['avg_hit_length']:.0f} tokens")

    # Step 3: Optimize batch ordering
    print("\n[3] Optimizing request order (greedy nearest-neighbor)...")
    optimizer = BatchOptimizer()
    optimized_prompts, order = optimizer.optimize_with_seed_search(
        workload.prompts, n_seeds=5
    )
    optimized_tokens = analyzer.tokenize_all(optimized_prompts)
    optimized_stats = analyzer.sequential_cache_stats(optimized_tokens)
    print(f"    Cache hit tokens: {optimized_stats['cache_hit_tokens']:,}")
    print(f"    Cache hit rate: {optimized_stats['cache_hit_rate']:.1%}")
    print(f"    Avg hit length: {optimized_stats['avg_hit_length']:.0f} tokens")
    improvement = (
        optimized_stats["cache_hit_rate"] / max(original_stats["cache_hit_rate"], 1e-9)
        - 1
    )
    print(f"    Improvement: {improvement:+.0%} relative cache hit rate")

    # Step 4: Simulate costs with realistic cache (5 entries for 15 prefix families)
    print("\n[4] Simulating API costs (Claude 4 Sonnet pricing, cache capacity=5)...")
    sim = CacheSimulator(cost_model=ANTHROPIC_SONNET, cache_capacity=5)

    result_original = sim.simulate(workload.prompts)
    result_optimized = sim.simulate(optimized_prompts)

    print(f"\n    ORIGINAL ORDER:")
    print(f"      Cache hit rate: {result_original.cache_hit_rate:.1%}")
    print(f"      Total cost:     ${result_original.total_cost:.4f}")
    print(f"      No-cache cost:  ${result_original.cost_without_cache:.4f}")
    print(f"      Savings vs no cache: {result_original.cost_savings_pct:.1f}%")

    print(f"\n    OPTIMIZED ORDER:")
    print(f"      Cache hit rate: {result_optimized.cache_hit_rate:.1%}")
    print(f"      Total cost:     ${result_optimized.total_cost:.4f}")
    print(f"      No-cache cost:  ${result_optimized.cost_without_cache:.4f}")
    print(f"      Savings vs no cache: {result_optimized.cost_savings_pct:.1f}%")

    direct_savings = (
        (result_original.total_cost - result_optimized.total_cost)
        / result_original.total_cost
        * 100
    )
    print(f"\n    Cost reduction from optimization: {direct_savings:.1f}%")
    print(
        f"    Dollar savings per 500 requests: "
        f"${result_original.total_cost - result_optimized.total_cost:.4f}"
    )

    # Step 5: GPT-4o comparison
    print("\n[5] Same workload with GPT-4o pricing...")
    sim_gpt = CacheSimulator(cost_model=OPENAI_GPT4O, cache_capacity=5)
    gpt_orig = sim_gpt.simulate(workload.prompts)
    gpt_opt = sim_gpt.simulate(optimized_prompts)
    gpt_savings = (gpt_orig.total_cost - gpt_opt.total_cost) / gpt_orig.total_cost * 100
    print(f"    Original cost:  ${gpt_orig.total_cost:.4f}")
    print(f"    Optimized cost: ${gpt_opt.total_cost:.4f}")
    print(f"    Reduction:      {gpt_savings:.1f}%")

    print("\n" + "=" * 64)
    print("Done. Run benchmark.py to generate the comparison chart.")
    print("=" * 64)


if __name__ == "__main__":
    main()
