"""Generate the before/after comparison chart for prefixopt.

Runs the full optimization pipeline on a realistic workload (15 distinct
prefix families from 5 categories x 3 variants), collects metrics across
multiple cache sizes, and produces docs/before_after.png with:
  - Left panel:  grouped bar chart of key metrics at cache_capacity=5
  - Right panel: cache hit rate vs cache capacity for both orderings

Run from repo root:
    python benchmark.py
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prefixopt import (
    BatchOptimizer,
    CacheSimulator,
    PrefixAnalyzer,
    ANTHROPIC_SONNET,
)
from examples.workload_generator import generate_workload


def run_benchmark() -> dict:
    """Run the full benchmark across multiple cache sizes."""
    workload = generate_workload(n_requests=500, seed=42)
    print(f"  Workload: {len(workload.prompts)} requests, "
          f"{workload.num_unique_prefixes} unique prefixes")

    analyzer = PrefixAnalyzer()
    optimizer = BatchOptimizer()

    # Optimize once (reorder is independent of cache size)
    opt_prompts, _ = optimizer.optimize_with_seed_search(workload.prompts, n_seeds=5)

    # Sequential (cache=1) analysis for average hit length metric
    orig_tokens = analyzer.tokenize_all(workload.prompts)
    opt_tokens = analyzer.tokenize_all(opt_prompts)
    orig_seq = analyzer.sequential_cache_stats(orig_tokens)
    opt_seq = analyzer.sequential_cache_stats(opt_tokens)

    # Sweep cache sizes
    cache_sizes = [1, 2, 3, 5, 8, 10, 15, 20, 50]
    orig_hit_rates: list[float] = []
    opt_hit_rates: list[float] = []
    orig_costs: list[float] = []
    opt_costs: list[float] = []

    for cap in cache_sizes:
        sim = CacheSimulator(cost_model=ANTHROPIC_SONNET, cache_capacity=cap)
        r_orig = sim.simulate(workload.prompts)
        r_opt = sim.simulate(opt_prompts)
        orig_hit_rates.append(r_orig.cache_hit_rate * 100)
        opt_hit_rates.append(r_opt.cache_hit_rate * 100)
        orig_costs.append(r_orig.total_cost)
        opt_costs.append(r_opt.total_cost)

    # Primary comparison at cache_capacity=5
    primary_idx = cache_sizes.index(5)
    sim5 = CacheSimulator(cost_model=ANTHROPIC_SONNET, cache_capacity=5)
    r5_orig = sim5.simulate(workload.prompts)
    r5_opt = sim5.simulate(opt_prompts)
    no_cache_cost = r5_orig.cost_without_cache

    return {
        # Primary metrics (cache=5)
        "orig_cache_hit_rate": orig_hit_rates[primary_idx],
        "opt_cache_hit_rate": opt_hit_rates[primary_idx],
        "orig_cost": orig_costs[primary_idx],
        "opt_cost": opt_costs[primary_idx],
        "no_cache_cost": no_cache_cost,
        "orig_savings_pct": r5_orig.cost_savings_pct,
        "opt_savings_pct": r5_opt.cost_savings_pct,
        "cost_reduction_pct": (
            (r5_orig.total_cost - r5_opt.total_cost) / r5_orig.total_cost * 100
        ),
        # Sequential stats
        "orig_avg_hit_len": orig_seq["avg_hit_length"],
        "opt_avg_hit_len": opt_seq["avg_hit_length"],
        # Sweep data
        "cache_sizes": cache_sizes,
        "orig_hit_rates": orig_hit_rates,
        "opt_hit_rates": opt_hit_rates,
        "orig_costs": orig_costs,
        "opt_costs": opt_costs,
        # Cumulative cost (cache=5)
        "orig_cumulative": r5_orig.cumulative_costs,
        "opt_cumulative": r5_opt.cumulative_costs,
        # Meta
        "n_requests": len(workload.prompts),
        "total_tokens": orig_seq["total_tokens"],
        "n_prefixes": workload.num_unique_prefixes,
    }


def generate_chart(m: dict, output_path: str) -> None:
    """Generate the before/after comparison chart."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 5.5), gridspec_kw={"wspace": 0.35}
    )
    fig.patch.set_facecolor("white")

    c_orig = "#4a6fa5"
    c_opt = "#e07a3a"

    # --- Left panel: grouped bar chart (cache_capacity=5) ---
    categories = [
        "Cache Hit\nRate (%)",
        "Cost Savings\nvs No Cache (%)",
        "Avg Prefix Hit\nLength (tokens)",
    ]
    orig_vals = [m["orig_cache_hit_rate"], m["orig_savings_pct"], m["orig_avg_hit_len"]]
    opt_vals = [m["opt_cache_hit_rate"], m["opt_savings_pct"], m["opt_avg_hit_len"]]

    x = np.arange(len(categories))
    width = 0.32

    bars1 = ax1.bar(
        x - width / 2, orig_vals, width,
        label="Random order", color=c_orig, edgecolor="white", linewidth=0.5,
    )
    bars2 = ax1.bar(
        x + width / 2, opt_vals, width,
        label="Optimized order", color=c_opt, edgecolor="white", linewidth=0.5,
    )

    for bar_group in [bars1, bars2]:
        for bar in bar_group:
            h = bar.get_height()
            fmt = f"{h:.1f}" if h < 1000 else f"{h:.0f}"
            ax1.annotate(
                fmt,
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9)
    ax1.set_ylabel("Value", fontsize=10)
    ax1.set_title(
        f"Key Metrics (cache capacity = 5, {m['n_prefixes']} prefix families)",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax1.set_ylim(0, max(max(orig_vals), max(opt_vals)) * 1.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Right panel: cache hit rate vs cache capacity ---
    sizes = m["cache_sizes"]
    ax2.plot(sizes, m["orig_hit_rates"], "o-", color=c_orig, linewidth=2,
             markersize=6, label="Random order")
    ax2.plot(sizes, m["opt_hit_rates"], "s-", color=c_opt, linewidth=2,
             markersize=6, label="Optimized order")

    # Shade the gap
    ax2.fill_between(
        sizes, m["orig_hit_rates"], m["opt_hit_rates"],
        alpha=0.12, color=c_opt,
    )

    # Annotate the gap at cache=5
    idx5 = sizes.index(5)
    gap = m["opt_hit_rates"][idx5] - m["orig_hit_rates"][idx5]
    mid_y = (m["opt_hit_rates"][idx5] + m["orig_hit_rates"][idx5]) / 2
    ax2.annotate(
        f"+{gap:.1f}pp",
        xy=(5, mid_y), xytext=(40, 0),
        textcoords="offset points",
        fontsize=10, fontweight="bold", color=c_opt,
        arrowprops=dict(arrowstyle="->", color=c_opt, lw=1.2),
    )

    ax2.set_xlabel("Cache capacity (entries)", fontsize=10)
    ax2.set_ylabel("Cache hit rate (%)", fontsize=10)
    ax2.set_title("Cache Hit Rate vs Cache Capacity", fontsize=11, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax2.set_ylim(0, 105)
    ax2.set_xticks(sizes)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.axhline(y=100, color="#cccccc", linewidth=0.5, linestyle=":")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Chart saved to {output_path}")


def main() -> None:
    print("Running prefix cache benchmark...")
    print("-" * 48)
    m = run_benchmark()

    print(f"\nResults ({m['n_requests']} requests, {m['total_tokens']:,} tokens, "
          f"{m['n_prefixes']} prefix families):")
    print(f"  Cache hit rate (cap=5):  {m['orig_cache_hit_rate']:.1f}% -> "
          f"{m['opt_cache_hit_rate']:.1f}%")
    print(f"  Cost savings vs no cache: {m['orig_savings_pct']:.1f}% -> "
          f"{m['opt_savings_pct']:.1f}%")
    print(f"  Cost reduction (opt vs random): {m['cost_reduction_pct']:.1f}%")
    print(f"  Avg sequential hit length: {m['orig_avg_hit_len']:.0f} -> "
          f"{m['opt_avg_hit_len']:.0f} tokens")
    print(f"  Total cost (cap=5): ${m['orig_cost']:.4f} -> ${m['opt_cost']:.4f}")
    print(f"  No-cache cost: ${m['no_cache_cost']:.4f}")

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "docs", "before_after.png"
    )
    generate_chart(m, output_path)


if __name__ == "__main__":
    main()
