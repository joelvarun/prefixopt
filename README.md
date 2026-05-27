# prefixopt

Prompt structure optimizer that maximizes LLM API prefix cache hit rates, cutting inference costs by up to 69% through intelligent request reordering.

## Problem

Modern LLM APIs (Anthropic, OpenAI) cache KV tensors for prompt prefixes. When consecutive requests share a common prefix, the cached tokens are processed faster and billed at a reduced rate (up to 90% cheaper on Anthropic, 50% on OpenAI). But most applications send requests in natural arrival order, interleaving different prompt templates. This causes cache thrashing: the cache evicts one template's prefix to make room for another, and neither gets reused efficiently.

The gap between "caching exists" and "caching actually fires on your workload" is where money leaks.

## What it does

prefixopt analyzes a batch of LLM API requests, identifies their prefix sharing structure, and reorders them so that requests with shared prefixes are adjacent. This maximizes cache hit rates without changing the prompts themselves.

Three components:

1. **PrefixAnalyzer**: Tokenizes prompts, builds a pairwise prefix overlap matrix, and reports cache statistics for any request ordering.

2. **BatchOptimizer**: Reorders requests using a greedy nearest-neighbor heuristic on the prefix overlap graph. At each step, it selects the unvisited prompt whose prefix overlaps most with the current one (a maximum-weight TSP variant). Multi-seed search tests several starting points and returns the best ordering.

3. **CacheSimulator**: Simulates an LRU prefix cache over a request sequence with real API pricing models. Computes per-request and cumulative cost, cache hit rates, and savings relative to both no-caching and random-ordering baselines.

## Why it matters

Prefix caching is a provider-side feature, but its effectiveness depends entirely on client-side request ordering. A workload with 15 prompt template variants and a cache that holds 5 entries gets 67% cache hits in random order but 97.6% with optimized ordering. That is the difference between saving 60% and saving 88% on input token costs.

The optimization is free: no prompt changes, no model changes, no API changes. Just reorder the batch before sending it.

## Architecture

```mermaid
graph LR
    A[Prompt Batch] --> B[PrefixAnalyzer]
    B --> C[Pairwise Overlap Matrix]
    C --> D[BatchOptimizer]
    D --> E[Optimized Order]
    E --> F[CacheSimulator]
    F --> G[Cost Report]

    subgraph Analysis
        B
        C
    end

    subgraph Optimization
        D
    end

    subgraph Simulation
        F
        G
    end
```

The pipeline takes a list of prompt strings, tokenizes them (tiktoken cl100k_base by default), computes pairwise prefix overlap lengths, runs a greedy nearest-neighbor reordering, and simulates the resulting cache behavior with real API pricing.

## Results

![Before vs After](docs/before_after.png)

The benchmark uses a realistic workload of 500 requests across 5 prompt categories, each with 3 regional/contextual variants (15 distinct prefix families total). The LRU prefix cache holds 5 entries.

**Left panel**: Key metrics at cache capacity 5. Optimized ordering achieves 97.6% cache hit rate (vs 67.0% random), 87.9% cost savings vs no cache (vs 60.3% random), and 550 average prefix hit tokens per request (vs 155 random). The batch optimizer groups requests by prefix family so that consecutive requests share long prefixes, keeping cache entries warm.

**Right panel**: Cache hit rate across cache sizes from 1 to 50. The optimization provides the largest benefit exactly where it matters most: small caches. At cache capacity 1 (only the previous request's prefix is cached), random ordering gets ~25% hit rate while optimized gets ~98%. As cache grows large enough to hold all 15 prefix families, the gap closes because even random ordering rarely evicts a needed entry. The takeaway: optimization is most valuable under constrained cache budgets, which is the realistic production scenario.

At Anthropic's Claude Sonnet pricing ($3.00/Mtok input, $0.30/Mtok cached), the 500-request workload costs $0.3347 in random order and $0.1022 optimized, a 69.5% reduction. Extrapolated to 1M requests/month, that is $465 saved.

## How to run

### Install

```bash
git clone https://github.com/joelvarun/prefixopt.git
cd prefixopt
pip install -r requirements.txt
```

### Run the demo

```bash
python -m examples.demo
```

This generates a 500-request workload, analyzes prefix overlap, optimizes ordering, and simulates API costs with both Anthropic and OpenAI pricing.

### Run the benchmark (generates the chart)

```bash
python benchmark.py
```

Produces `docs/before_after.png` with real metrics from the optimization pipeline.

### Use as a library

```python
from prefixopt import BatchOptimizer, CacheSimulator, ANTHROPIC_SONNET

# Your batch of prompts (system prompt + user query each)
prompts = [
    "You are a helpful assistant.\n\nWhat is Python?",
    "You are a code reviewer.\n\nReview this function...",
    "You are a helpful assistant.\n\nExplain recursion.",
    "You are a code reviewer.\n\nCheck this SQL query...",
]

# Reorder for maximum prefix cache hits
optimizer = BatchOptimizer()
optimized, indices = optimizer.optimize(prompts)

# Simulate the cost difference
sim = CacheSimulator(cost_model=ANTHROPIC_SONNET, cache_capacity=5)
result_before = sim.simulate(prompts)
result_after = sim.simulate(optimized)

print(f"Cache hit rate: {result_before.cache_hit_rate:.1%} -> {result_after.cache_hit_rate:.1%}")
print(f"Cost: ${result_before.total_cost:.4f} -> ${result_after.total_cost:.4f}")
```

## Example output

```
================================================================
prefixopt demo: prefix cache optimization for LLM API calls
================================================================

[1] Generating workload (500 requests, 5 categories x 3 variants)...
    Requests: 500
    Unique prefix families: 15

[2] Analyzing prefix overlap in original order...
    Total tokens: 281,147
    Cache hit tokens: 77,321
    Cache hit rate: 27.5%
    Avg hit length: 155 tokens

[3] Optimizing request order (greedy nearest-neighbor)...
    Cache hit tokens: 274,534
    Cache hit rate: 97.6%
    Avg hit length: 550 tokens
    Improvement: +255% relative cache hit rate

[4] Simulating API costs (Claude 4 Sonnet pricing, cache capacity=5)...

    ORIGINAL ORDER:
      Cache hit rate: 67.0%
      Total cost:     $0.3347
      No-cache cost:  $0.8434
      Savings vs no cache: 60.3%

    OPTIMIZED ORDER:
      Cache hit rate: 97.6%
      Total cost:     $0.1022
      No-cache cost:  $0.8434
      Savings vs no cache: 87.9%

    Cost reduction from optimization: 69.5%
    Dollar savings per 500 requests: $0.2325
```

## Project structure

```
prefixopt/
  __init__.py          # Public API
  tokenizer.py         # Tiktoken wrapper with word-level fallback
  analyzer.py          # Pairwise prefix overlap analysis
  optimizer.py         # Greedy nearest-neighbor batch reordering
  simulator.py         # LRU prefix cache simulation with cost models
examples/
  workload_generator.py  # Realistic multi-template workload generation
  demo.py                # End-to-end demo script
docs/
  before_after.png       # Benchmark results chart
benchmark.py             # Chart generation script
requirements.txt
```
