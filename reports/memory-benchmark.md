# Memory Vector Retrieval Benchmark

- **Dataset:** `data/memory_benchmark_facts.json` (40 labeled facts, 20 queries)
- **Timed Queries per Embedder:** 300 (15 rounds x 20 queries)

## Recall & Latency Results

| Embedder | Dim | Ingest (ms) | Recall@1 | Recall@3 | Recall@5 | MRR | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TfidfSvdEmbedder (dim=32) | 32 | 9.057 | 90.00% | 95.00% | 100.00% | 0.9292 | 6.841 | 6.765 | 9.099 | 11.410 |
| HashingEmbedder (dim=128) | 128 | 8.971 | 50.00% | 65.00% | 80.00% | 0.5992 | 5.337 | 5.466 | 6.649 | 7.405 |
