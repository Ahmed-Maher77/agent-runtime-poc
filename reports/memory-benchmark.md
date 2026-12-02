# Memory Vector Retrieval Benchmark

- **Dataset:** `data/memory_benchmark_facts.json` (40 labeled facts, 20 queries)
- **Timed Queries per Embedder:** 300 (15 rounds x 20 queries)

## Recall & Latency Results

| Embedder | Dim | Ingest (ms) | Recall@1 | Recall@3 | Recall@5 | MRR | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TfidfSvdEmbedder (dim=32) | 32 | 6.184 | 90.00% | 95.00% | 100.00% | 0.9292 | 4.101 | 4.312 | 5.456 | 6.225 |
| HashingEmbedder (dim=128) | 128 | 6.255 | 50.00% | 65.00% | 80.00% | 0.5992 | 3.397 | 3.549 | 4.215 | 4.713 |
