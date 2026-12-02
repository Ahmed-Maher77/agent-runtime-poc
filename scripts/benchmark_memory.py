"""Benchmark retrieval latency and recall@k on the labeled memory fact dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from agent_runtime.embeddings import Embedder, HashingEmbedder, TfidfSvdEmbedder
from agent_runtime.memory import TenantContext, VectorFactStore


def evaluate_embedder(
    name: str,
    embedder: Embedder,
    facts: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    *,
    timing_rounds: int = 15,
) -> dict[str, Any]:
    """Load facts into VectorFactStore and measure recall@k, MRR, and query latency."""
    ctx = TenantContext(tenant_id="bench", principal_id="benchmark-runner")
    store = VectorFactStore(embedder=embedder)

    ingest_start = time.perf_counter()
    store.add_facts(
        ctx,
        "bench",
        [(f["id"], f["topic"], f["text"]) for f in facts],
    )
    ingest_ms = (time.perf_counter() - ingest_start) * 1000.0

    recalls_1: list[float] = []
    recalls_3: list[float] = []
    recalls_5: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies_ms: list[float] = []

    for round_idx in range(timing_rounds):
        for q in queries:
            t0 = time.perf_counter()
            hits = store.search(ctx, "bench", q["query"], top_k=5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            if round_idx == 0:
                relevant = set(q["relevant_ids"])
                hit_ids = [h.fact.fact_id for h in hits]
                recalls_1.append(1.0 if relevant & set(hit_ids[:1]) else 0.0)
                recalls_3.append(1.0 if relevant & set(hit_ids[:3]) else 0.0)
                recalls_5.append(1.0 if relevant & set(hit_ids[:5]) else 0.0)
                rr = 0.0
                for rank, fid in enumerate(hit_ids, start=1):
                    if fid in relevant:
                        rr = 1.0 / rank
                        break
                reciprocal_ranks.append(rr)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "name": name,
        "dimension": embedder.dimension,
        "ingest_ms": round(ingest_ms, 3),
        "queries_timed": len(latencies_ms),
        "recall_at_1": round(float(np.mean(recalls_1)), 4),
        "recall_at_3": round(float(np.mean(recalls_3)), 4),
        "recall_at_5": round(float(np.mean(recalls_5)), 4),
        "mrr": round(float(np.mean(reciprocal_ranks)), 4),
        "mean_ms": round(float(np.mean(lat_arr)), 3),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "data" / "memory_benchmark_facts.json"
    report_path = root / "reports" / "memory-benchmark.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    facts: list[dict[str, Any]] = dataset["facts"]
    queries: list[dict[str, Any]] = dataset["queries"]

    tfidf_svd = TfidfSvdEmbedder(dim=32).fit([f["text"] for f in facts])
    hashing = HashingEmbedder(dim=128)

    results = [
        evaluate_embedder("TfidfSvdEmbedder (dim=32)", tfidf_svd, facts, queries),
        evaluate_embedder("HashingEmbedder (dim=128)", hashing, facts, queries),
    ]

    lines = [
        "# Memory Vector Retrieval Benchmark",
        "",
        f"- **Dataset:** `{dataset_path.relative_to(root).as_posix()}` "
        f"({len(facts)} labeled facts, {len(queries)} queries)",
        f"- **Timed Queries per Embedder:** {results[0]['queries_timed']} "
        f"(15 rounds x {len(queries)} queries)",
        "",
        "## Recall & Latency Results",
        "",
        "| Embedder | Dim | Ingest (ms) | Recall@1 | Recall@3 | Recall@5 | MRR | "
        "Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['dimension']} | {r['ingest_ms']:.3f} | "
            f"{r['recall_at_1']:.2%} | {r['recall_at_3']:.2%} | {r['recall_at_5']:.2%} | "
            f"{r['mrr']:.4f} | {r['mean_ms']:.3f} | {r['p50_ms']:.3f} | "
            f"{r['p95_ms']:.3f} | {r['p99_ms']:.3f} |"
        )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
