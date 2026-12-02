"""Calibrate confidence escalation threshold on historical labeled decisions."""

from __future__ import annotations

from pathlib import Path

from agent_runtime.hitl import calibrate_threshold, load_historical_samples


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "data" / "historical_confidence.json"
    report_path = root / "reports" / "escalation-calibration.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    samples = load_historical_samples(dataset_path)
    result = calibrate_threshold(samples, fn_cost=5.0, fp_cost=1.0, min_error_recall=0.85)
    c = result.confusion
    selected_thresholds = {0.50, 0.60, 0.70, result.threshold, 0.80, 0.85, 0.90}
    sample_curve = [row for row in result.candidates if row.threshold in selected_thresholds]

    lines = [
        "# HITL Confidence Escalation Calibration Report",
        "",
        f"- **Dataset:** `{dataset_path.relative_to(root).as_posix()}` "
        f"({result.sample_count} labeled samples)",
        f"- **Objective:** Minimize `fn_cost * FN + fp_cost * FP` "
        f"(`fn_cost={result.fn_cost}`, `fp_cost={result.fp_cost}`) "
        f"subject to error recall >= `{result.min_error_recall:.2%}`",
        f"- **Calibrated Threshold:** `{result.threshold:.2f}` "
        f"(escalate when `confidence < {result.threshold:.2f}`)",
        "",
        "## Chosen Threshold Confusion Counts",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| True Positives (TP: escalated & incorrect) | {c.tp} |",
        f"| False Positives (FP: escalated & correct) | {c.fp} |",
        f"| False Negatives (FN: auto-approved & incorrect) | {c.fn} |",
        f"| True Negatives (TN: auto-approved & correct) | {c.tn} |",
        f"| Precision | {c.precision:.2%} |",
        f"| Recall (Error Capture) | {c.recall:.2%} |",
        f"| F1 Score | {c.f1:.4f} |",
        f"| F2 Score | {c.f2:.4f} |",
        f"| Escalation Rate | {c.escalation_rate:.2%} |",
        f"| Total Weighted Cost | {c.total_cost:.2f} |",
        "",
        "## Candidate Threshold Sweep Excerpt",
        "",
        "| Threshold | TP | FP | FN | TN | Precision | Recall | Escalation Rate | Total Cost |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sample_curve:
        marker = " (chosen)" if row.threshold == result.threshold else ""
        lines.append(
            f"| {row.threshold:.2f}{marker} | {row.tp} | {row.fp} | {row.fn} | {row.tn} | "
            f"{row.precision:.2%} | {row.recall:.2%} | "
            f"{row.escalation_rate:.2%} | {row.total_cost:.2f} |"
        )
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    print(result.confusion.model_dump())


if __name__ == "__main__":
    main()
