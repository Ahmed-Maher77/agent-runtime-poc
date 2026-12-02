# HITL Confidence Escalation Calibration Report

- **Dataset:** `data/historical_confidence.json` (100 labeled samples)
- **Objective:** Minimize `fn_cost * FN + fp_cost * FP` (`fn_cost=5.0`, `fp_cost=1.0`) subject to error recall >= `85.00%`
- **Calibrated Threshold:** `0.75` (escalate when `confidence < 0.75`)

## Chosen Threshold Confusion Counts

| Metric | Value |
|---|---:|
| True Positives (TP: escalated & incorrect) | 52 |
| False Positives (FP: escalated & correct) | 11 |
| False Negatives (FN: auto-approved & incorrect) | 2 |
| True Negatives (TN: auto-approved & correct) | 35 |
| Precision | 82.54% |
| Recall (Error Capture) | 96.30% |
| F1 Score | 0.8889 |
| F2 Score | 0.9319 |
| Escalation Rate | 63.00% |
| Total Weighted Cost | 21.00 |

## Candidate Threshold Sweep Excerpt

| Threshold | TP | FP | FN | TN | Precision | Recall | Escalation Rate | Total Cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 22 | 0 | 32 | 46 | 100.00% | 40.74% | 22.00% | 160.00 |
| 0.60 | 32 | 1 | 22 | 45 | 96.97% | 59.26% | 33.00% | 111.00 |
| 0.70 | 47 | 5 | 7 | 41 | 90.38% | 87.04% | 52.00% | 40.00 |
| 0.75 (chosen) | 52 | 11 | 2 | 35 | 82.54% | 96.30% | 63.00% | 21.00 |
| 0.80 | 53 | 20 | 1 | 26 | 72.60% | 98.15% | 73.00% | 25.00 |
| 0.85 | 53 | 30 | 1 | 16 | 63.86% | 98.15% | 83.00% | 35.00 |
| 0.90 | 54 | 38 | 0 | 8 | 58.70% | 100.00% | 92.00% | 38.00 |
