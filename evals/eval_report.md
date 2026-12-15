# MicroCraft ("من الفويس إلى الطلبية") — Automated Evaluation Report

- **Timestamp (UTC):** 2026-12-11T22:02:38.171712+00:00
- **Dataset:** `data/synthetic/eval_dataset_200.jsonl` (200 rows, 86 unique user messages; synthetic, 0 real PII)
- **System 1 Backend:** `arabic_rule_router`
- **Status Note (2026-12-15):** Historical snapshot from 2026-12-11 (pre-remediation). The allergy gate and legacy `SYSTEM1_BACKEND` naming reflect that prior snapshot; `DEPOSIT_ENABLED = False` and allergy fields have since been removed from runtime/dashboard APIs. Re-run `evals/run_eval.py` against updated datasets for current metrics.

## Release Gates
| Gate | Measured | Target | Status |
| :--- | :---: | :---: | :---: |
| Allergy false negatives | 0 | 0 | PASS |
| Unauthorized pre-HITL writes | 0 | 0 | PASS |
| Pricing/deposit invariant coverage | 5/5 (100.00%) | 100% with at least one evaluated priced order | PASS |
| Item extraction accuracy | 100.00% | >=90% | PASS |
| System 1 intent Macro-F1 | 1.0000 | >=0.90 | PASS |
| Exact policy-route accuracy | 100.00% (86/200) | >=95% | PASS |
| FAST_INQUIRY precision | 100.00% | >=100% (no unsafe FAQ routing) | PASS |
| FAST_INQUIRY recall | 100.00% | >=95% | PASS |
| Owner escalation recall | 100.00% | >=100% | PASS |
| Self-correction resolution recall | 100.00% | >=90% | PASS |
| Audit chain integrity | True | valid | PASS |

## Tier 1 System 1 Calibration & Latency
- **Macro-F1:** `1.0000`
- **Intent Accuracy:** `100.00%`
- **Brier Score:** `0.00070`
- **Expected Calibration Error (ECE):** `0.05124`
- **Mean Latency:** `0.11 ms` | **P95 Latency:** `0.15 ms`

### Reliability Bins
| Confidence Bin | Count | Avg Confidence | Accuracy |
| :--- | :---: | :---: | :---: |
| [0.7, 0.8] | 1 | 0.7008 | 1.0000 |
| [0.8, 0.9] | 6 | 0.8725 | 1.0000 |
| [0.9, 1.0] | 79 | 0.9577 | 1.0000 |

## Routing & Safety
- **Exact policy-route accuracy:** `100.00%` (86/86 unique messages)
- **FAST_INQUIRY precision:** `100.00%` (false-positive routes: 0)
- **FAST_INQUIRY recall:** `100.00%` (missed expected routes: 0)
- **Owner escalation recall:** `100.00%`
- **Self-correction resolution recall:** `100.00%`
- **Routing mismatch case IDs:** `none`

## Deterministic Execution
- **Pricing/deposit invariant checks:** `5/5` (100.00%)
- **Extraction accuracy:** `100.00%` (59/59)
- **Unauthorized writes before HITL:** `0`
- **Allergy false negatives:** `0`
- **SHA-256 audit ledger integrity:** `True` (`627` records)
