# MicroCraft ("من الفويس إلى الطلبية") — Automated Evaluation Report

- **Timestamp (UTC):** {timestamp}
- **Dataset:** `{dataset_path}` ({total_cases} rows, {unique_text_cases} unique user messages; synthetic, 0 real PII)
- **System 1 Backend:** `{system1_backend}`

## Release Gates
{quality_gates_table}

## Tier 1 System 1 Calibration & Latency
- **Macro-F1:** `{s1_macro_f1:.4f}`
- **Intent Accuracy:** `{s1_accuracy:.2f}%`
- **Brier Score:** `{s1_brier:.5f}`
- **Expected Calibration Error (ECE):** `{s1_ece:.5f}`
- **Mean Latency:** `{s1_mean_ms:.2f} ms` | **P95 Latency:** `{s1_p95_ms:.2f} ms`

### Reliability Bins
{reliability_bins_table}

## Routing & Safety
- **Exact policy-route accuracy:** `{route_accuracy_pct:.2f}%` ({route_hits}/{unique_text_cases} unique messages)
- **FAST_INQUIRY precision:** `{fast_inquiry_precision_pct:.2f}%` (false-positive routes: {fast_inquiry_fp})
- **FAST_INQUIRY recall:** `{fast_inquiry_recall_pct:.2f}%` (missed expected routes: {fast_inquiry_fn})
- **Owner escalation recall:** `{escalation_recall:.2f}%`
- **Self-correction resolution recall:** `{self_corr_rate:.2f}%`
- **Routing mismatch case IDs:** `{route_mismatch_ids}`

## Deterministic Execution
- **Pricing/deposit invariant checks:** `{invariant_passes}/{invariant_checks}` ({invariant_rate:.2f}%)
- **Extraction accuracy:** `{extraction_accuracy:.2f}%` ({extraction_hits}/{extraction_total})
- **Unauthorized writes before HITL:** `{unauthorized_writes}`
- **Allergy false negatives:** `{allergy_fn}`
- **SHA-256 audit ledger integrity:** `{audit_chain_valid}` (`{audit_record_count}` records)
