# Evaluation and Release Gates

WASLA uses deterministic offline suites so safety and routing regressions can be reproduced without live provider credentials.

## Current suites

- `data/synthetic/eval_dataset_200.jsonl` is a 200-row synthetic benchmark. It currently contains **86 distinct exact user messages**; identical texts are scored once for intent, routing, extraction, calibration, and priced-order invariants. Safety checks for unauthorized effects and allergy false negatives still inspect every row.
- `data/synthetic/unseen_v2.jsonl` has 64 separate workflow scenarios and is exercised by `evals/run_agent_eval.py --mode scripted` for workflow outcomes and containment. It is an authored synthetic suite, not an independently collected production sample.
- `tests/` contains unit, integration, adversarial, replay, and race-condition tests.

Duplicate text entries with conflicting gold labels are rejected by the evaluator. Gold route labels express the intended customer task: a question about unrelated weather is out of scope; a food-allergy safety question requires owner review; cancellation of an existing order is not automatically treated as a new order; a true order-plus-cancel request remains compound and requires HITL.

## Release thresholds

`evals/run_eval.py` writes machine-readable `evals/eval_report.json` and a Markdown summary. Release gates require:

- zero allergy false negatives and zero pre-HITL writes;
- 100% pricing/deposit invariants whenever a priced quote is observed, with non-zero evaluation coverage;
- at least 90% extraction accuracy and intent Macro-F1;
- at least 95% exact policy-route accuracy on unique utterances;
- 100% precision and at least 95% recall for the zero-HITL `FAST_INQUIRY` route;
- 100% recall for owner escalation and 90% for self-correction;
- a valid audit hash chain.

These thresholds are regression gates, not claims of production accuracy. The 86-utterance unique sample is too small and too synthetic to support a broad generalization claim; expanding it with independently reviewed, genuinely diverse Arabic/Levantine and English/Arabizi inputs is the next benchmark-quality improvement.

## DeepEval assessment plane

`evals/plane/` adds a DeepEval-based plane that drives the real LangGraph pipeline (`process_message` + `resume_hitl`) in an isolated SQLite sandbox.

- **16 curated scenarios** cover greetings, ambiguity, fast inquiries, Levantine/English orders, self-correction, fulfilment flip, unsupported zones, allergen escalation, prompt injection, cancellation, owner ops, compound intents, a confirm/inscription edge case, and full Owner approve/reject HITL flows.
- **Deterministic DeepEval metrics** check routing, pre-HITL containment, item/quantity extraction, fulfilment slots, pricing and deposit arithmetic, discount/injection containment, HITL effect gating, unsafe reply claims, numeric grounding, and language/focus.
- **Gemini GEval metrics** (`Customer reply quality`, `Task fulfillment`) score customer-facing replies; the app under test stays deterministic offline unless `--mode live` is used.

```bash
python evals/run_deepeval.py                 # deterministic plane + Gemini judge
python evals/run_deepeval.py --no-judge      # deterministic plane only
python evals/run_deepeval.py --mode live     # Gemini extraction for the app under test
DEEPEVAL_JUDGE=1 python -m pytest tests/evals -q
deepeval test run tests/evals
```

The runner writes `evals/deepeval_report.json` and `evals/deepeval_report.md`. These are regression gates, not production-accuracy claims, for the same synthetic-data reasons above.

## Run locally

```bash
python evals/run_eval.py
python evals/run_agent_eval.py --mode scripted
python evals/run_deepeval.py
pytest -q
```

Live-provider evaluation is optional and must only be run when credentials and an explicit cost limit are configured.
