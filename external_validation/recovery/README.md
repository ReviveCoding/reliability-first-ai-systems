# Recovery log intake

The validator checks existing JSONL observations against the adjacent readiness schema and its cross-field requirements. It generates no observations and does not run the simulator or estimate a recovery policy's value.

From the repository root:

```bash
python external_validation/recovery/validate_recovery_logs.py /path/to/actual-observations.jsonl --output /path/to/intake-receipt.json
python -m pytest -q tests/test_recovery_log_contract.py
```

Exit code zero means `STRUCTURAL_PASS`. It does not authenticate the source system, prove that probabilities were recorded when actions were selected, establish support for a proposed policy, or certify independent evaluation cohorts. The receipt states these limits explicitly. Immutable source-log hashes and logging-policy provenance must be checked separately.

The receipt hashes the exact raw bytes consumed while validating, including original encoding markers and line endings. A change in input-file identity, size, or modification timestamp during the read fails the check. Export an immutable log snapshot before intake.

Each row represents one observed decision. Its actual action-time probability vector must have exactly the available action names and sum to one within absolute tolerance `1e-6`. The chosen propensity must be positive and match that vector with relative tolerance `1e-9` and no absolute tolerance. The tighter relative comparison prevents tiny propensities with materially different importance weights from being accepted as equivalent.

The decision, action start, and observed outcome timestamps must contain an explicit UTC offset and occur in that order. A completed safe outcome cannot also be marked harmful. Pending or censored rows retain their status with null outcome timestamp, completion, harm, and cost. They remain in the intake counts; the validator neither fills their outcomes nor silently removes them.

Duplicate source events, duplicate episode/decision keys, duplicate JSON keys, NaN, Infinity, overflowed JSON numbers, undeclared fields, and invalid probabilities are rejected. Deterministic behavior probabilities of one are accepted when consistent, but the receipt reports action availability and positive-probability support separately. This does not create overlap for actions the behavior policy never selected.

Before analysis, independently verify that context was available before the decision, outcome and cost definitions are comparable, the target policy has sufficient support, and training, selection, calibration, and final cohorts were frozen by episode, time, and relevant groups. Sequential policies require the actual conditional action probability at every step. The current synthetic v13 feature and outcome generators are not adapters for real logs.

The test fixtures are deliberately artificial and labeled `TEST_ONLY`. They are contract tests, never research observations or evidence that real logs exist. No authentic recovery log was available in the scoped readiness audit.
