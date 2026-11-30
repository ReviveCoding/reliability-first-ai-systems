# AI Reliability Revision v9

This package preserves v8 and adds the v9 standalone experiments for:

- A: state-evidence and conditional verification policies under partial feedback
- PHT: risk-constrained amplitude paths between constant and learned alarm shapes
- ABC: object-structured incremental-risk routing between scalar and per-edge boxes
- C: stable feature-bank selection with a reversible-preview recovery plan

## Evidence boundary

The principal v9 results are controlled synthetic or C-MAPSS simulation studies. They are not real LLM-agent, real fleet, or full real-detector/NMS results. The original MATLAB/Simulink PHT source and checkpoint were unavailable. A two-seed PyTorch paper-inspired feasibility reconstruction is included separately and is not a paper-exact replication.

## Main outputs

- `full_v9/reports/AI_Reliability_Revision_v9_Analysis_KO.md`
- `full_v9/results/AI_Reliability_Revision_v9_Summary.json`
- `full_v9/results/AI_Reliability_Revision_v9_Summary.csv`
- `full_v9/results/AI_Reliability_Revision_v9_Claim_Ledger.csv`
- `full_v9/results/verification_receipt.json`
- `full_v9/results/external_status.json`

## Reproduce

Install the pinned environment or the closest available compatible versions:

```bash
python -m pip install -r requirements.txt
```

Run the included regression and contract tests:

```bash
pytest -q
```

Quick end-to-end reproduction from an extracted copy of this package:

```bash
cp -a AI_Reliability_Revision_v9_Package /tmp/ai_reliability_v9_quick
cd /tmp/ai_reliability_v9_quick
python run_all_v9.py --root . --quick --force
```

Full reproduction:

```bash
cp -a AI_Reliability_Revision_v9_Package /tmp/ai_reliability_v9_full
cd /tmp/ai_reliability_v9_full
python run_all_v9.py --root . --force
```

`run_all_v9.py` executes each confirmation seed in a separate, single-threaded process and merges the outputs afterward. This avoids BLAS state leakage across seeds and preserves a separate log for every seed. Quick mode runs the reduced-size experimental contracts and unit tests. Full mode additionally runs the paper-inspired PHT transfer and raw-result verification.

Verify saved results:

```bash
python verify_v9.py
```

## Confirmation seeds

`1301, 1303, 1307, 1319, 1327`

Earlier seeds and v8 results were treated as development evidence.

## Promotion rule

A method is not promoted merely because a point estimate improves. It must also pass its predefined risk and completion certification and the practical improvement threshold recorded in the claim ledger.
