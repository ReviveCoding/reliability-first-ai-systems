# Project status

Updated November 30, 2026. This page describes the completed v13 research snapshot and its remaining external-validation work.

## Research snapshot

The v13 implementations, baseline data, frozen protocols, test suite, summaries, audits, and claim ledger are restored. The full frozen archive contains the three compressed raw-result files excluded from Git history. The English technical report retains its original text and all 30 figure and equation files, used in 33 image placements.

| Area | Completed evidence | Remaining requirement |
| --- | --- | --- |
| Tool-using AI control | Direct certification in seven seeds; lower harm and cost with higher safe completion; receipt-attack diagnostics | Separate planned redirection from emergency fallback; evaluate semantic verification and a live tool-agent benchmark |
| Object localization | Risk-matched scalar baseline and allocator evaluation completed in seven seeds; calibration and held-out risk confirmation passed | Trained detector proposals, a genuinely untouched evaluation split, and correction evaluation including NMS and missing detections |
| Shift adaptation | Ground-truth shift labels removed; 21 target cells activated and 42 non-target cells left unchanged | Real recovery logs with action propensities; mixed and boundary shifts; uniform-error completion target |
| Maintenance decisions | Candidate efficiency gains and paired unsafe transitions evaluated | A policy that preserves paired safety and succeeds on an external engine cohort |
| Human-assisted recovery | Automation and human-review trade-off quantified | Effective automated recovery under a fixed human-review budget |

The three primary controlled tracks retain their original modest-gain assessment. This release does not upgrade their scientific claims or satisfy the external-validation requirements.

## Current task register

Use [TASK_REGISTER_V13.csv](TASK_REGISTER_V13.csv) for the reconciled status. It corrects one stale entry: the risk-matched scalar baseline experiment is complete, supported by its seven-seed results and verification receipt. Its archived entry said `IN_PROGRESS`.

The original task registers under `full_v13/results/` and `release/` remain byte-identical to the frozen archive so the original integrity check remains meaningful. The current register records both the archived status and the reconciled status, with evidence paths.

## Reproduction and documentation

The full-result check covers 5,467,000 rows and 1,078 aggregate comparisons. A fresh reaggregation on November 30, 2026 matched the historical results, with largest absolute discrepancy 6.661338147750939e-16. This reran the verifier on saved raw results; it did not rerun the experiments. Contract tests and smoke checks serve a separate purpose.

- [English technical report](TECHNICAL_REPORT.md)
- [Original report asset inventory](REPORT_ASSETS.json)
- [Frozen research claim ledger](../release/AI_Reliability_Revision_v13_Claim_Ledger.csv)
- [Full-result verification receipt](../release/AI_Reliability_Revision_v13_Verification_Receipt.json)
- [Archive, report, and fresh reaggregation verification](../release/DELIVERY_VERIFICATION.json)
- [External-validation requirements](../release/AI_Reliability_Revision_v13_External_Status.json)

The private `v0.13.0-research-preview` release packages the source revision, original full research archive, original English report package, individual DOCX and PDF documents, and checksums. Follow-up external validation is developed on a separate research branch and is not counted as v13 evidence.
