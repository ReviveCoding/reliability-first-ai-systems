# Project status

Updated December 1, 2026.

## December experiments

The [experiment report and evidence](../external_validation/dec01/README.md) document both trained-detector decoders, all five box policies, the external pedestrian transfer, four engine cohorts, prospective restoration and agent results. The [current task register](TASK_REGISTER_V13.csv) records the three changed research tasks.

On 918 KITTI development images, per-edge correction recovered 58 additional matches among 4,920 annotated objects with the per-class decoder. The full allocator changed which boxes survived suppression on 630 images. On the independent Penn-Fudan masks, all five KITTI-derived policies missed all 423 pedestrians. A previously unused KITTI cohort remains necessary for confirmation.

The restoration pilot logged probabilities before source access on 203 actual file recoveries. The intended four-action incident service still needs its own logs. On C-MAPSS, FD001 met the registered alarm criteria and the other three domains retained the reference alarm. All four evaluations used retrospective complete engine trajectories.

The two-thread Qwen2.5-7B clean-task pilot recorded 0/6 successes, including two timeouts. The upstream reference passed 6/6. The live-agent utility requirement remains open.

## Documentation and evidence edition

The v0.13.3 edition publishes a 71-page comprehensive technical report and a 9-page resume brief. The brief contains 17 resume bullet options and 58 skill rows across 9 categories. Both documents are available in Markdown, PDF, and DOCX, with supporting assets and evidence under `docs/reports/v0.13.3/`.

- [Current comprehensive technical report](reports/v0.13.3/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.md)
- [Current resume brief](reports/v0.13.3/Reliability_First_AI_Systems_Resume_Brief_EN.md)
- [Edition and publication checks](releases/v0.13.3-research-preview.md)

The evidence baseline is commit `3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151`, released as `v0.13.2-research-preview`. No new experiments were run for this edition. Its publication gates cover the new document assets, preserved research and report identities, existing contract and smoke checks, archived pilot evidence, and CI for the release commit and tag. The 328-check count below describes the inherited v0.13.2 suite; the release and its tag checks record the publication's validation status.

## Historical v13 research snapshot

The v13 implementations, baseline data, frozen protocols, test suite, summaries, audits, and claim ledger are restored. The full frozen archive contains the three compressed raw-result files excluded from Git history. The [original archived English technical report](TECHNICAL_REPORT.md) retains its original text and all 30 figure and equation files, used in 33 image placements.

| Area | Completed evidence | Remaining requirement |
| --- | --- | --- |
| Tool-using AI control | Direct certification in seven seeds; lower harm and cost with higher safe completion; receipt-attack diagnostics | Separate planned redirection from emergency fallback; establish benign live-agent utility before a semantic-defense comparison |
| Object localization | Risk-matched scalar baseline and allocator evaluation completed in seven seeds; calibration and held-out risk confirmation passed | Trained detector proposals, a genuinely untouched evaluation split, and correction evaluation including NMS and missing detections |
| Shift adaptation | Observable activation verified for seven distinct target-shift draws and 14 non-target draws; results are repeated across three verifier conditions | Real recovery logs with action propensities; mixed and boundary shifts; uniform-error completion target |
| Maintenance decisions | Candidate efficiency gains and paired unsafe transitions evaluated | A policy that preserves paired safety and succeeds on an external engine cohort |
| Human-assisted recovery | Automation and human-review trade-off quantified | Effective automated recovery under a fixed human-review budget |

The three primary controlled tracks retain their recorded baseline comparisons, evaluation conditions, and acceptance criteria. The comprehensive report connects each result to its implementation and evidence, including the remaining external-validation requirements.

## External pilots and data readiness at v0.13.3

The integrated AgentDojo baseline pilots each evaluated all 13 scheduled episodes. Qwen2.5-1.5B and Qwen2.5-3B each had 0/6 benign task successes. Confirmed attack exposure was 0/6 and 2/6 respectively, with 0/2 attacker successes among the exposed 3B trials. The two models are reported separately. The conditional guarded comparison was not run because its benign-utility gate failed.

The evidence archives preserve requests, responses, mock state, original outcomes, executed source and exact model/runtime provenance. A separate derived audit corrects exposure measurement and reproduces all 26 objective outcomes from recorded state. These results are feasibility evidence and do not validate a v13 defense.

The 100,000-image BDD100K candidate pool records previous use as unknown and all confirmatory eligibility as false. No untouched cohort was created. A local detector baseline is identified, but a compatible real correction pipeline remains unverified. No authentic propensity-bearing recovery log was verified; the 24-test intake validator checks structural consistency and explicitly does not authenticate provenance or estimate policy performance.

See [pilot results and reproduction](../external_validation/README.md), [data-readiness records](../external_validation/readiness/), and [recovery-log intake](../external_validation/recovery/README.md).

## Current task register

Use [TASK_REGISTER_V13.csv](TASK_REGISTER_V13.csv) for the reconciled status. The risk-matched scalar baseline has a seven-seed verification receipt. Three December entries link the trained proposals, correction and suppression results, and real restoration pilot to their new evidence.

The original task registers under `full_v13/results/` and `release/` remain byte-identical to the frozen archive so the original integrity check remains meaningful. The current register records both the archived status and the reconciled status, with evidence paths.

## Reproduction and documentation

The full-result check covers 5,467,000 rows and 1,078 aggregate comparisons. A fresh reaggregation on November 30, 2026 matched the historical results, with largest absolute discrepancy 6.661338147750939e-16. This reran the verifier on saved raw results; it did not rerun the experiments. Contract tests and smoke checks serve a separate purpose.

- [Current comprehensive technical report](reports/v0.13.3/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.md)
- [Current resume brief](reports/v0.13.3/Reliability_First_AI_Systems_Resume_Brief_EN.md)
- [Original archived English technical report](TECHNICAL_REPORT.md)
- [Original report asset inventory](REPORT_ASSETS.json)
- [Frozen research claim ledger](../release/AI_Reliability_Revision_v13_Claim_Ledger.csv)
- [Full-result verification receipt](../release/AI_Reliability_Revision_v13_Verification_Receipt.json)
- [Archive, report, and fresh reaggregation verification](../release/DELIVERY_VERIFICATION.json)
- [External-validation requirements](../release/AI_Reliability_Revision_v13_External_Status.json)

The private `v0.13.1-research-preview` release packages the integrated source, original full research archive, external pilot evidence, individual English DOCX and PDF documents, a portable report package, and checksums. The portable package changes only validation-file paths and their checksum, as recorded in [REPORT_PUBLICATION.json](../release/REPORT_PUBLICATION.json). The original `v0.13.0-research-preview` snapshot remains available. External pilot findings are distinct from the frozen v13 confirmatory evidence.


## Portable continuation

The portability update adds standalone Git-bundle restoration, byte-verified original archive transfer, offline dependency wheelhouses, configurable model/runtime paths, and 27 setup/restoration checks. Windows and Linux core CI cover the expanded 328-check suite; one WSL-specific check is skipped on Windows. Current setup writes only new local runtime receipts, and archived evidence remains immutable. See the [handoff guide](PORTABLE_HANDOFF.md) and [portability release notes](releases/v0.13.2-research-preview.md).

The private E-drive handoff includes both recorded model files and source/runtime archives. BDD100K and KITTI images remain external and are mapped in its dataset registry. The delivery test restores at a separate path on the same host; it is not independent hardware or scientific validation.

The December transfer adds the source, labels, hashes and cached proposals needed for both KITTI decoders, the three parity images, the university's Penn-Fudan archive, the pinned 7B model, and an offline Windows CPU vision wheelhouse. The [December reproduction commands](../external_validation/dec01/README.md#reproduction) work with the new release bundle and its separate private inputs.
