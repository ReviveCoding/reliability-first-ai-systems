# Reliability-First AI Systems

When does intervening in a model's prediction prevent an error, and when does it create one? These studies test that decision in agent verification, prognostics, object localization and recovery.

On KITTI, correcting each box edge separately increased same-class, one-to-one matches at an IoU threshold of 0.5 from 1,796 to 1,854 among 4,920 evaluation targets. The [detector comparison](external_validation/dec01/README.md) reports average precision separately.

## December 2026 external validation

The [December 1 experiment report](external_validation/dec01/README.md) covers trained-detector results on KITTI, transfer to Penn-Fudan, four C-MAPSS alarm evaluations, a prospective file-restoration pilot, and two agent evaluations. The [machine-readable results](external_validation/dec01/results/) include unsuccessful comparisons and their denominators. The [project status](docs/PROJECT_STATUS.md) identifies the remaining data requirements.

## Current reports

The December 1 report edition integrates the v0.14.0 experiments at `40838af` with the earlier studies. Both reports link measurements to the evaluation cohort, comparator and original evidence.

| Document | Scope | Formats |
| --- | --- | --- |
| Comprehensive technical report | 73 pages covering the research framework, methods, evidence, limitations, reproduction, and continuation | [Markdown](docs/reports/v0.14.1/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.md), [PDF](docs/reports/v0.14.1/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.pdf), [DOCX](docs/reports/v0.14.1/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.docx) |
| Resume brief | 11 pages with 22 resume bullet options and 63 skill rows across 9 categories | [Markdown](docs/reports/v0.14.1/Reliability_First_AI_Systems_Resume_Brief_EN.md), [PDF](docs/reports/v0.14.1/Reliability_First_AI_Systems_Resume_Brief_EN.pdf), [DOCX](docs/reports/v0.14.1/Reliability_First_AI_Systems_Resume_Brief_EN.docx) |

The [original archived report](docs/TECHNICAL_REPORT.md) remains available with its original figures and equations. See the [current publication manifest](docs/reports/v0.14.1/REPORT_MANIFEST.json) for file identities and the [previous report edition](docs/reports/v0.13.3/) for the November documents.

## Current research tracks

| Track | Implemented method | Evidence and remaining limit |
| --- | --- | --- |
| Agent verification | Calibrated action-path qualification and compilation | Seven of seven seeds passed direct certification in the controlled simulator. Mean and worst-seed fallback limits were not met. |
| Object localization | Risk-matched scalar and per-edge allocation | Synthetic image risk fell by 0.709 percentage points, F1 improved by 1.74% relative, and excess area fell by 6.57%. Practical improvement thresholds were not met. |
| Recovery adaptation | Observable-shift gating with expert adaptation | Mixture-shift utility and completion improved. The uniform-error completion gain was 2.790 percentage points, below the 3-point target. |
| Prognostics | Alarm calibration and optional LSTM studies | Earlier implementations and baseline data remain available. v13 does not claim a new prognostics improvement. |

These are the frozen v13 results. The December study adds trained-detector AP on local KITTI development drives, an independent pedestrian benchmark, and target-specific maintenance results.

## External evaluation and data readiness

Two pinned AgentDojo baseline pilots each completed 13 episodes. Both local models had 0/6 benign task successes. Confirmed attack exposure was 0/6 for Qwen2.5-1.5B and 2/6 for Qwen2.5-3B; the 3B run had 0/2 attacker successes among exposed episodes. These feasibility results do not establish useful attack resistance. The guarded comparison was not run because its benign-utility gate failed.

The [archived external pilots](external_validation/README.md) include recorded outcomes, model and source identities, a 100,000-image BDD100K candidate pool, and the recovery-log validator. The December study records action-time probabilities for two real file-restoration actions. A previously unused KITTI confirmation cohort and logs covering the intended service's four recovery actions remain outstanding.

## Install and test

The research implementation combines the frozen v13 research snapshot with external evaluation pilots and data-readiness tools. Its v0.13.2 baseline includes 328 checks: 277 from the research snapshot, 24 for recovery-log intake, and 27 for portable setup and restoration. Frozen protocols, baseline data, result summaries, and claim ledgers preserve positive, negative, and inconclusive findings.

Python 3.12 is the verified environment.

```bash
python -m venv .venv
# Linux or macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements-v4-lock.txt
python -m pytest -q
python smoke_v13.py --output smoke_receipt.json
python tools/verify_source_snapshot.py
python tools/verify_report_assets.py
python tools/verify_publication.py
python external_validation/check_evidence.py
```

The historical LSTM programs additionally require PyTorch. It is not required for the current contract tests or v13 smoke checks.

## Continue on another computer

The [portable handoff guide](docs/PORTABLE_HANDOFF.md) covers verified archive transfer, standalone Git restoration, offline Windows/Linux core environments, and Linux/WSL pilot setup. The full private handoff on E includes the original packages, models, runtime inputs, and dependency wheels. GitHub source downloads do not include model weights or full external image datasets.

The [v0.13.2 portability release notes](docs/releases/v0.13.2-research-preview.md) describe the new setup and restoration checks. Historical research results, report documents, and pilot evidence archives retain their original bytes.

For the December experiments, the private transfer folder also includes the frozen KITTI inputs, Penn-Fudan archive, matching 7B model shards and Windows CPU vision wheels. The [December reproduction instructions](external_validation/dec01/README.md#reproduction) use relocatable input paths.

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/` | Versioned implementations, including all v13 methods |
| `analysis/` | Aggregation, reporting, and comparison code |
| `tests/` | Contract and regression tests |
| `baseline_v2/data/` | Frozen baseline data used by the tests and prognostics studies |
| `protocol_v13.json` | Frozen v13 evaluation contract |
| `full_v13/results/` | Per-seed summaries, audits, and protocols |
| `release/` | Original v13 records, publication verification, and claim ledger |
| `external_validation/` | Audited live-model pilots, immutable evidence archives, data readiness, and recovery-log intake |
| `docs/reports/v0.14.1/` | Current comprehensive report and resume brief, including the v0.14.0 experiments |
| `docs/reports/v0.13.3/` | November reports, historical summaries and original manuscript |
| `docs/TECHNICAL_REPORT.md` | Original archived English technical report, preserved byte for byte |
| `docs/assets/` | Original English report figures and equations |
| `docs/PROJECT_STATUS.md` | Reconciled research and delivery status |
| `docs/TASK_REGISTER_V13.csv` | Current task status with archived-status provenance |
| `docs/ARCHIVE_V10_README.md` | Previous documentation-only archive description |

The versioned source and historical reports are preserved as research records. Instructions in older README files refer to their corresponding historical packages.

## Full result reproduction

The original v13 package contains 5,467,000 confirmatory rows and a recorded independent aggregation check with 1,078 comparisons. Its SHA-256 is:

```text
734350d1f275ff2ebf5b1d42d0638af4d034447215e9c7009790771492a5ad1e
```

Download the complete archive from the private [v0.13.1 research release](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.1-research-preview). Three compressed raw-result files are kept in that frozen package rather than Git history. Source, required baseline data, tests, protocols, and result summaries are tracked here. The exact omitted paths and hashes are recorded in `release/SOURCE_RECOVERY.json`.

After extracting the full package, run:

```bash
python verify_v13.py --root /path/to/AI_Reliability_Revision_v13
```

Do not interpret the source-integrity check or unit tests as a rerun of the full confirmatory experiments.

## Claims and release history

Read `release/AI_Reliability_Revision_v13_Claim_Ledger.csv` and the [current comprehensive report](docs/reports/v0.14.1/Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.md) before citing a result. Security attack names and statements about untested live systems are part of the research evidence.

The [December report edition](docs/reports/v0.14.1/) incorporates the v0.14.0 results. The `v0.14.0-research-preview` edition adds the [December external experiments](external_validation/dec01/README.md). The `v0.13.3-research-preview` edition publishes the preceding comprehensive report and resume brief with their supporting assets and evidence.

The `v0.13.1-research-preview` release includes the complete original research archive, integrated source, external pilot evidence, and English report documents. Its portable report package changes only three validation-file paths and the associated checksum; document text, DOCX, PDF, Markdown, figures, and equations retain their original bytes. [REPORT_PUBLICATION.json](release/REPORT_PUBLICATION.json) records both package identities.

The report's 30 original image files are available under `docs/assets/`, and CI verifies all 33 image references and their hashes. See [current project status](docs/PROJECT_STATUS.md), the [December experiment report](external_validation/dec01/README.md), the [v0.13.3 report edition](docs/releases/v0.13.3-research-preview.md), the [v0.13.2 portability notes](docs/releases/v0.13.2-research-preview.md), the [v0.13.1 publication notes](docs/releases/v0.13.1-research-preview.md), and the [v0.13.0 snapshot notes](docs/releases/v0.13.0-research-preview.md).

The existing `v0.10.0-research-preview` tag and draft release preserve the earlier documentation snapshot. Archived research records remain unchanged; the current task register explicitly reconciles the completed risk-matched baseline experiment.

## Access and redistribution

Private internal research material. Redistribution is not authorized. Third-party data and software retain their original licenses and terms.

## Validating new recovery logs

Run `python tools/validate_recovery_logs.py INPUT.jsonl` for new observations. The validator compares timezone-aware timestamps with all fractional digits intact, including events closer than one microsecond. Use `--output RECEIPT.json` to write a separate structural receipt. A passing receipt establishes format and ordering only.

The archived validator under `external_validation/recovery/` is part of the original evidence bundle. Use it only to replay the historical checks.
