# Reliability-First AI Systems

Research code for risk-calibrated decisions in agent verification, prognostics, object localization, and recovery.

The current source snapshot is v13. It includes the earlier implementations, 277 contract tests, frozen protocols, baseline data, result summaries, and claim ledgers. The experiments preserve positive, negative, and inconclusive findings.

## Current research tracks

| Track | Implemented method | Evidence and remaining limit |
| --- | --- | --- |
| Agent verification | Receipt-stratified branch compilation | Seven of seven seeds passed direct certification in the controlled simulator. Mean and worst-seed fallback limits were not met. |
| Object localization | Risk-matched scalar and per-edge allocation | Synthetic image risk fell by 0.709 percentage points, F1 improved by 1.74% relative, and excess area fell by 6.57%. Practical improvement thresholds were not met. |
| Recovery adaptation | Observable-shift gating with expert adaptation | Mixture-shift utility and completion improved. The uniform-error completion gain was 2.790 percentage points, below the 3-point target. |
| Prognostics | Alarm calibration and optional LSTM studies | Earlier implementations and baseline data remain available. v13 does not claim a new prognostics improvement. |

These results come primarily from controlled synthetic and simulation studies. The KITTI proposal audit is diagnostic: it does not establish performance of a trained correction pipeline or official detection AP. The repository does not establish production safety or performance of a live language-model agent.

## Install and test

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
```

The historical LSTM programs additionally require PyTorch. It is not required for the current contract tests or v13 smoke checks.

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/` | Versioned implementations, including all v13 methods |
| `analysis/` | Aggregation, reporting, and comparison code |
| `tests/` | Contract and regression tests |
| `baseline_v2/data/` | Frozen baseline data used by the tests and prognostics studies |
| `protocol_v13.json` | Frozen v13 evaluation contract |
| `full_v13/results/` | Per-seed summaries, audits, and protocols |
| `release/` | Original v13 reports, verification receipts, and claim ledger |
| `docs/TECHNICAL_REPORT.md` | Comprehensive technical report in English |
| `docs/ARCHIVE_V10_README.md` | Previous documentation-only archive description |

The versioned source and historical reports are preserved as research records. Instructions in older README files refer to their corresponding historical packages.

## Full result reproduction

The original v13 package contains 5,467,000 confirmatory rows and a recorded independent aggregation check with 1,078 comparisons. Its SHA-256 is:

```text
734350d1f275ff2ebf5b1d42d0638af4d034447215e9c7009790771492a5ad1e
```

Three compressed raw-result files are kept in that frozen package rather than Git history. Source, required baseline data, tests, protocols, and result summaries are tracked here. The exact omitted paths and hashes are recorded in `release/SOURCE_RECOVERY.json`.

After extracting the full package, run:

```bash
python verify_v13.py --root /path/to/AI_Reliability_Revision_v13
```

Do not interpret the source-integrity check or unit tests as a rerun of the full confirmatory experiments.

## Claims and release history

Read `release/AI_Reliability_Revision_v13_Claim_Ledger.csv` and `docs/TECHNICAL_REPORT.md` before citing a result. Security attack names and statements about untested live systems are part of the research evidence.

The existing `v0.10.0-research-preview` tag and draft release preserve the earlier documentation snapshot. The v13 source restoration is recorded in later commits and does not retag that historical release.

## Access and redistribution

Private internal research material. Redistribution is not authorized. Third-party data and software retain their original licenses and terms.
