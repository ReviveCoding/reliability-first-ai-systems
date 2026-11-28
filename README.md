# Reliability-First AI Systems

Private research repository for risk-calibrated decision policies across agent verification, prognostics, object localization, and recovery.

This repository freezes the v10 research system. It preserves positive, negative, and inconclusive findings under controlled synthetic and simulation-based conditions. It is not a production safety system.

## Repository status

| Track | Status | Supported v10 finding |
|---|---|---|
| Agent verification | `UNCERTIFIED` | Conditional routing increased safe completion and reduced stops, but increased harm and failed direct certification in all five seeds. |
| Prognostics | `CERTIFIED_NO_GAIN` | A development-selected amplitude path reduced synthetic maintenance waste by 4.17%, but the final joint risk-and-utility gate retained the constant policy. |
| Box correction | `CERTIFIED_NO_GAIN` | A risk-controlled object-structured router reduced image risk by 0.95 percentage point, excess area by 5.76%, and improved F1 by 1.496% relative, but missed preregistered practical thresholds. |
| Recovery adaptation | `CERTIFIED_NO_GAIN` | Cross-fitted family selection improved mixture-shift utility by about 0.019 to 0.023, but gains were not consistent across response shift and low-recoverability conditions. |
| Integrated A-C | `SKIPPED_PREREQUISITE` | The factorial integration was not run because the standalone promotion conditions were not met. |

## Evidence boundaries

The current evidence does not establish production safety, live LLM-agent performance, exact reproduction of the original MATLAB PHT implementation, or performance on a pretrained real detector with NMS. The main agent and recovery experiments are controlled synthetic studies. The main prognostics study uses simulated C-MAPSS-style engine data. The main box study uses synthetic fixed-correspondence geometry.

See:

- `docs/RESULTS_V10.md`
- `docs/RESULTS_V10_KO.md`
- `docs/LIMITATIONS.md`
- `docs/results/AI_Reliability_Revision_v10_Claim_Ledger.csv`

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pytest -q tests/test_v10.py
python run_all_v10.py --root . --quick --force
```

PowerShell activation:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pytest -q tests/test_v10.py
python run_all_v10.py --root . --quick --force
```

The quick run is a reduced smoke reproduction. It is not a reproduction of all reported v10 numerical claims.

## Full reproduction

Full reproduction requires the NASA C-MAPSS training files at `baseline_v2/data/` and substantially more compute.

```bash
python scripts/fetch_cmapss.py
python run_all_v10.py --root . --force
python verify_v10.py
```

The paper-inspired LSTM track additionally requires PyTorch:

```bash
python -m pip install -r requirements-lstm.txt
```

See `docs/DATA_SETUP.md` and `docs/REPRODUCIBILITY.md` before running the full protocol.

## Private release

The Git repository is source-only. Large raw results, external-data snapshots, and the complete frozen reproducibility bundle are kept as assets on the private GitHub release rather than in Git history.

The prepared release tag is:

```text
v0.10.0-research-preview
```

## Access and redistribution

This is a private internal research repository. Redistribution is not authorized. Third-party data and software remain governed by their original licenses and terms.
