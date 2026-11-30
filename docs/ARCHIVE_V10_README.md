# Reliability-First AI Systems

Private research archive for risk-calibrated decision policies across agent verification, prognostics, object localization, and recovery.

This repository records the frozen v10 findings, protocol, claim boundaries, and release metadata. It preserves positive, negative, and inconclusive results from controlled synthetic and simulation-based experiments. It is not a production safety system.

## v10 status

| Track | Status | Supported finding |
|---|---|---|
| Agent verification | `UNCERTIFIED` | Conditional routing increased completion but raised harm and failed direct certification in all five seeds. |
| Prognostics | `CERTIFIED_NO_GAIN` | A weak amplitude path reduced synthetic maintenance waste by 4.17%, below the preregistered 7% practical threshold. |
| Box correction | `CERTIFIED_NO_GAIN` | An object-structured router reduced image risk by 0.95 percentage point, excess area by 5.76%, and improved F1 by 1.496% relative, but narrowly missed preregistered practical thresholds. |
| Recovery adaptation | `CERTIFIED_NO_GAIN` | Cross-fitted family selection improved mixture-shift utility by about 0.019 to 0.023, without consistent gains across all regimes. |
| Integrated A-C | `SKIPPED_PREREQUISITE` | The factorial integration was not run because the standalone promotion conditions were not met. |

## Evidence boundaries

The current evidence does not establish production safety, live LLM-agent performance, exact reproduction of the original MATLAB PHT implementation, or performance on a pretrained real detector with NMS. Agent and recovery experiments are controlled synthetic studies. The prognostics study uses simulated C-MAPSS-style engine data. The main box study uses synthetic fixed-correspondence geometry.

## Repository contents

- `docs/RESULTS_V10.md`: supported quantitative findings
- `docs/RESULTS_V10_KO.md`: Korean technical summary
- `docs/LIMITATIONS.md`: threats to validity and non-claims
- `docs/CLAIMS_LEDGER.csv`: approved and restricted claims
- `protocol_v10.json`: frozen experimental contract
- `RELEASE_NOTES.md`: v0.10.0 research-preview notes

The complete frozen source-and-results bundle is maintained separately from Git history because it contains large raw artifacts. The private release created from this repository is an archival research-preview snapshot, not the full multi-million-row reproducibility bundle.

## Release

Prepared tag:

```text
v0.10.0-research-preview
```

The release is kept private and as a draft prerelease until the large frozen bundle is attached and independently rechecked.

## Access and redistribution

Private internal research material. Redistribution is not authorized. Third-party data and software remain governed by their original licenses and terms.
