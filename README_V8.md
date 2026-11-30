# AI Reliability Revision v8

This package contains the v8 implementation, raw confirmation results, independent calibration records, tests, verification scripts, negative results, and reporting artifacts for four controlled research directions:

- A: partial-feedback agent verification and conditional trusted refresh
- PHT: causal branch-calibrated maintenance alarms
- ABC: object-structured incremental-risk box routing
- C: overlapping diagnostics and partial-feedback recovery model selection

## Main reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 run_all_v8.py --output-root <EMPTY_DIRECTORY>
```

The command refuses a non-empty output directory. A quick contract smoke test can use:

```bash
python3 run_all_v8.py --output-root <EMPTY_DIRECTORY> --quick --seeds 1201
```

Quick mode does not reproduce the reported sample sizes or performance.

## Verification

```bash
python3 -m unittest discover -s tests -v
python3 verify_v8.py --package-root . --run-root full_v8
```

## Scope

All principal A, ABC and C experiments are controlled synthetic studies. PHT is an HGBR postprediction pilot using simulated C-MAPSS data. No real LLM API, original three-stage PHT-LSTM checkpoint, or full real-detector/NMS v8 experiment was available in the runtime. See the detailed Korean report and `full_v8/results/external_status.json`.
