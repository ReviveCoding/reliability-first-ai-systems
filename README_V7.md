# AI Reliability Revision v7

Prepared: 2026-11-27

This package contains the v7 code, fixed protocols, raw results, summaries and verification receipt for A, PHT, ABC, C and the A-C integration pilot.

## Reproduce

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_all_v7.py --output-root <EMPTY_OUTPUT_DIR>
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python verify_v7.py
```

The committed `full_v7/reports/v7` directory is the frozen reported run. `verify_v7.py` expects that path. Quick runs are engineering checks and do not reproduce reported sample sizes.

No real LLM API, external side effect, real detector/NMS pipeline or original PHT-LSTM checkpoint was evaluated.
