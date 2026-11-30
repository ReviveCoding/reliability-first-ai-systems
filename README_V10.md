# AI Reliability Revision v10

This package contains the frozen v9 baseline, v10 implementations, confirmation-seed raw results, calibration records, analysis, verification scripts, and quick-reproduction receipt.

## Main commands

```bash
python run_all_v10.py --root . --quick --force
python verify_v10.py
```

A full reproduction is available through `run_all_v10.py` but is substantially more expensive than the quick smoke protocol.

## Result status

- A: UNCERTIFIED
- PHT: CERTIFIED_NO_GAIN
- ABC: CERTIFIED_NO_GAIN
- C: CERTIFIED_NO_GAIN
- A-C integration: SKIPPED_PREREQUISITE

External LLM/AgentDojo, original MATLAB PHT checkpoint, and real pretrained detector/NMS experiments are marked `BLOCKED_ASSET_MISSING`; they were not replaced with synthetic claims.
