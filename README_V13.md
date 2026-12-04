# AI Reliability Revision v13

This frozen research package contains three controlled tracks:

1. Receipt-stratified branch compilation for synthetic agent control.
2. Risk-matched scalar/per-edge allocation for synthetic object geometry.
3. Label-free shift-gated expert adaptation for synthetic recovery.

The package includes positive, modest, and negative results. It does not establish production safety. The KITTI result is a proposal-headroom diagnostic using COCO-pretrained YOLOv8n, not official detector performance or an external validation of the v13 allocator.

Run the contract tests:

```bash
python -m pytest -q
```

Run the compact smoke checks:

```bash
PYTHONPATH=. python smoke_v13.py
```

The confirmatory raw results are in `full_v13/results/`. See `release/AI_Reliability_Revision_v13_Analysis_KO.md` and the claim ledger before citing any result.


To recompute a track, choose a run store and pass it to the verifier and report builder:

```bash
python run_all_v13.py --root . --output-root ./v13-runs --tracks a --force
python verify_v13.py --root . --output-root ./v13-runs
python build_v13_artifacts.py --root . --output-root ./v13-runs --out ./v13-report
```

The default store is `.v13-runs/`. Its `current.json` selects the last successful generation. The report builder requires full results and a fresh verification receipt covering all three tracks. If the preserved tracks lack raw files, recompute those tracks before verification or reporting.
