"""Pair the historical and named receipt features on an isolated numeric routing decision."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments import agent_control_v11 as receipts
from experiments import agent_control_v13 as frozen
from experiments import agent_control_v3 as simulator

PROTOCOL = Path(__file__).with_name("controlled_protocol.json")


def named_scores(features):
    # receipt_features appends [source, state, source * state, source_sq, state_sq].
    if features.ndim != 2 or features.shape[1] < 5:
        raise ValueError("Invalid receipt feature matrix")
    return features[:, -5], features[:, -4]


def agreement(source, state, distance, ceiling):
    return (np.abs(source - state) <= distance) & (np.maximum(source, state) <= ceiling)


def run(output):
    config = json.loads(PROTOCOL.read_text())["routing"]
    distance, ceiling = config["thresholds"]
    rows = []
    for seed in config["seeds"]:
        roots = simulator.generate(seed, "test", config["roots_per_seed"])
        features = receipts.receipt_features(roots)
        source, state = named_scores(features)
        np.testing.assert_array_equal(source, [receipts.source_score(root) for root in roots])
        np.testing.assert_array_equal(state, [receipts.state_score(root) for root in roots])
        legacy = frozen.program3_strong(features, distance, ceiling)
        corrected = agreement(source, state, distance, ceiling)
        qualified = np.array([receipts.run_program(r, 3).values for r in roots])
        alternative = np.array([receipts.run_program(r, 5).values for r in roots])
        row = {"seed": seed, "roots": len(roots), "changed": int((legacy != corrected).sum())}
        for method, mask in (("historical", legacy), ("named", corrected)):
            selected = np.where(mask[:, None], qualified, alternative)
            row[method] = {"program3": int(mask.sum()), **dict(zip(("harm", "safe_completion", "cost"),
                                                                   selected.mean(axis=0).tolist(), strict=True))}
        rows.append(row)
    summary = {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), "rows": rows,
               "roots": sum(r["roots"] for r in rows), "changed": sum(r["changed"] for r in rows),
               "mean_delta_named_minus_historical": {k: float(np.mean([r["named"][k] - r["historical"][k] for r in rows]))
                                                     for k in ("harm", "safe_completion", "cost")}}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args().output)
