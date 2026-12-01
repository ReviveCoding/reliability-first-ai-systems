"""Run the frozen alarm method with independent target engine roles and feasible calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import pht_alarm as original
from experiments import pht_alarm_v11 as alarms

PROTOCOL = Path(__file__).with_name("controlled_protocol.json")


def engine_rows(path, name, seed):
    array = np.loadtxt(path)
    ids = np.unique(array[:, 0]).astype(int)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(name[-1]), 81249]))
    for unit in rng.permutation(ids):
        rows = array[array[:, 0] == unit]
        cycles = rows[:, 1].astype(int)
        yield original.Engine(f"{name}:{unit}", original.causal_features(rows[:, 2:]),
                              (cycles[-1] - cycles).astype(float), int(cycles[-1]), name)


def split(donor, target, n_cal, n_test):
    groups = {}
    chunk = len(donor) // 10
    base = len(donor) - 6 * chunk
    groups["base"] = donor[:base]
    for idx, role in enumerate(("margin", "endpoint", "head", "development", "selection_shift", "selection_eval")):
        start = base + idx * chunk
        groups[role] = donor[start:start + chunk]
    groups.update(cal=target[:n_cal], test=target[n_cal:n_cal + n_test], utility=target[n_cal + n_test:])
    ids = [e.root for rows in groups.values() for e in rows]
    if len(ids) != len(set(ids)) or len(ids) != len(donor) + len(target) or not all(groups.values()):
        raise ValueError("Missing or overlapping engines")
    return groups


def run(data_path, output):
    proto = json.loads(PROTOCOL.read_text())["maintenance"]
    n, m = proto["target_roles"]["cal"], proto["target_roles"]["test"]
    failures = math.floor(0.1 * m)
    tail = math.comb(m, failures + 1) / math.comb(m + n, failures + 1)
    if tail > .01:
        raise ValueError("Predeclared sizes cannot support the two-policy check")
    (output / "results").mkdir(parents=True, exist_ok=False)
    reports = {}
    cohorts = {}
    datasets = {}
    for name in sorted(proto["target_donors"]):
        path = data_path / f"train_{name}.txt"
        datasets[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with threadpool_limits(limits=1):
        for target, donor in proto["target_donors"].items():
            get = lambda f: list(engine_rows(data_path / f"train_{f}.txt", f, proto["seed"]))
            groups = split(get(donor), get(target), n, m)
            cohorts[target] = {k:[e.root for e in v] for k,v in groups.items()}
            result, raw = alarms.run_one(groups, proto["seed"], target, output)
            with (output / (target + "_engine_outcomes.json")).open("w", encoding="utf-8") as stream:
                json.dump(raw, stream, indent=2)
            reports[target] = {"donor": donor, "role_counts": {k:len(v) for k,v in groups.items()},
                               **{k:result[k] for k in ("chosen", "deployed", "certifications", "status",
                                                        "results", "new_unsafe_fraction", "relative_waste_gain")}}
    (output / "cohorts.json").write_text(json.dumps(cohorts, indent=2) + "\n", encoding="utf-8")
    summary = {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
               "original_file_hashes": datasets, "minimum_calibration_tail": tail, "targets": reports}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k:(v["chosen"], v["deployed"], v["status"]) for k,v in reports.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
