from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing
import tempfile
import time
import uuid

from analysis.v8_metrics import write_json
from experiments import agent_control_v13, box_correction_v13, cause_mix_v13
from v13_runs import active_root, run_store
from verify_v13 import run as verify

TRACKS = ("a", "abc", "c_mix")


def run(root=".", quick=False, force=False, tracks=TRACKS, *, output_root=None):
    root = Path(root).resolve()
    store = run_store(root, output_root)
    if store.is_relative_to(root / "full_v13"):
        raise ValueError("The run store must be outside full_v13")
    selected = tuple(dict.fromkeys(tracks))
    if not selected or set(selected) - set(TRACKS):
        raise ValueError(f"Expected one or more tracks from {TRACKS}")
    store.mkdir(parents=True, exist_ok=True)
    source = active_root(root, output_root)
    previous = source / "full_v13" / "results"
    if not force:
        for track in selected:
            destination = previous / track
            if destination.is_dir() and any(destination.iterdir()):
                raise FileExistsError(destination)

    results = {}
    started = time.perf_counter()
    generation = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=store, prefix="working-") as temporary:
        stage = Path(temporary) / "generation"
        base = stage / "full_v13" / "results"
        if previous.is_dir():
            def ignored(directory, entries):
                if Path(directory) == previous:
                    return set(entries).intersection((*selected, "verification_receipt.json"))
                return set()
            shutil.copytree(previous, base, ignore=ignored)
        else:
            base.mkdir(parents=True)

        for name, label, module in (
            ("a", "A", agent_control_v13), ("abc", "ABC", box_correction_v13),
            ("c_mix", "C_Mix", cause_mix_v13),
        ):
            if name not in selected:
                continue
            seeds = module.SEEDS[:1] if quick else module.SEEDS
            if name == "c_mix":
                results[label] = module.run(base / name, seeds, quick)
            else:
                results[label] = module.run(root, seeds, quick, base / name)
        summary_path = base / "run_all_summary.json"
        prior_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        modes = dict(prior_summary.get("track_modes", {}))
        for name in prior_summary.get("tracks", ()):
            if name not in modes and isinstance(prior_summary.get("quick"), bool):
                modes[name] = "quick" if prior_summary["quick"] else "full"
        modes.update({name: "quick" if quick else "full" for name in selected})
        write_json(summary_path, {
            "experiment": "AI_Reliability_v13_BottleneckFix", "quick": quick,
            "tracks": list(selected), "track_modes": modes,
            "elapsed_seconds": time.perf_counter() - started,
            "statuses": {key: value.get("promotion", {}).get("status") for key, value in results.items()},
        })
        if all((base / name / file).is_file() for name in TRACKS
               for file in ("test_roots.csv.gz", "per_seed.csv")):
            receipt = verify(stage)
            if receipt["status"] != "PASS":
                raise ValueError("v13 verification failed")

        # The SQLite writer reservation is released by the OS even after interruption.
        with closing(sqlite3.connect(store / "publish.sqlite")) as mutex:
            mutex.execute("BEGIN IMMEDIATE")
            if active_root(root, output_root) != source:
                raise RuntimeError("Another run published results; retry against its generation")
            pointer = Path(temporary) / "current.json"
            write_json(pointer, {"generation": generation})
            stage.rename(store / generation)
            os.replace(pointer, store / "current.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-root")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--tracks", nargs="+", choices=TRACKS, default=list(TRACKS))
    options = parser.parse_args()
    run(options.root, options.quick, options.force, options.tracks, output_root=options.output_root)
