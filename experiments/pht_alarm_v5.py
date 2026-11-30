"""PHT v5: variance-sensitive, split-sample cost selection.

The prediction models, centered heads, exact repeated-threshold risk score, and
risk calibration are unchanged from v4.  The new experiment asks whether the
0/15 v4 deployment result was caused by an extremely conservative Hoeffding
cost gate.  An independent cost cohort is split: the first half names one
certified challenger, and the second half performs a one-sided paired-t check
against the certified constant-shift policy.  Risk certification remains exact
and separate; the cost gate is explicitly model-based, not distribution-free.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from . import pht_alarm as v1
from . import pht_alarm_v4 as v4

SEEDS = (809, 811, 821, 823, 827)
METHODS = v4.METHODS
SELECTORS = ("strict_v4", "split_paired_t")


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def public_groups(data_dir, fd, seed):
    """Keep base size unchanged while moving 5 engines from calibration to cost."""
    values = np.loadtxt(Path(data_dir) / f"train_{fd}.txt")
    ids = np.unique(values[:, 0]).astype(int)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(fd[-1]), 2027]))
    ids = rng.permutation(ids)
    sizes = dict(base=len(ids)-220, margin=30, endpoint=25, head=20,
                 cal=75, cost=30, test=40)
    if sizes["base"] < 20:
        raise ValueError("Insufficient engines")
    groups, cursor = {}, 0
    for split, n in sizes.items():
        engines = []
        for unit in ids[cursor:cursor+n]:
            rows = values[values[:, 0] == unit]
            elapsed = rows[:, 1].astype(int)
            if not np.array_equal(elapsed, np.arange(1, len(rows)+1)):
                raise ValueError("Missing cycles")
            engines.append(v1.Engine(f"{fd}:{unit}", v1.causal_features(rows[:, 2:]),
                                     (elapsed[-1]-elapsed).astype(float),
                                     int(elapsed[-1]), fd))
        groups[split] = engines; cursor += n
    if cursor != len(ids):
        raise AssertionError("Public split accounting failed")
    return groups


def paired_t_upper(x, alpha):
    x = np.asarray(x, float)
    if len(x) < 3 or not np.all(np.isfinite(x)):
        return dict(n=len(x), mean=float(np.mean(x)) if len(x) else None,
                    upper=float("inf"), sd=None, alpha=alpha)
    sd = float(x.std(ddof=1))
    radius = float(student_t.ppf(1-alpha, len(x)-1) * sd / math.sqrt(len(x)))
    return dict(n=len(x), mean=float(x.mean()), upper=float(x.mean()+radius),
                sd=sd, radius=radius, alpha=alpha,
                assumption="paired engine differences are approximately normal")


def split_t_selector(rows, detail, seed, dataset, kappa=.002):
    cost = [r for r in rows if r["split"] == "cost"]
    by_method = {m: {} for m in METHODS}
    for r in cost:
        by_method[r["method"]][r["root_id"]] = float(r["waste"])
    ids = sorted(set.intersection(*(set(x) for x in by_method.values())))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 51109, len(ids)]))
    ids = np.array(ids, dtype=object)[rng.permutation(len(ids))]
    cut = len(ids)//2
    screen, confirm = ids[:cut], ids[cut:]
    certified = {r["method"]: bool(r["calibration"]["certified"])
                 for r in detail["results"]}
    candidates = [m for m in METHODS if certified[m]]
    if "constant" not in candidates:
        return dict(selected_method=None, reason="constant_risk_certificate_failed",
                    screen_n=len(screen), confirm_n=len(confirm))
    screen_mean = {m: float(np.mean([by_method[m][i] for i in screen]))
                   for m in candidates}
    challenger = min(candidates, key=lambda m: (screen_mean[m], METHODS.index(m)))
    if challenger == "constant":
        return dict(selected_method="constant", reason="constant_best_on_screen",
                    challenger=challenger, screen_means=screen_mean,
                    screen_n=len(screen), confirm_n=len(confirm), kappa=kappa)
    diff = np.array([by_method[challenger][i]-by_method["constant"][i]
                     for i in confirm], float)
    alpha = .025 if dataset != "synthetic" else .05
    bound = paired_t_upper(diff, alpha)
    passed = bound["upper"] <= -kappa
    return dict(selected_method=challenger if passed else "constant",
                reason="paired_t_cost_pass" if passed else "paired_t_evidence_insufficient",
                challenger=challenger, screen_means=screen_mean,
                confirmation=bound, screen_n=len(screen), confirm_n=len(confirm),
                kappa=kappa, all_risk_certified=certified)


def evaluate_selected(rows, method):
    test = [r for r in rows if r["split"] == "test" and r["method"] == method]
    return dict(method=method, n=len(test), risk=float(np.mean([r["unsafe"] for r in test])),
                waste=float(np.mean([r["waste"] for r in test])),
                mean_blackout_failure=float(np.mean([r["mean_blackout_failure"] for r in test])))


def run(project_root, output, seeds=SEEDS, datasets=("synthetic", "FD002", "FD004"), quick=False):
    project_root, output = Path(project_root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty PHT v5 output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "results").mkdir()
    (output / "models").mkdir()
    protocol = dict(experiment="PHT_v5", seeds=list(seeds), datasets=list(datasets),
        methods=list(METHODS), selectors=list(SELECTORS),
        model_and_risk_calibration="unchanged PHT v4",
        public_split="base=n-220, margin30, endpoint25, head20, cal75, cost30, test40",
        cost_selector="independent half screens one certified challenger; second half one-sided paired t versus constant",
        cost_gate_kappa=.002, synthetic_alpha=.05, public_alpha=.025,
        risk_certificate_remains_exact=True,
        cost_certificate_is_distribution_free=False,
        original_pht_lstm_reproduction=False, real_llm_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        v4_source_sha256=hashlib.sha256(Path(v4.__file__).read_bytes()).hexdigest())
    save(output / "protocol.json", protocol)
    ph = hashlib.sha256((output / "protocol.json").read_bytes()).hexdigest()
    details, root_rows, deployment_rows = [], [], []
    started = time.perf_counter()
    synthetic_sizes = dict(base=150, margin=120, endpoint=70, head=75,
                           cal=400, cost=400, test=1000)
    with threadpool_limits(limits=1):
        for seed in seeds:
            for dataset in datasets:
                groups = (v1.synthetic_fleet(seed, synthetic_sizes) if dataset == "synthetic"
                          else public_groups(project_root / "baseline_v2" / "data", dataset, seed))
                detail, rows = v4.run_one(groups, seed, dataset, output, ph)
                details.append(detail); root_rows.extend(rows)
                strict_method = detail["cost_gate"]["selected_method"]
                strict_eval = evaluate_selected(rows, strict_method or "constant")
                split_sel = split_t_selector(rows, detail, seed, dataset)
                split_eval = evaluate_selected(rows, split_sel["selected_method"] or "constant")
                for selector, selection, evaluation in (
                    ("strict_v4", detail["cost_gate"], strict_eval),
                    ("split_paired_t", split_sel, split_eval)):
                    deployment_rows.append(dict(seed=seed, dataset=dataset,
                        selector=selector, selected_method=evaluation["method"],
                        risk=evaluation["risk"], waste=evaluation["waste"],
                        mean_blackout_failure=evaluation["mean_blackout_failure"],
                        selection=selection))
                save(output / "results" / f"v5_selector_{dataset}_{seed}.json",
                     dict(strict_v4=detail["cost_gate"], split_paired_t=split_sel,
                          strict_test=strict_eval, split_test=split_eval))
                print(json.dumps(dict(experiment="PHT_v5", seed=seed, dataset=dataset,
                    strict=strict_eval["method"], split=split_eval["method"],
                    split_reason=split_sel["reason"])), flush=True)
    with gzip.open(output / "roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(root_rows[0])); w.writeheader(); w.writerows(root_rows)
    flat = []
    for r in deployment_rows:
        flat.append({k:v for k,v in r.items() if k != "selection"})
    with (output / "deployment_per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    summary = []
    paired = []
    for dataset in datasets:
        for selector in SELECTORS:
            rs = [r for r in deployment_rows if r["dataset"] == dataset and r["selector"] == selector]
            summary.append(dict(dataset=dataset, selector=selector,
                selection_counts={m: sum(r["selected_method"] == m for r in rs) for m in METHODS},
                risk=float(np.mean([r["risk"] for r in rs])),
                waste=float(np.mean([r["waste"] for r in rs])),
                mean_blackout_failure=float(np.mean([r["mean_blackout_failure"] for r in rs]))))
        l = {r["seed"]: r for r in deployment_rows if r["dataset"] == dataset and r["selector"] == "split_paired_t"}
        b = {r["seed"]: r for r in deployment_rows if r["dataset"] == dataset and r["selector"] == "strict_v4"}
        for metric in ("risk", "waste", "mean_blackout_failure"):
            x = np.array([l[s][metric]-b[s][metric] for s in seeds])
            half = (float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
                    if len(x) > 1 else 0.0)
            paired.append(dict(dataset=dataset, metric=metric, mean_difference=float(x.mean()),
                               seed_t_ci95=[float(x.mean()-half), float(x.mean()+half)]))
    result = dict(experiment="PHT_v5", protocol=protocol, deployment_summary=summary,
                  paired_seed_comparisons=paired,
                  selector_passes=sum(r["selector"] == "split_paired_t" and
                                      r["selected_method"] != "constant" for r in deployment_rows),
                  selector_total=len(seeds)*len(datasets),
                  independent_or_unique_test_units={d:len({r["root_id"] for r in root_rows
                      if r["dataset"] == d and r["split"] == "test"}) for d in datasets},
                  elapsed_seconds=time.perf_counter()-started,
                  limitations=[
                    "Paired-t cost gate is model-based and not distribution-free.",
                    "Public engine cohorts are reused across seeds and are not external fleet validation.",
                    "HGBR postprediction pilot, not the original PHT LSTM.",
                    "Risk certification remains separate and exact within the stated finite/IID scope."])
    save(output / "summary.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--datasets", nargs="+", default=["synthetic", "FD002", "FD004"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    run(args.project_root, args.output, args.seeds, args.datasets, args.quick)
