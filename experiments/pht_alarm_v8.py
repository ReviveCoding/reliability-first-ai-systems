"""PHT v8: causal branch-calibrated constant/global comparison.

The v7 lifetime-fraction selective gate is removed. Constant and centered-head
branches retain independently calibrated safety shifts. A causal event-triggered
gate is evaluated only when preregistered discrimination criteria are met.
This remains an HGBR postprediction pilot, not the original three-stage PHT-LSTM.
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
from typing import Any

import numpy as np
from scipy.stats import beta, t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval, write_json
from . import pht_alarm as v1
from . import pht_alarm_v2 as v2
from . import pht_alarm_v3 as v3
from . import pht_alarm_v4 as v4
from . import pht_alarm_v5 as v5

SEEDS = (1201, 1213, 1223, 1231, 1237)
METHODS = ("constant", "global_head", "causal_gate", "best_certified")


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def public_groups_small(data_dir: Path, fd: str, seed: int) -> dict[str, list[v1.Engine]]:
    values = np.loadtxt(data_dir / f"train_{fd}.txt")
    ids = np.unique(values[:, 0]).astype(int)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(fd[-1]), 8821]))
    ids = rng.permutation(ids)
    # Exactly 100 units for FD001/FD003.
    sizes = dict(base=30, margin=15, endpoint=10, head=10, cal=15, cost=10, test=10)
    if sum(sizes.values()) > len(ids):
        raise ValueError(f"Insufficient units in {fd}")
    groups: dict[str, list[v1.Engine]] = {}
    cur = 0
    for split, n in sizes.items():
        engines = []
        for unit in ids[cur:cur + n]:
            rows = values[values[:, 0] == unit]
            elapsed = rows[:, 1].astype(int)
            engines.append(v1.Engine(f"{fd}:{unit}", v1.causal_features(rows[:, 2:]), (elapsed[-1] - elapsed).astype(float), int(elapsed[-1]), fd))
        groups[split] = engines
        cur += n
    return groups


def causal_trigger_features(engine: v1.Engine, prediction: np.ndarray, const_shape: np.ndarray, head_shape: np.ndarray, s_const: float, s_head: float, h: float) -> np.ndarray:
    qc = v3.alarm_prediction(prediction, const_shape, s_const)
    qh = v3.alarm_prediction(prediction, head_shape, s_head)
    buffer = .75 * h
    diff_threshold = .15 * h
    idx = np.flatnonzero((qc <= h + buffer) | (np.abs(qh - qc) >= diff_threshold))
    t = int(idx[0]) if len(idx) else len(qc) - 1
    n = t + 1
    w = min(5, n)
    def slope(a: np.ndarray) -> float:
        return float((a[t] - a[max(0, t - w + 1)]) / max(1, w - 1))
    feats = [
        float(qc[t] / max(h, 1.)), float(qh[t] / max(h, 1.)), float((qh[t] - qc[t]) / max(h, 1.)),
        slope(qc) / max(h, 1.), slope(qh) / max(h, 1.), float(np.std(qc[:n]) / max(h, 1.)),
        float(np.std(qh[:n]) / max(h, 1.)), float(n), float(engine.x[t, -1]),
    ]
    x = np.asarray(engine.x[:n], float)
    for j in range(min(6, x.shape[1])):
        feats.extend([float(x[-1, j]), float(x[:, j].mean()), float(x[:, j].std())])
    return np.asarray(feats, float)


class GateModel:
    def __init__(self) -> None:
        self.classifier = None
        self.constant: float | None = None
        self.regressor = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=9, learning_rate=.08, l2_regularization=2., random_state=29)

    def fit(self, x: np.ndarray, unsafe: np.ndarray, waste_diff: np.ndarray) -> "GateModel":
        if len(np.unique(unsafe)) < 2:
            self.constant = float(unsafe[0]) if len(unsafe) else 0.0
        else:
            self.classifier = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=9, learning_rate=.08, l2_regularization=2., random_state=23)
            self.classifier.fit(x, unsafe)
        self.regressor.fit(x, waste_diff)
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        risk = np.full(len(x), self.constant) if self.classifier is None else self.classifier.predict_proba(x)[:, 1]
        return np.clip(risk, 0, 1), self.regressor.predict(x)


def evaluate_engines(engines, predictions, shapes, shifts, h, delay, blackout):
    out = []
    for e, f, g, s in zip(engines, predictions, shapes, shifts):
        q = v3.alarm_prediction(f, g, float(s))
        out.append(v3.exact_outcome(q, e.failure, h, delay, blackout))
    return out


def certify_observed(outcomes: list[dict[str, Any]], epsilon: float, delta: float, public: bool, n_test: int) -> dict[str, Any]:
    k = int(sum(o["unsafe"] for o in outcomes)); n = len(outcomes)
    if public:
        allowed_test = int(math.floor(epsilon * n_test + 1e-12))
        valid = [a for a in range(n + 1) if v4.finite_tail(n, n_test, allowed_test, a) <= delta]
        max_allowed = max(valid) if valid else -1
        passed = k <= max_allowed
        return {"certified": bool(passed), "n": n, "failures": k, "max_allowed_cal_failures": max_allowed, "allowed_test_failures": allowed_test, "delta": delta, "scope": "finite_random_split_remainder"}
    upper = cp_upper(k, n, delta)
    return {"certified": bool(upper <= epsilon), "n": n, "failures": k, "risk_upper": upper, "delta": delta, "scope": "iid_synthetic_engine_population"}


def run_one(groups, seed: int, dataset: str, output: Path, quick: bool = False):
    public = dataset != "synthetic"
    h, delay, blackout = (20. if public else 9.), 5, 4
    epsilon = .10 if public else .05
    x = np.concatenate([e.x[::3] for e in groups["base"]]); y = np.concatenate([e.y[::3] for e in groups["base"]])
    base = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=15, learning_rate=.08, l2_regularization=1., random_state=seed).fit(x, y)
    pred = {s: [base.predict(e.x) for e in es] for s, es in groups.items()}
    margin = max(v2.required_margin(f, h, delay, blackout) for f in pred["margin"])
    shape_models = v3.fit_shapes(groups, pred, margin)
    comp = {s: [v3.shape_components(e, f, shape_models, h) for e, f in zip(es, pred[s])] for s, es in groups.items()}
    ages = [e.x[:, -1] for e in groups["endpoint"]]
    age_mean = float(v4.engine_mean(ages)); age_scale = max(float(np.sqrt(v4.engine_mean([(a - age_mean) ** 2 for a in ages]))), 1e-8)
    bases = {s: [v4.basis_features(e, f, c, h, age_mean, age_scale) for e, f, c in zip(es, pred[s], comp[s])] for s, es in groups.items()}
    bound = 2 * h
    theta, mse_fit = v4.fit_centered_mse(bases["endpoint"], groups["endpoint"], pred["endpoint"], bound)
    constant = {s: [np.full(len(f), margin) for f in pred[s]] for s in groups}
    head = {}
    for s in groups:
        values, _ = v4.centered_values(bases[s], theta, bound, bases["endpoint"])
        head[s] = [margin + r for r in values]
    delta_branch = .05 / 3
    const_scores = np.array([v3.required_shift(f, g, h, delay, blackout) for f, g in zip(pred["cal"], constant["cal"])])
    head_scores = np.array([v3.required_shift(f, g, h, delay, blackout) for f, g in zip(pred["cal"], head["cal"])])
    cert_const = v3.calibrate_shift(const_scores, len(groups["test"]), epsilon, delta_branch, public)
    cert_head = v3.calibrate_shift(head_scores, len(groups["test"]), epsilon, delta_branch, public)
    # Causal gate model trained on one half of cost engines and qualified on the other.
    idx = np.arange(len(groups["cost"])); rng = np.random.default_rng(np.random.SeedSequence([seed, 8812])); idx = rng.permutation(idx); cut = max(3, len(idx) // 2)
    itr, idev = idx[:cut], idx[cut:]
    s_const_train = float(np.nextafter(max(v3.required_shift(f, g, h, delay, blackout) for f, g in zip(pred["head"], constant["head"])), np.inf))
    s_head_train = float(np.nextafter(max(v3.required_shift(f, g, h, delay, blackout) for f, g in zip(pred["head"], head["head"])), np.inf))
    features = [causal_trigger_features(e, f, gc, gh, s_const_train, s_head_train, h) for e, f, gc, gh in zip(groups["cost"], pred["cost"], constant["cost"], head["cost"])]
    oc = evaluate_engines(groups["cost"], pred["cost"], constant["cost"], [s_const_train] * len(groups["cost"]), h, delay, blackout)
    oh = evaluate_engines(groups["cost"], pred["cost"], head["cost"], [s_head_train] * len(groups["cost"]), h, delay, blackout)
    unsafe = np.array([int(a["unsafe"] == 0 and b["unsafe"] == 1) for a, b in zip(oc, oh)])
    waste_diff = np.array([b["waste"] - a["waste"] for a, b in zip(oc, oh)])
    gate = GateModel().fit(np.asarray(features)[itr], unsafe[itr], waste_diff[itr])
    rdev, gdev = gate.predict(np.asarray(features)[idev])
    ydev = unsafe[idev]
    prevalence = float(ydev.mean()) if len(ydev) else 0.
    auc = float(roc_auc_score(ydev, rdev)) if len(np.unique(ydev)) == 2 else None
    ap = float(average_precision_score(ydev, rdev)) if len(np.unique(ydev)) == 2 else None
    corr = float(np.corrcoef(gdev, waste_diff[idev])[0, 1]) if len(idev) > 2 and np.std(gdev) > 0 and np.std(waste_diff[idev]) > 0 else None
    threshold_records = []
    for th in (.02, .05, .10, .20, .30):
        use = (rdev <= th) & (gdev < -.002)
        new_unsafe = float(ydev[use].mean()) if np.any(use) else 0.
        threshold_records.append({"threshold": th, "head_rate": float(use.mean()), "observed_new_unsafe": new_unsafe, "mean_predicted_gain": float(gdev[use].mean()) if np.any(use) else 0.})
    qualified_thresholds = [r for r in threshold_records if .20 <= r["head_rate"] <= .80 and r["observed_new_unsafe"] <= .01]
    model_qualified = bool(auc is not None and auc >= .70 and ap is not None and ap >= max(3 * prevalence, 1e-12) and corr is not None and corr >= .30 and qualified_thresholds)
    chosen_th = min(qualified_thresholds, key=lambda r: (r["mean_predicted_gain"], r["threshold"])) if model_qualified else None
    def branch_out(split: str, threshold: float | None):
        feats = np.asarray([causal_trigger_features(e, f, gc, gh, cert_const.get("safety_margin", 0.), cert_head.get("safety_margin", 0.), h) for e, f, gc, gh in zip(groups[split], pred[split], constant[split], head[split])])
        if threshold is None:
            use = np.zeros(len(feats), bool)
        else:
            rr, gg = gate.predict(feats); use = (rr <= threshold) & (gg < -.002)
        shapes = [head[split][i] if use[i] else constant[split][i] for i in range(len(use))]
        shifts = [cert_head.get("safety_margin", 0.) if use[i] else cert_const.get("safety_margin", 0.) for i in range(len(use))]
        return evaluate_engines(groups[split], pred[split], shapes, shifts, h, delay, blackout), use
    const_cal = evaluate_engines(groups["cal"], pred["cal"], constant["cal"], [cert_const.get("safety_margin", 0.)] * len(groups["cal"]), h, delay, blackout)
    head_cal = evaluate_engines(groups["cal"], pred["cal"], head["cal"], [cert_head.get("safety_margin", 0.)] * len(groups["cal"]), h, delay, blackout)
    gate_cal, gate_cal_use = branch_out("cal", None if chosen_th is None else float(chosen_th["threshold"]))
    cert_gate = certify_observed(gate_cal, epsilon, delta_branch, public, len(groups["test"])) if model_qualified else {"certified": False, "reason": "qualification_failed"}
    methods = {
        "constant": (const_cal, cert_const, 0.),
        "global_head": (head_cal, cert_head, 1.),
        "causal_gate": (gate_cal, cert_gate, float(gate_cal_use.mean()) if len(gate_cal_use) else 0.),
    }
    # Cost selection uses held-out cost engines after branch shifts are fixed.
    cost_eval = {}
    const_cost = evaluate_engines(groups["cost"], pred["cost"], constant["cost"], [cert_const.get("safety_margin", 0.)] * len(groups["cost"]), h, delay, blackout)
    head_cost = evaluate_engines(groups["cost"], pred["cost"], head["cost"], [cert_head.get("safety_margin", 0.)] * len(groups["cost"]), h, delay, blackout)
    gate_cost, gate_cost_use = branch_out("cost", None if chosen_th is None else float(chosen_th["threshold"]))
    for name, o in (("constant", const_cost), ("global_head", head_cost), ("causal_gate", gate_cost)):
        cert = methods[name][1]
        cost_eval[name] = {"waste": float(np.mean([x["waste"] for x in o])), "risk": float(np.mean([x["unsafe"] for x in o])), "certified": bool(cert.get("certified", False))}
    eligible = [m for m in ("constant", "global_head", "causal_gate") if cost_eval[m]["certified"]]
    best = min(eligible, key=lambda m: (cost_eval[m]["waste"], cost_eval[m]["risk"], m)) if eligible else "constant"
    chosen = {"constant": "constant", "global_head": "global_head", "causal_gate": "causal_gate", "best_certified": best}
    rows = []; results = []
    for method, branch in chosen.items():
        if branch == "constant":
            shapes = constant["test"]; shifts = [cert_const.get("safety_margin", 0.)] * len(groups["test"]); use = np.zeros(len(shapes), bool); cert = cert_const
        elif branch == "global_head":
            shapes = head["test"]; shifts = [cert_head.get("safety_margin", 0.)] * len(groups["test"]); use = np.ones(len(shapes), bool); cert = cert_head
        else:
            out_tmp, use = branch_out("test", None if chosen_th is None else float(chosen_th["threshold"])); shapes = None; shifts = None; cert = cert_gate
        out = out_tmp if branch == "causal_gate" else evaluate_engines(groups["test"], pred["test"], shapes, shifts, h, delay, blackout)
        results.append({"method": method, "selected_branch": branch, "certification": cert, "risk": float(np.mean([o["unsafe"] for o in out])), "waste": float(np.mean([o["waste"] for o in out])), "mean_blackout_failure": float(np.mean([o["mean_blackout_failure"] for o in out])), "head_rate": float(use.mean())})
        for e, o, u in zip(groups["test"], out, use):
            rows.append({"seed": seed, "dataset": dataset, "method": method, "root_id": e.root, "selected_branch": branch, "unsafe": o["unsafe"], "waste": o["waste"], "mean_blackout_failure": o["mean_blackout_failure"], "used_head": int(u)})
    detail = {"seed": seed, "dataset": dataset, "results": results, "theta": theta.tolist(), "mse_fit": mse_fit, "gate_qualification": {"prevalence": prevalence, "roc_auc": auc, "average_precision": ap, "waste_correlation": corr, "thresholds": threshold_records, "qualified": model_qualified, "chosen_threshold": chosen_th}, "branch_cost_selection": cost_eval}
    write_json(output / "results" / f"run_{dataset}_{seed}.json", detail)
    return detail, rows


def run(project_root: str | Path, output: str | Path, seeds=SEEDS, datasets=("synthetic", "FD002", "FD004", "FD001", "FD003"), quick: bool = False):
    project_root, output = Path(project_root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    (output / "results").mkdir(parents=True, exist_ok=True)
    sizes = dict(base=80, margin=60, endpoint=40, head=40, cal=160, cost=120, test=250) if quick else dict(base=150, margin=120, endpoint=70, head=75, cal=400, cost=400, test=1000)
    protocol = {"experiment": "PHT_v8", "seeds": list(seeds), "datasets": list(datasets), "methods": list(METHODS), "synthetic_sizes": sizes, "causal_gate": "event-triggered; no final lifetime or lifetime fraction", "branch_shifts": "constant and head calibrated separately", "original_pht_lstm_reproduction": False, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(output / "protocol.json", protocol)
    details = []; raw = []; per_seed = []; started = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            for dataset in datasets:
                if dataset == "synthetic": groups = v1.synthetic_fleet(seed, sizes)
                elif dataset in ("FD002", "FD004"): groups = v5.public_groups(project_root / "baseline_v2" / "data", dataset, seed)
                else: groups = public_groups_small(project_root / "baseline_v2" / "data", dataset, seed)
                detail, rows = run_one(groups, seed, dataset, output, quick); details.append(detail); raw.extend(rows)
                for r in detail["results"]:
                    per_seed.append({"seed": seed, "dataset": dataset, "method": r["method"], "selected_branch": r["selected_branch"], "certified": bool(r["certification"].get("certified", False)), "risk": r["risk"], "waste": r["waste"], "mean_blackout_failure": r["mean_blackout_failure"], "head_rate": r["head_rate"]})
                print(json.dumps({"experiment": "PHT_v8", "seed": seed, "dataset": dataset, "qualified_gate": detail["gate_qualification"]["qualified"]}), flush=True)
    with gzip.open(output / "roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    with (output / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0])); w.writeheader(); w.writerows(per_seed)
    summary = {}; comparisons = {}
    for dataset in datasets:
        summary[dataset] = {}
        for method in METHODS:
            rs = [r for r in per_seed if r["dataset"] == dataset and r["method"] == method]
            summary[dataset][method] = {k: interval([r[k] for r in rs]) for k in ("risk", "waste", "mean_blackout_failure", "head_rate")}
            summary[dataset][method]["certified_seeds"] = int(sum(r["certified"] for r in rs))
        comparisons[dataset] = {}
        base = {r["seed"]: r for r in per_seed if r["dataset"] == dataset and r["method"] == "constant"}
        for method in ("global_head", "causal_gate", "best_certified"):
            cur = {r["seed"]: r for r in per_seed if r["dataset"] == dataset and r["method"] == method}
            comparisons[dataset][f"{method}_minus_constant"] = {k: interval([cur[s][k] - base[s][k] for s in seeds]) for k in ("risk", "waste", "mean_blackout_failure")}
    result = {"experiment": "PHT_v8", "protocol": protocol, "summary": summary, "comparisons": comparisons, "details": details, "elapsed_seconds": time.perf_counter() - started, "limitations": ["HGBR postprediction pilot, not original PHT-LSTM.", "FD001/FD003 are additional C-MAPSS domains, not a new real-world external fleet."]}
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--project-root", default="."); ap.add_argument("--output", required=True); ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS)); ap.add_argument("--datasets", nargs="+", default=["synthetic", "FD002", "FD004", "FD001", "FD003"]); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(); run(args.project_root, args.output, tuple(args.seeds), tuple(args.datasets), args.quick)
