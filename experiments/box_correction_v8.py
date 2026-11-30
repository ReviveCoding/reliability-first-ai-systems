"""ABC v8: object-structured incremental-risk routing.

Synthetic independent geometry confirmation. Scalar and per-edge heads are
frozen before router training. The router directly models the event that a
scalar-safe object becomes unsafe under per-edge correction. A separate
probability calibration split precedes whole-image policy calibration.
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
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import interval, write_json
from . import box_correction_v6 as v6

SEEDS = (1201, 1213, 1223, 1231, 1237)
RHO = .90
WHOLE_RISK_LIMIT = .085
INCREMENTAL_LIMIT = .005
ALPHA = .05
METHODS = ("scalar", "per_edge", "router", "interpolation", "best_certified")


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def generate(n: int, seed: int, split: str) -> dict[str, Any]:
    tag = int(hashlib.sha256(("v8:" + split).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([seed, tag, 8807]))
    k = 4
    base_centers = np.array([[.17, .24], [.42, .68], [.69, .28], [.83, .70]])
    centers = np.broadcast_to(base_centers, (n, k, 2)).copy() + rng.normal(0, .007, (n, k, 2))
    scale = rng.uniform(.72, 1.35, (n, k)); aspect = rng.uniform(.55, 1.65, (n, k)); unc = rng.beta(1.4, 1.8, (n, k))
    conf = np.clip(.94 - .42 * unc + rng.normal(0, .055, (n, k)), .03, .995)
    gt_w = .125 * scale * aspect; gt_h = .125 * scale / aspect
    gt_center = centers + rng.normal(0, .004 + .009 * unc[..., None], (n, k, 2))
    gt = np.stack((gt_center[..., 0] - gt_w / 2, gt_center[..., 1] - gt_h / 2, gt_center[..., 0] + gt_w / 2, gt_center[..., 1] + gt_h / 2), axis=-1)
    # Direction-specific bias: each object has a dominant miss side.
    dominant = rng.integers(0, 4, (n, k))
    raw = rng.normal(0, .010 + .016 * unc[..., None], (n, k, 4))
    for e in range(4):
        raw[..., e] += (dominant == e) * rng.uniform(.010, .034, (n, k))
    baseline = gt.copy()
    baseline[..., :2] += np.maximum(raw[..., :2], -.018)
    baseline[..., 2:] += np.minimum(raw[..., 2:], .018)
    baseline[..., 2] = np.maximum(baseline[..., 2], baseline[..., 0] + .018)
    baseline[..., 3] = np.maximum(baseline[..., 3], baseline[..., 1] + .018)
    margins = rng.uniform(.006, .035, (n, k, 4)) * (1 + .7 * unc[..., None])
    outer = baseline.copy()
    outer[..., 0] = np.minimum(baseline[..., 0], gt[..., 0]) - margins[..., 0]
    outer[..., 1] = np.minimum(baseline[..., 1], gt[..., 1]) - margins[..., 1]
    outer[..., 2] = np.maximum(baseline[..., 2], gt[..., 2]) + margins[..., 2]
    outer[..., 3] = np.maximum(baseline[..., 3], gt[..., 3]) + margins[..., 3]
    outer = np.clip(outer, 0, 1); baseline = np.clip(baseline, 0, 1); gt = np.clip(gt, 0, 1)
    infeasible = rng.random((n, k)) < .004
    gt[infeasible, 0] -= .035; gt[infeasible, 1] -= .028; gt[infeasible, 2] += .035; gt[infeasible, 3] += .028
    gt = np.clip(gt, 0, 1)
    extent = np.abs(baseline - outer)
    pos = centers - .5
    asym = np.std(extent, axis=-1, keepdims=True)
    x = np.concatenate((conf[..., None], unc[..., None], scale[..., None], aspect[..., None], pos, extent, extent ** 2, asym), axis=-1)
    return {"x": x, "outer": outer, "inner": baseline, "gt": gt, "root_id": np.array([f"{split}:{seed}:{i}" for i in range(n)]), "infeasible": infeasible}


def fit_heads(train: dict[str, Any]) -> dict[str, Any]:
    n, k, p = train["x"].shape
    x = train["x"].reshape(n * k, p)
    target = np.clip((train["gt"] - train["outer"]) / np.where(np.abs(train["inner"] - train["outer"]) < 1e-9, 1, train["inner"] - train["outer"]), 0, 1).reshape(n * k, 4)
    scaler = StandardScaler().fit(x); xs = scaler.transform(x)
    return {"scaler": scaler, "scalar": Ridge(alpha=8.).fit(xs, target.mean(1)), "edge": Ridge(alpha=8.).fit(xs, target)}


def predict_head(data: dict[str, Any], models: dict[str, Any], kind: str) -> np.ndarray:
    n, k, p = data["x"].shape; xs = models["scaler"].transform(data["x"].reshape(n * k, p))
    if kind == "scalar": u = np.repeat(models["scalar"].predict(xs)[:, None], 4, axis=1)
    elif kind == "per_edge": u = models["edge"].predict(xs)
    else: raise ValueError(kind)
    return np.clip(u.reshape(n, k, 4), 0, 1)


def choose_lambda(data: dict[str, Any], u: np.ndarray, grid: np.ndarray, target: float = .06) -> float:
    recs = []
    for lam in grid:
        ev = v6.evaluate(data, u, float(lam)); recs.append((float(lam), float(ev["risk"].mean()), float(ev["excess"].mean())))
    good = [r for r in recs if r[1] <= target]
    return max(good, key=lambda r: r[0])[0] if good else min(recs, key=lambda r: (r[1], r[2]))[0]


def object_features(data: dict[str, Any], us: np.ndarray, ue: np.ndarray, ls: float, le: float) -> np.ndarray:
    x = np.asarray(data["x"], float)
    n, k, _ = x.shape
    bs = v6.boxes(data, ls * us); be = v6.boxes(data, le * ue)
    area_s = np.maximum(0, bs[..., 2] - bs[..., 0]) * np.maximum(0, bs[..., 3] - bs[..., 1])
    area_e = np.maximum(0, be[..., 2] - be[..., 0]) * np.maximum(0, be[..., 3] - be[..., 1])
    diff = ue - us
    feat = np.concatenate((x, us, ue, diff, np.std(ue, axis=-1, keepdims=True), np.max(np.abs(diff), axis=-1, keepdims=True), area_s[..., None], area_e[..., None], (area_e - area_s)[..., None]), axis=-1)
    return feat.reshape(n * k, -1)


class ProbabilityCalibrator:
    def __init__(self, mode: str, model: Any): self.mode = mode; self.model = model
    def predict(self, score: np.ndarray) -> np.ndarray:
        score = np.asarray(score, float)
        if self.mode == "constant": return np.full(len(score), float(self.model))
        if self.mode == "isotonic": return np.clip(self.model.predict(score), 0, 1)
        return self.model.predict_proba(score[:, None])[:, 1]


def fit_router(route_train, probcal, us_train, ue_train, us_prob, ue_prob, ls, le):
    es = v6.evaluate(route_train, us_train, ls); ee = v6.evaluate(route_train, ue_train, le)
    rec_s = v6.metrics(v6.boxes(route_train, ls * us_train), route_train["gt"])[0]
    rec_e = v6.metrics(v6.boxes(route_train, le * ue_train), route_train["gt"])[0]
    y_obj = ((rec_s >= RHO) & (rec_e < RHO)).reshape(-1).astype(int)
    x_obj = object_features(route_train, us_train, ue_train, ls, le)
    if len(np.unique(y_obj)) < 2:
        clf = None; constant = float(y_obj[0])
    else:
        clf = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=15, learning_rate=.06, l2_regularization=2., class_weight="balanced", random_state=17).fit(x_obj, y_obj); constant = None
    score_prob = np.full(probcal["gt"].shape[:2], constant) if clf is None else clf.predict_proba(object_features(probcal, us_prob, ue_prob, ls, le))[:, 1].reshape(probcal["gt"].shape[:2])
    rec_sp = v6.metrics(v6.boxes(probcal, ls * us_prob), probcal["gt"])[0]
    rec_ep = v6.metrics(v6.boxes(probcal, le * ue_prob), probcal["gt"])[0]
    y_prob = ((rec_sp >= RHO) & (rec_ep < RHO)).reshape(-1).astype(int); raw = score_prob.reshape(-1)
    if len(np.unique(y_prob)) < 2:
        calibrator = ProbabilityCalibrator("constant", float(y_prob.mean()))
    else:
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y_prob)
        sig = LogisticRegression(C=1., max_iter=1000).fit(raw[:, None], y_prob)
        p_iso = iso.predict(raw); p_sig = sig.predict_proba(raw[:, None])[:, 1]
        calibrator = ProbabilityCalibrator("isotonic", iso) if brier_score_loss(y_prob, p_iso) <= brier_score_loss(y_prob, p_sig) else ProbabilityCalibrator("sigmoid", sig)
    raw_train = np.full(len(y_obj), constant) if clf is None else clf.predict_proba(x_obj)[:, 1]
    # Image-level excess gain model using object-structured moments.
    gain = ee["excess"] - es["excess"]
    image_x = np.concatenate((x_obj.reshape(len(route_train["gt"]), route_train["gt"].shape[1], -1).mean(1), x_obj.reshape(len(route_train["gt"]), route_train["gt"].shape[1], -1).max(1)), axis=1)
    reg = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, learning_rate=.06, l2_regularization=2., random_state=19).fit(image_x, gain)
    diagnostics = {"object_positive_rate": float(y_prob.mean()), "calibration_mode": calibrator.mode}
    if len(np.unique(y_prob)) == 2:
        p = calibrator.predict(raw)
        diagnostics.update(roc_auc=float(roc_auc_score(y_prob, p)), average_precision=float(average_precision_score(y_prob, p)), brier=float(brier_score_loss(y_prob, p)))
    else: diagnostics.update(roc_auc=None, average_precision=None, brier=None)
    return {"classifier": clf, "constant": constant, "calibrator": calibrator, "gain": reg, "diagnostics": diagnostics}


def router_scores(router, data, us, ue, ls, le):
    objx = object_features(data, us, ue, ls, le); n, k = data["gt"].shape[:2]
    raw = np.full(n * k, router["constant"]) if router["classifier"] is None else router["classifier"].predict_proba(objx)[:, 1]
    prob = router["calibrator"].predict(raw).reshape(n, k)
    image_risk = prob.max(1)
    resh = objx.reshape(n, k, -1); image_x = np.concatenate((resh.mean(1), resh.max(1)), axis=1)
    gain = router["gain"].predict(image_x)
    return image_risk, gain


def evaluate_policy(spec, data, us, ue, ls, le, router):
    es = v6.evaluate(data, us, ls); ee = v6.evaluate(data, ue, le)
    kind = spec["kind"]
    if kind == "scalar": use = np.zeros(len(data["gt"]), bool); box = v6.boxes(data, ls * us)
    elif kind == "per_edge": use = np.ones(len(data["gt"]), bool); box = v6.boxes(data, le * ue)
    elif kind == "router":
        score, gain = router_scores(router, data, us, ue, ls, le); use = score <= spec["threshold"]
        if spec.get("require_gain", False): use &= gain < 0
        bs = v6.boxes(data, ls * us); be = v6.boxes(data, le * ue); box = np.where(use[:, None, None], be, bs)
    elif kind == "interp":
        a = spec["alpha"]; box = (1 - a) * v6.boxes(data, ls * us) + a * v6.boxes(data, le * ue); use = np.full(len(data["gt"]), a > .5)
    else: raise ValueError(kind)
    rec, prec, f1, ex = v6.metrics(box, data["gt"]); risk = (rec.min(1) < RHO).astype(int)
    scalar_risk = es["risk"].astype(int); incremental = ((scalar_risk == 0) & (risk == 1)).astype(int); rescue = ((scalar_risk == 1) & (risk == 0)).astype(int)
    return {"risk": risk, "incremental": incremental, "rescue": rescue, "recall": rec.mean(1), "precision": prec.mean(1), "f1": f1.mean(1), "excess": ex.mean(1), "use_edge": use}


def run(root: str | Path = ".", seeds=SEEDS, quick: bool = False):
    root = Path(root); out = root / "results" / "abc"
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"model_train": 700, "router_train": 900, "probcal": 500, "selection": 600, "cal": 1200, "test": 1500} if quick else {"model_train": 3000, "router_train": 5000, "probcal": 2000, "selection": 3000, "cal": 8000, "test": 10000}
    thresholds = (.001, .0025, .005, .01, .02, .05, .10, .20, 1.0)
    specs = [{"name": "scalar", "kind": "scalar"}, {"name": "per_edge", "kind": "per_edge"}]
    specs += [{"name": f"router_{t:g}", "kind": "router", "threshold": t, "require_gain": False} for t in thresholds]
    specs += [{"name": f"router_gain_{t:g}", "kind": "router", "threshold": t, "require_gain": True} for t in thresholds]
    specs += [{"name": f"interp_{a:g}", "kind": "interp", "alpha": a} for a in (.25, .5, .75)]
    protocol = {"experiment": "ABC_v8", "seeds": list(seeds), "counts": counts, "whole_risk_limit": WHOLE_RISK_LIMIT, "incremental_limit": INCREMENTAL_LIMIT, "candidate_specs": specs, "geometry": "independent synthetic four-object fixed-correspondence confirmation; no detector/class/NMS", "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out / "protocol.json", protocol)
    rows = []; raw = []; audits = []; started = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            train = generate(counts["model_train"], seed, "model_train"); route = generate(counts["router_train"], seed, "router_train"); probcal = generate(counts["probcal"], seed, "probcal"); sel = generate(counts["selection"], seed, "selection"); cal = generate(counts["cal"], seed, "cal"); test = generate(counts["test"], seed, "test")
            models = fit_heads(train)
            us_sel, ue_sel = predict_head(sel, models, "scalar"), predict_head(sel, models, "per_edge")
            ls = choose_lambda(sel, us_sel, np.linspace(.45, .72, 16)); le = choose_lambda(sel, ue_sel, np.linspace(.62, .90, 16))
            us_route, ue_route = predict_head(route, models, "scalar"), predict_head(route, models, "per_edge")
            us_prob, ue_prob = predict_head(probcal, models, "scalar"), predict_head(probcal, models, "per_edge")
            router = fit_router(route, probcal, us_route, ue_route, us_prob, ue_prob, ls, le)
            us_cal, ue_cal = predict_head(cal, models, "scalar"), predict_head(cal, models, "per_edge")
            alpha = ALPHA / (len(specs) * 2)
            records = []
            for spec in specs:
                ev = evaluate_policy(spec, cal, us_cal, ue_cal, ls, le, router); n = len(ev["risk"])
                whole = cp_upper(int(ev["risk"].sum()), n, alpha); inc = cp_upper(int(ev["incremental"].sum()), n, alpha)
                records.append({"spec": spec, "whole_upper": whole, "incremental_upper": inc, "risk": float(ev["risk"].mean()), "incremental": float(ev["incremental"].mean()), "rescue": float(ev["rescue"].mean()), "excess": float(ev["excess"].mean()), "f1": float(ev["f1"].mean()), "edge_rate": float(ev["use_edge"].mean()), "passed": bool(whole <= WHOLE_RISK_LIMIT and inc <= INCREMENTAL_LIMIT)})
            passing = [r for r in records if r["passed"]]
            selected = min(passing, key=lambda r: (r["excess"], r["whole_upper"], r["spec"]["name"])) if passing else next(r for r in records if r["spec"]["name"] == "scalar")
            method_specs = {"scalar": next(r for r in records if r["spec"]["name"] == "scalar"), "per_edge": next(r for r in records if r["spec"]["name"] == "per_edge"), "router": selected if selected["spec"]["kind"] == "router" else min([r for r in passing if r["spec"]["kind"] == "router"], key=lambda r: (r["excess"], r["whole_upper"])) if any(r["spec"]["kind"] == "router" for r in passing) else next(r for r in records if r["spec"]["name"] == "scalar"), "interpolation": min([r for r in passing if r["spec"]["kind"] == "interp"], key=lambda r: (r["excess"], r["whole_upper"])) if any(r["spec"]["kind"] == "interp" for r in passing) else next(r for r in records if r["spec"]["name"] == "scalar"), "best_certified": selected}
            us_test, ue_test = predict_head(test, models, "scalar"), predict_head(test, models, "per_edge")
            for method, rec in method_specs.items():
                ev = evaluate_policy(rec["spec"], test, us_test, ue_test, ls, le, router)
                row = {"seed": seed, "method": method, "selected_spec": rec["spec"]["name"], "certified": bool(rec["passed"]), "lambda_scalar": ls, "lambda_edge": le, "risk": float(ev["risk"].mean()), "incremental_failure": float(ev["incremental"].mean()), "rescue": float(ev["rescue"].mean()), "recall": float(ev["recall"].mean()), "precision": float(ev["precision"].mean()), "f1": float(ev["f1"].mean()), "excess": float(ev["excess"].mean()), "edge_rate": float(ev["use_edge"].mean())}
                rows.append(row)
                for i, rid in enumerate(test["root_id"]):
                    raw.append({"seed": seed, "method": method, "root_id": rid, "selected_spec": rec["spec"]["name"], "risk": int(ev["risk"][i]), "incremental_failure": int(ev["incremental"][i]), "rescue": int(ev["rescue"][i]), "recall": float(ev["recall"][i]), "precision": float(ev["precision"][i]), "f1": float(ev["f1"][i]), "excess": float(ev["excess"][i]), "used_per_edge": int(ev["use_edge"][i])})
            audits.append({"seed": seed, "lambda_scalar": ls, "lambda_edge": le, "router_diagnostics": router["diagnostics"], "selected": selected, "frontier": records})
            print(json.dumps({"experiment": "ABC_v8", "seed": seed, "selected": selected["spec"]["name"], "router_auc": router["diagnostics"].get("roc_auc")}), flush=True)
    with (out / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with gzip.open(out / "test_roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    write_json(out / "audit.json", audits)
    summary = {}
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        summary[m] = {k: interval([r[k] for r in rs]) for k in ("risk", "incremental_failure", "rescue", "recall", "precision", "f1", "excess", "edge_rate")}
        summary[m]["certified_seeds"] = int(sum(r["certified"] for r in rs)); summary[m]["selection_counts"] = {s: sum(r["selected_spec"] == s for r in rs) for s in sorted(set(r["selected_spec"] for r in rs))}
    comparisons = {}
    base = {r["seed"]: r for r in rows if r["method"] == "scalar"}
    for m in ("per_edge", "router", "interpolation", "best_certified"):
        cur = {r["seed"]: r for r in rows if r["method"] == m}
        comparisons[f"{m}_minus_scalar"] = {k: interval([cur[s][k] - base[s][k] for s in seeds]) for k in ("risk", "incremental_failure", "rescue", "f1", "excess")}
    result = {"experiment": "ABC_v8", "protocol": protocol, "summary": summary, "comparisons": comparisons, "audit": audits, "elapsed_seconds": time.perf_counter() - started, "limitations": ["Synthetic fixed-correspondence geometry only; no detector, class error, missing proposal, or NMS.", "Router probability calibration and policy calibration are separate, but external frozen proposals were unavailable in the supplied runtime."]}
    write_json(out / "summary.json", result); return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS)); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(); run(args.root, tuple(args.seeds), args.quick)
