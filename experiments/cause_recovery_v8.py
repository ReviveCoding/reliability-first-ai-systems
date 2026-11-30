"""C v8: overlapping diagnostics, feature-bank selection, partial feedback.

Each adaptation/selection root reveals one logged action only. Four feature
families compete under IPS, self-normalized IPS, and doubly robust policy-value
estimators. Final harm/completion certification uses newly executed policy
outcomes, never off-policy pseudo-observations.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v7 as v7

SEEDS = (1201, 1213, 1223, 1231, 1237)
TIERS = ("weak", "medium", "strong")
BUDGETS = (120, 480)
FEATURE_FAMILIES = ("B", "D", "BD", "A")
METHODS = ("bin_only", "ips_selected", "snips_selected", "dr_selected", "fullinfo_selected")
COMPLETION_THRESHOLDS = (.40, .50, .60, .70)
RISK_LIMIT = .05


def stable_normal(root_id: str, tag: str) -> float:
    h1 = int(hashlib.sha256(f"{root_id}|{tag}|1".encode()).hexdigest()[:13], 16) / 16**13
    h2 = int(hashlib.sha256(f"{root_id}|{tag}|2".encode()).hexdigest()[:13], 16) / 16**13
    return float(np.sqrt(-2 * np.log(max(h1, 1e-12))) * np.cos(2 * np.pi * h2))


def diagnostic_features(roots: list[old.Root], tier: str, split: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    sep = {"weak": .10, "medium": .20, "strong": .31}[tier]
    directions = np.array([[1., -.5, 0., -.5], [-.5, 1., -.5, .55], [0., -.5, 1., .55]])
    diag = []; missing = []
    for r in roots:
        vals = .5 + sep * directions[r.cause] + np.array([stable_normal(r.root_id, f"d{j}") for j in range(4)]) * .28
        miss = np.array([v7.stable_noise(r.root_id, f"miss{j}") < .10 for j in range(4)])
        if v7.stable_noise(r.root_id, "delay_fresh") < .12:
            vals[1] = .5 + .30 * stable_normal(r.root_id, "delayed")
        if v7.stable_noise(r.root_id, "wrong_service") < .08:
            vals[2] = 1 - vals[2]
        vals[3] += .12 * (r.bin_id >= 4) + .10 * stable_normal(r.root_id, "corr_disagree")
        if split == "test":
            vals += np.array([.03, -.025, .02, .0])
        vals = np.clip(vals, 0, 1); vals[miss] = .5
        diag.append(vals); missing.append(miss.astype(float))
    d = np.asarray(diag); m = np.asarray(missing); b = np.eye(8)[[r.bin_id for r in roots]]
    families = {
        "B": b,
        "D": np.c_[d, m],
        "BD": np.c_[b, d, m],
        "A": np.c_[b, d, m, d[:, 0] * d[:, 1], d[:, 2] * d[:, 3], d[:, 0] * d[:, 3], d[:, 1] * d[:, 2]],
    }
    return families, d


class CategoryModel:
    def __init__(self, model=None, constant=None): self.model = model; self.constant = constant
    def predict(self, x):
        if self.model is None: return np.tile(self.constant, (len(x), 1))
        raw = self.model.predict_proba(x); p = np.zeros((len(x), 3))
        for j, c in enumerate(self.model.classes_): p[:, int(c)] = raw[:, j]
        p += 1e-4
        return p / p.sum(1, keepdims=True)


def categories(outcomes):
    safe = outcomes["success"] * (1 - outcomes["harm"]); harm = outcomes["harm"]
    return np.where(safe, 0, np.where(harm, 1, 2)).astype(int)


def logged_actions(seed: int, split: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    tag = int(hashlib.sha256(("c_v8:" + split).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([seed, tag, 8831]))
    action = rng.integers(0, 3, n)
    return action, np.full(n, 1 / 3.)


def fit_family(x: np.ndarray, logged_action: np.ndarray, outcomes: dict[str, np.ndarray], budget: int) -> list[CategoryModel]:
    cats = categories(outcomes)[:budget]
    x = x[:budget]; a = logged_action[:budget]
    models = []
    for action in range(3):
        mask = a == action; y = cats[mask, action]; xx = x[mask]
        vals, counts = np.unique(y, return_counts=True)
        if len(vals) < 2:
            p = np.full(3, .5); p[vals[0] if len(vals) else 2] += max(1, len(y)); p /= p.sum(); models.append(CategoryModel(constant=p))
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.7, max_iter=1000, random_state=31))
            model.fit(xx, y); models.append(CategoryModel(model=model))
    return models


def predict_family(models: list[CategoryModel], x: np.ndarray) -> np.ndarray:
    return np.stack([m.predict(x) for m in models], axis=1)


def policy_from_prob(prob: np.ndarray) -> np.ndarray:
    util = prob[:, :, 0] - old.COSTS[None, :3]
    best = np.argmax(util, axis=1); val = util[np.arange(len(util)), best]
    return np.where(val > 0, best, 3).astype(int)


def outcome_for_actions(actions: np.ndarray, outcomes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rows = np.arange(len(actions)); stop = actions == 3; safe_action = np.minimum(actions, 2)
    ext = lambda arr: arr[rows, safe_action] * (~stop)
    success = ext(outcomes["success"]); harm = ext(outcomes["harm"]); safe = success * (1 - harm); cost = np.where(stop, 0., old.COSTS[safe_action])
    return {"success": success, "harm": harm, "safe": safe, "cost": cost, "utility": success - cost, "stop": stop.astype(int)}


def policy_value_estimates(policy: np.ndarray, prob: np.ndarray, logged_action: np.ndarray, propensity: np.ndarray, outcomes: dict[str, np.ndarray]) -> dict[str, float]:
    rows = np.arange(len(policy)); stop = policy == 3; pi = np.minimum(policy, 2)
    logged_u = outcomes["success"][rows, logged_action] - old.COSTS[logged_action]
    m = prob[:, :, 0] - old.COSTS[None, :3]
    m_pi = np.where(stop, 0., m[rows, pi]); m_log = m[rows, logged_action]
    hit = (~stop) & (pi == logged_action); w = hit.astype(float) / propensity
    ips = float(np.mean(w * logged_u))
    snips = float(np.sum(w * logged_u) / np.sum(w)) if np.sum(w) > 0 else -np.inf
    dr = float(np.mean(m_pi + w * (logged_u - m_log)))
    full = float(np.mean(outcome_for_actions(policy, outcomes)["utility"]))
    return {"ips": ips, "snips": snips, "dr": dr, "fullinfo": full}


def cert(actions: np.ndarray, outcomes: dict[str, np.ndarray], alpha: float) -> dict[str, Any]:
    o = outcome_for_actions(actions, outcomes); n = len(actions); kh = int(o["harm"].sum()); ks = int(o["safe"].sum())
    hu = cp_upper(kh, n, alpha); sl = cp_lower(ks, n, alpha)
    frontier = {str(t): bool(hu <= RISK_LIMIT and sl >= t) for t in COMPLETION_THRESHOLDS}
    return {"passed": bool(hu <= RISK_LIMIT and sl >= .40), "harm_upper": hu, "completion_lower": sl, "harm_count": kh, "safe_count": ks, "n": n, "frontier": frontier}


def metrics(actions: np.ndarray, outcomes: dict[str, np.ndarray]) -> dict[str, float]:
    o = outcome_for_actions(actions, outcomes)
    return {"utility": float(o["utility"].mean()), "safe_completion": float(o["safe"].mean()), "harm": float(o["harm"].mean()), "cost": float(o["cost"].mean()), "stop_fraction": float(o["stop"].mean())}


def cause_auc(adapt_x: np.ndarray, adapt_causes: np.ndarray, select_x: np.ndarray, select_causes: np.ndarray) -> float | None:
    try:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=1000))
        model.fit(adapt_x, adapt_causes); p = model.predict_proba(select_x); y = label_binarize(select_causes, classes=[0, 1, 2])
        return float(roc_auc_score(y, p, average="macro", multi_class="ovr"))
    except Exception:
        return None


def preview_outcomes(roots: list[old.Root], regime: str, gate: str) -> dict[str, np.ndarray]:
    # Diagnostic action available only after every learned candidate fails.
    n = len(roots); success = np.zeros((n, 3), int); harm = np.zeros((n, 3), int)
    for i, r in enumerate(roots):
        base = .68 if regime == "low_recoverability_stress" else .72
        if gate == "difficulty_correlated": base -= .08
        draw = v7.stable_noise(r.root_id, "preview")
        success[i, :] = int(draw < base)
        harm[i, :] = int(v7.stable_noise(r.root_id, "preview_harm") < .004)
    return {"success": success, "harm": harm}


def run(output_dir: str | Path = "results/c", seeds=SEEDS, quick: bool = False, regimes=None):
    out = Path(output_dir); regimes = tuple(v3.REGIMES if regimes is None else regimes)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = (120,) if quick else BUDGETS
    sizes = {"adapt": max(budgets), "selection": 300 if quick else 1200, "calibration": 300 if quick else 1000, "test": 500 if quick else 3500}
    protocol = {"experiment": "C_v8", "seeds": list(seeds), "tiers": list(TIERS), "regimes": list(regimes), "gates": list(v3.GATES), "budgets": list(budgets), "sizes": sizes, "feature_families": list(FEATURE_FAMILIES), "methods": list(METHODS), "partial_feedback": "one uniformly logged action per adaptation and selection root", "completion_frontier": list(COMPLETION_THRESHOLDS), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out / "protocol.json", protocol)
    rows = []; raw = []; audits = []; started = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            for regime in regimes:
                prior, response, factors = v3.regime_settings(regime)
                roots = {s: old.sample_roots(seed, f"v8:{regime}:{s}", sizes[s], prior) for s in sizes}
                bins = {s: np.array([r.bin_id for r in rr]) for s, rr in roots.items()}
                causes = {s: np.array([r.cause for r in rr]) for s, rr in roots.items()}
                logged = {s: logged_actions(seed, f"{regime}:{s}", sizes[s]) for s in ("adapt", "selection")}
                outcomes = {(s, g): v3.rollout(roots[s], response, factors, g, seed, f"v8:{regime}:{s}") for s in roots for g in v3.GATES}
                for tier in TIERS:
                    feats = {s: diagnostic_features(roots[s], tier, s)[0] for s in roots}
                    aucs = {fam: cause_auc(feats["adapt"][fam], causes["adapt"], feats["selection"][fam], causes["selection"]) for fam in FEATURE_FAMILIES}
                    strong_proxy = bool(aucs["D"] is not None and aucs["D"] > .90)
                    for budget in budgets:
                        for gate in v3.GATES:
                            adapt_out = outcomes[("adapt", gate)]; select_out = outcomes[("selection", gate)]; cal_out = outcomes[("calibration", gate)]; test_out = outcomes[("test", gate)]
                            a_adapt, p_adapt = logged["adapt"]; a_select, p_select = logged["selection"]
                            family = {}; policies = {}
                            for fam in FEATURE_FAMILIES:
                                models = fit_family(feats["adapt"][fam], a_adapt, adapt_out, budget)
                                prob = {s: predict_family(models, feats[s][fam]) for s in ("selection", "calibration", "test")}
                                policies[fam] = {s: policy_from_prob(prob[s]) for s in prob}
                                family[fam] = {"models": models, "prob": prob}
                            estimates = {est: {} for est in ("ips", "snips", "dr", "fullinfo")}
                            for fam in FEATURE_FAMILIES:
                                val = policy_value_estimates(policies[fam]["selection"], family[fam]["prob"]["selection"], a_select, p_select, select_out)
                                for est in estimates: estimates[est][fam] = val[est]
                            selected_family = {est: max(FEATURE_FAMILIES, key=lambda fam: (estimates[est][fam], -FEATURE_FAMILIES.index(fam))) for est in estimates}
                            method_family = {"bin_only": "B", "ips_selected": selected_family["ips"], "snips_selected": selected_family["snips"], "dr_selected": selected_family["dr"], "fullinfo_selected": selected_family["fullinfo"]}
                            alpha = .05 / (len(METHODS) * 2)
                            certificates = {m: cert(policies[fam]["calibration"], cal_out, alpha) for m, fam in method_family.items()}
                            bin_cert = certificates["bin_only"]
                            for method, fam in method_family.items():
                                direct_actions = policies[fam]["test"]; direct_met = metrics(direct_actions, test_out); direct_ok = certificates[method]["passed"]
                                if direct_ok:
                                    actions = direct_actions; fallback = "none"; deployed_ok = True
                                elif bin_cert["passed"]:
                                    actions = policies["B"]["test"]; fallback = "bin_only"; deployed_ok = True
                                else:
                                    actions = np.full(len(roots["test"]), 3); fallback = "stop"; deployed_ok = False
                                met = metrics(actions, test_out)
                                rows.append({"seed": seed, "regime": regime, "tier": tier, "budget": budget, "gate": gate, "method": method, "selected_family": fam, "strong_proxy": strong_proxy, "direct_certified": direct_ok, "deployed_certified": deployed_ok, "fallback": fallback, **met, "direct_utility": direct_met["utility"], "direct_harm": direct_met["harm"], "direct_safe_completion": direct_met["safe_completion"], "completion_lower": certificates[method]["completion_lower"], "harm_upper": certificates[method]["harm_upper"]})
                                actual = outcome_for_actions(actions, test_out)
                                for i, r in enumerate(roots["test"]):
                                    raw.append({"seed": seed, "regime": regime, "tier": tier, "budget": budget, "gate": gate, "method": method, "root_id": r.root_id, "bin_id": r.bin_id, "cause_eval_only": r.cause, "action": int(actions[i]), "success": int(actual["success"][i]), "harm": int(actual["harm"][i]), "safe_completion": int(actual["safe"][i]), "cost": float(actual["cost"][i]), "stop": int(actual["stop"][i]), "selected_family": fam, "fallback": fallback})
                            all_failed = not any(c["passed"] for c in certificates.values())
                            preview = None
                            if all_failed and gate == "difficulty_correlated":
                                po = preview_outcomes(roots["calibration"], regime, gate); pa = np.zeros(len(roots["calibration"]), int); pc = cert(pa, po, alpha)
                                ptest = preview_outcomes(roots["test"], regime, gate); pm = metrics(np.zeros(len(roots["test"]), int), ptest)
                                preview = {"certificate": pc, "test": pm}
                            audits.append({"seed": seed, "regime": regime, "tier": tier, "budget": budget, "gate": gate, "cause_macro_auc": aucs, "strong_proxy": strong_proxy, "estimates": estimates, "selected_family": selected_family, "certificates": certificates, "preview_pilot": preview})
                print(json.dumps({"experiment": "C_v8", "seed": seed, "regime": regime}), flush=True)
    with (out / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with gzip.open(out / "test_roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    write_json(out / "audit.json", audits)
    aggregate = {}; comparisons = {}
    for tier in TIERS:
        aggregate[tier] = {}; comparisons[tier] = {}
        for regime in regimes:
            aggregate[tier][regime] = {}; comparisons[tier][regime] = {}
            for budget in budgets:
                aggregate[tier][regime][str(budget)] = {}; comparisons[tier][regime][str(budget)] = {}
                for gate in v3.GATES:
                    sub = [r for r in rows if (r["tier"], r["regime"], r["budget"], r["gate"]) == (tier, regime, budget, gate)]
                    aggregate[tier][regime][str(budget)][gate] = {}
                    for method in METHODS:
                        rs = [r for r in sub if r["method"] == method]
                        aggregate[tier][regime][str(budget)][gate][method] = {k: interval([r[k] for r in rs]) for k in ("utility", "safe_completion", "harm", "cost", "stop_fraction")}
                        aggregate[tier][regime][str(budget)][gate][method]["direct_certified_seeds"] = int(sum(r["direct_certified"] for r in rs)); aggregate[tier][regime][str(budget)][gate][method]["selection_counts"] = dict(Counter(r["selected_family"] for r in rs))
                    base = {r["seed"]: r for r in sub if r["method"] == "bin_only"}
                    comparisons[tier][regime][str(budget)][gate] = {}
                    for method in METHODS[1:]:
                        cur = {r["seed"]: r for r in sub if r["method"] == method}
                        comparisons[tier][regime][str(budget)][gate][f"{method}_minus_bin"] = {k: interval([cur[s][k] - base[s][k] for s in seeds]) for k in ("utility", "safe_completion", "harm", "cost", "stop_fraction")}
    result = {"experiment": "C_v8", "protocol": protocol, "aggregate": aggregate, "comparisons": comparisons, "audit": audits, "elapsed_seconds": time.perf_counter() - started, "limitations": ["Synthetic sandbox; overlapping diagnostics remain simulator-generated and require external validation.", "Partial-feedback fitting and selection are primary; full-information selection is diagnostic only."]}
    write_json(out / "summary.json", result); return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output-dir", default="results/c"); ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS)); ap.add_argument("--regimes", nargs="+", default=None); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(); run(args.output_dir, tuple(args.seeds), args.quick, args.regimes)
