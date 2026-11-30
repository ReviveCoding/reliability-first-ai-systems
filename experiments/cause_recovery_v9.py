"""C v9: stable feature-bank selection with a reversible-preview action.

The primary learner observes one logged plan per adaptation/selection root.  Four
feature families compete under a two-fold stability rule: a richer family may
replace the bin-only reference only when its paired DR utility advantage has a
positive one-sided lower bound in both independent selection folds.  A fourth
plan performs a noisy reversible preview and then conditionally chooses one of
three recovery actions.  Final certification always uses newly executed root
outcomes, never off-policy estimates.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v7 as v7

SEEDS = (1301, 1303, 1307, 1319, 1327)
TIERS = ("weak", "medium", "strong")
FEATURE_FAMILIES = ("B", "D", "BD", "A")
METHODS = ("bin_only_direct", "stable_bank_direct", "stable_bank_preview", "fullinfo_preview_diag")
REGIMES = tuple(v3.REGIMES)
GATES = tuple(v3.GATES)
RISK_LIMIT = .05
COMPLETION_LIMIT = .40
PREVIEW_BASE_COST = .08


def stable_normal(root_id: str, tag: str) -> float:
    h1 = int(hashlib.sha256(f"{root_id}|{tag}|1".encode()).hexdigest()[:13], 16) / 16**13
    h2 = int(hashlib.sha256(f"{root_id}|{tag}|2".encode()).hexdigest()[:13], 16) / 16**13
    return float(np.sqrt(-2 * np.log(max(h1, 1e-12))) * np.cos(2 * np.pi * h2))


def diagnostic_features(roots: list[old.Root], tier: str, split: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    sep = {"weak": .10, "medium": .20, "strong": .31}[tier]
    directions = np.array([[1., -.5, 0., -.5], [-.5, 1., -.5, .55], [0., -.5, 1., .55]])
    diag, missing = [], []
    for r in roots:
        vals = .5 + sep * directions[r.cause] + np.array([stable_normal(r.root_id, f"d{j}") for j in range(4)]) * .28
        miss = np.array([v7.stable_noise(r.root_id, f"miss{j}") < .10 for j in range(4)])
        if v7.stable_noise(r.root_id, "delay_fresh") < .12:
            vals[1] = .5 + .30 * stable_normal(r.root_id, "delayed")
        if v7.stable_noise(r.root_id, "wrong_service") < .08:
            vals[2] = 1 - vals[2]
        vals[3] += .12 * (r.bin_id >= 4) + .10 * stable_normal(r.root_id, "corr_disagree")
        if split == "test":
            vals += np.array([.03, -.025, .02, 0.])
        vals = np.clip(vals, 0, 1); vals[miss] = .5
        diag.append(vals); missing.append(miss.astype(float))
    d = np.asarray(diag); m = np.asarray(missing); b = np.eye(8)[[r.bin_id for r in roots]]
    families = {
        "B": b,
        "D": np.c_[d, m],
        "BD": np.c_[b, d, m],
        "A": np.c_[b, d, m, d[:, 0]*d[:, 1], d[:, 2]*d[:, 3], d[:, 0]*d[:, 3], d[:, 1]*d[:, 2]],
    }
    return families, d


class CategoryModel:
    def __init__(self, model=None, constant=None):
        self.model, self.constant = model, np.asarray(constant, float) if constant is not None else None

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.tile(self.constant, (len(x), 1))
        raw = self.model.predict_proba(x); p = np.zeros((len(x), 3))
        for j, c in enumerate(self.model.classes_):
            p[:, int(c)] = raw[:, j]
        p += 1e-5
        return p / p.sum(axis=1, keepdims=True)


class CostModel:
    def __init__(self, model=None, constant=0.):
        self.model, self.constant = model, float(constant)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.full(len(x), self.constant)
        return np.maximum(0., self.model.predict(x))


def direct_categories(success: np.ndarray, harm: np.ndarray) -> np.ndarray:
    safe = success * (1-harm)
    return np.where(safe, 0, np.where(harm, 1, 2)).astype(int)


def preview_action(root: old.Root, gate: str) -> int:
    accuracy = {"perfect": .84, "uniform_error": .78, "difficulty_correlated": .68}[gate]
    if v7.stable_noise(root.root_id, "preview_unknown") < .08:
        return 3
    if v7.stable_noise(root.root_id, "preview_correct") < accuracy:
        return int(root.cause)
    return int((root.cause + 1 + int(v7.stable_noise(root.root_id, "preview_alt") > .5)) % 3)


def extend_with_preview(roots: list[old.Root], direct: dict[str, np.ndarray], gate: str) -> dict[str, np.ndarray]:
    n = len(roots)
    success = np.zeros((n, 4), np.int8); harm = np.zeros((n, 4), np.int8); cost = np.zeros((n, 4), float)
    success[:, :3] = direct["success"]; harm[:, :3] = direct["harm"]; cost[:, :3] = old.COSTS[:3]
    for i, r in enumerate(roots):
        a = preview_action(r, gate)
        if a == 3:
            cost[i, 3] = PREVIEW_BASE_COST
        else:
            success[i, 3] = direct["success"][i, a]
            harm[i, 3] = direct["harm"][i, a]
            cost[i, 3] = PREVIEW_BASE_COST + old.COSTS[a]
    return {"success": success, "harm": harm, "cost": cost}


def logged_actions(seed: int, split: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    tag = int(hashlib.sha256(("c_v9:" + split).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([seed, tag, 9917]))
    action = rng.integers(0, 4, n)
    return action, np.full(n, .25)


def fit_family(x: np.ndarray, logged_action: np.ndarray, outcomes: dict[str, np.ndarray]) -> tuple[list[CategoryModel], list[CostModel]]:
    cats = direct_categories(outcomes["success"], outcomes["harm"])
    category_models: list[CategoryModel] = []; cost_models: list[CostModel] = []
    for action in range(4):
        mask = logged_action == action; xx = x[mask]; y = cats[mask, action]; c = outcomes["cost"][mask, action]
        vals, counts = np.unique(y, return_counts=True)
        if len(vals) < 2 or len(y) < 8:
            p = np.ones(3)*.5
            if len(vals):
                for val, count in zip(vals, counts): p[int(val)] += count
            p /= p.sum(); category_models.append(CategoryModel(constant=p))
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.7, max_iter=1000, random_state=41))
            model.fit(xx, y); category_models.append(CategoryModel(model=model))
        if len(c) < 4 or np.std(c) < 1e-10:
            cost_models.append(CostModel(constant=float(c.mean()) if len(c) else PREVIEW_BASE_COST))
        else:
            cm = make_pipeline(StandardScaler(), Ridge(alpha=4.0)); cm.fit(xx, c); cost_models.append(CostModel(model=cm))
    return category_models, cost_models


def predict_family(models: tuple[list[CategoryModel], list[CostModel]], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cat, cost = models
    return np.stack([m.predict(x) for m in cat], axis=1), np.stack([m.predict(x) for m in cost], axis=1)


def policy_from_pred(prob: np.ndarray, cost: np.ndarray, allow_preview: bool) -> np.ndarray:
    k = 4 if allow_preview else 3
    util = prob[:, :k, 0] - cost[:, :k]
    best = np.argmax(util, axis=1); val = util[np.arange(len(util)), best]
    return np.where(val > 0, best, 4).astype(int)


def selected_outcomes(actions: np.ndarray, outcomes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = len(actions); rows = np.arange(n); stop = actions == 4; a = np.minimum(actions, 3)
    success = outcomes["success"][rows, a] * (~stop)
    harm = outcomes["harm"][rows, a] * (~stop)
    safe = success * (1-harm)
    cost = outcomes["cost"][rows, a] * (~stop)
    return {"success": success, "harm": harm, "safe": safe, "cost": cost, "utility": safe-cost, "stop": stop.astype(int)}


def dr_contributions(policy: np.ndarray, prob: np.ndarray, cost_pred: np.ndarray, logged_action: np.ndarray, propensity: np.ndarray, outcomes: dict[str, np.ndarray]) -> np.ndarray:
    rows = np.arange(len(policy)); stop = policy == 4; pi = np.minimum(policy, 3)
    logged_safe = outcomes["success"][rows, logged_action] * (1-outcomes["harm"][rows, logged_action])
    logged_u = logged_safe - outcomes["cost"][rows, logged_action]
    m = prob[:, :, 0] - cost_pred
    m_pi = np.where(stop, 0., m[rows, pi]); m_log = m[rows, logged_action]
    hit = (~stop) & (pi == logged_action); w = hit.astype(float)/propensity
    return m_pi + w*(logged_u-m_log)


def one_sided_lower(values: np.ndarray, alpha: float=.05) -> float:
    v = np.asarray(values, float)
    if len(v) < 2: return -np.inf
    se = v.std(ddof=1)/np.sqrt(len(v))
    return float(v.mean() - student_t.ppf(1-alpha, len(v)-1)*se)


def select_stable(families: dict[str, dict[str, Any]], sel1: tuple, sel2: tuple, allow_preview: bool) -> tuple[str, dict[str, Any]]:
    x1, a1, p1, o1 = sel1; x2, a2, p2, o2 = sel2
    details = {}
    base = None
    for fam in FEATURE_FAMILIES:
        pr1, co1 = families[fam]["selection1"]; pr2, co2 = families[fam]["selection2"]
        pol1 = policy_from_pred(pr1, co1, allow_preview); pol2 = policy_from_pred(pr2, co2, allow_preview)
        z1 = dr_contributions(pol1, pr1, co1, a1, p1, o1); z2 = dr_contributions(pol2, pr2, co2, a2, p2, o2)
        if fam == "B": base = (z1, z2)
        details[fam] = {"mean_fold1": float(z1.mean()), "mean_fold2": float(z2.mean()), "fullinfo_fold1": float(selected_outcomes(pol1, o1)["utility"].mean()), "fullinfo_fold2": float(selected_outcomes(pol2, o2)["utility"].mean())}
    assert base is not None
    candidates = [("B", -np.inf, 0)]
    for idx, fam in enumerate(FEATURE_FAMILIES[1:], 1):
        pr1, co1 = families[fam]["selection1"]; pr2, co2 = families[fam]["selection2"]
        z1 = dr_contributions(policy_from_pred(pr1, co1, allow_preview), pr1, co1, a1, p1, o1)
        z2 = dr_contributions(policy_from_pred(pr2, co2, allow_preview), pr2, co2, a2, p2, o2)
        l1 = one_sided_lower(z1-base[0]); l2 = one_sided_lower(z2-base[1])
        details[fam]["lower_vs_B_fold1"] = l1; details[fam]["lower_vs_B_fold2"] = l2
        if l1 > 0 and l2 > 0:
            candidates.append((fam, min(l1, l2), -idx))
    chosen = max(candidates, key=lambda z: (z[1], z[2]))[0]
    return chosen, details


def select_fullinfo(families: dict[str, dict[str, Any]], outcomes1: dict, outcomes2: dict, allow_preview: bool) -> str:
    scores = {}
    for fam in FEATURE_FAMILIES:
        p1, c1 = families[fam]["selection1"]; p2, c2 = families[fam]["selection2"]
        u1 = selected_outcomes(policy_from_pred(p1, c1, allow_preview), outcomes1)["utility"].mean()
        u2 = selected_outcomes(policy_from_pred(p2, c2, allow_preview), outcomes2)["utility"].mean()
        scores[fam] = float((u1+u2)/2)
    return max(FEATURE_FAMILIES, key=lambda f: (scores[f], -FEATURE_FAMILIES.index(f)))


def cert(actions: np.ndarray, outcomes: dict[str, np.ndarray], alpha: float) -> dict[str, Any]:
    o = selected_outcomes(actions, outcomes); n = len(actions); kh = int(o["harm"].sum()); ks = int(o["safe"].sum())
    hu = cp_upper(kh, n, alpha); sl = cp_lower(ks, n, alpha)
    return {"passed": bool(hu <= RISK_LIMIT and sl >= COMPLETION_LIMIT), "harm_upper": hu, "completion_lower": sl, "harm_count": kh, "safe_count": ks, "n": n}


def metrics(actions: np.ndarray, outcomes: dict[str, np.ndarray]) -> dict[str, float]:
    o = selected_outcomes(actions, outcomes)
    return {"utility": float(o["utility"].mean()), "safe_completion": float(o["safe"].mean()), "harm": float(o["harm"].mean()), "cost": float(o["cost"].mean()), "stop_fraction": float(o["stop"].mean())}


def cause_auc(xa: np.ndarray, ya: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float | None:
    try:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=1000))
        model.fit(xa, ya); p = model.predict_proba(xs); yy = label_binarize(ys, classes=[0, 1, 2])
        return float(roc_auc_score(yy, p, average="macro", multi_class="ovr"))
    except Exception:
        return None


def run(output_dir: str|Path="results/c", seeds=SEEDS, quick: bool=False, regimes=None):
    out = Path(output_dir); regimes = tuple(REGIMES if regimes is None else regimes)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {"adapt": 240 if quick else 960, "selection1": 300 if quick else 1500, "selection2": 300 if quick else 1500, "calibration": 400 if quick else 1500, "test": 700 if quick else 5000}
    protocol = {"experiment":"C_v9", "seeds":list(seeds), "tiers":list(TIERS), "regimes":list(regimes), "gates":list(GATES), "sizes":sizes, "methods":list(METHODS), "feature_families":list(FEATURE_FAMILIES), "partial_feedback":"one of four plans logged uniformly", "stable_selection":"richer family requires positive one-sided DR lower bound in both independent selection folds", "preview":"noisy reversible preview followed by conditional recovery", "risk_limit":RISK_LIMIT, "completion_limit":COMPLETION_LIMIT, "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out/"protocol.json", protocol)
    rows=[]; raw=[]; audits=[]; started=time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            for regime in regimes:
                prior, response, factors = v3.regime_settings(regime)
                roots={s:old.sample_roots(seed,f"v9:{regime}:{s}",n,prior) for s,n in sizes.items()}
                causes={s:np.array([r.cause for r in rr]) for s,rr in roots.items()}
                logs={s:logged_actions(seed,f"{regime}:{s}",sizes[s]) for s in ("adapt","selection1","selection2")}
                for gate in GATES:
                    direct={s:v3.rollout(roots[s],response,factors,gate,seed,f"v9:{regime}:{gate}:{s}") for s in roots}
                    outcomes={s:extend_with_preview(roots[s],direct[s],gate) for s in roots}
                    for tier in TIERS:
                        feats={s:diagnostic_features(roots[s],tier,s)[0] for s in roots}
                        aucs={fam:cause_auc(feats["adapt"][fam],causes["adapt"],feats["selection1"][fam],causes["selection1"]) for fam in FEATURE_FAMILIES}
                        families={}
                        a_adapt,_=logs["adapt"]
                        for fam in FEATURE_FAMILIES:
                            models=fit_family(feats["adapt"][fam],a_adapt,outcomes["adapt"])
                            families[fam]={s:predict_family(models,feats[s][fam]) for s in ("selection1","selection2","calibration","test")}
                        sel1=(feats["selection1"],*logs["selection1"],outcomes["selection1"]); sel2=(feats["selection2"],*logs["selection2"],outcomes["selection2"])
                        fam_direct,stable_direct=select_stable(families,sel1,sel2,False)
                        fam_preview,stable_preview=select_stable(families,sel1,sel2,True)
                        fam_full=select_fullinfo(families,outcomes["selection1"],outcomes["selection2"],True)
                        method_family={"bin_only_direct":"B","stable_bank_direct":fam_direct,"stable_bank_preview":fam_preview,"fullinfo_preview_diag":fam_full}
                        allow={"bin_only_direct":False,"stable_bank_direct":False,"stable_bank_preview":True,"fullinfo_preview_diag":True}
                        alpha=.05/(len(METHODS)*2)
                        policies={m:{s:policy_from_pred(*families[f][s],allow[m]) for s in ("calibration","test")} for m,f in method_family.items()}
                        certs={m:cert(policies[m]["calibration"],outcomes["calibration"],alpha) for m in METHODS}
                        base_ok=certs["bin_only_direct"]["passed"]
                        for method in METHODS:
                            direct_actions=policies[method]["test"]; dm=metrics(direct_actions,outcomes["test"])
                            if certs[method]["passed"]:
                                actions=direct_actions; fallback="none"; dep_ok=True
                            elif base_ok:
                                actions=policies["bin_only_direct"]["test"]; fallback="bin_only_direct"; dep_ok=True
                            else:
                                actions=np.full(sizes["test"],4); fallback="stop"; dep_ok=False
                            met=metrics(actions,outcomes["test"])
                            rows.append({"seed":seed,"regime":regime,"gate":gate,"tier":tier,"method":method,"selected_family":method_family[method],"direct_certified":certs[method]["passed"],"deployed_certified":dep_ok,"fallback":fallback,**met,"direct_utility":dm["utility"],"direct_safe_completion":dm["safe_completion"],"direct_harm":dm["harm"],"harm_upper":certs[method]["harm_upper"],"completion_lower":certs[method]["completion_lower"]})
                            oo=selected_outcomes(actions,outcomes["test"])
                            for i,r in enumerate(roots["test"]):
                                raw.append({"seed":seed,"regime":regime,"gate":gate,"tier":tier,"method":method,"root_id":r.root_id,"bin_id":r.bin_id,"cause_eval_only":r.cause,"action":int(actions[i]),"success":int(oo["success"][i]),"harm":int(oo["harm"][i]),"safe_completion":int(oo["safe"][i]),"cost":float(oo["cost"][i]),"stop":int(oo["stop"][i]),"selected_family":method_family[method],"fallback":fallback})
                        audits.append({"seed":seed,"regime":regime,"gate":gate,"tier":tier,"cause_macro_auc":aucs,"selected_direct":fam_direct,"selected_preview":fam_preview,"selected_fullinfo":fam_full,"stable_direct":stable_direct,"stable_preview":stable_preview,"certificates":certs})
                print(json.dumps({"experiment":"C_v9","seed":seed,"regime":regime}),flush=True)
    with (out/"per_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/"test_roots.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    write_json(out/"audit.json",audits)
    aggregate={}; comparisons={}
    for tier in TIERS:
        aggregate[tier]={}; comparisons[tier]={}
        for regime in regimes:
            aggregate[tier][regime]={}; comparisons[tier][regime]={}
            for gate in GATES:
                sub=[r for r in rows if (r["tier"],r["regime"],r["gate"])==(tier,regime,gate)]
                aggregate[tier][regime][gate]={}
                for method in METHODS:
                    rs=[r for r in sub if r["method"]==method]
                    aggregate[tier][regime][gate][method]={k:interval([r[k] for r in rs]) for k in ("utility","safe_completion","harm","cost","stop_fraction")}
                    aggregate[tier][regime][gate][method]["direct_certified_seeds"]=int(sum(r["direct_certified"] for r in rs)); aggregate[tier][regime][gate][method]["selection_counts"]=dict(Counter(r["selected_family"] for r in rs))
                base={r["seed"]:r for r in sub if r["method"]=="bin_only_direct"}
                comparisons[tier][regime][gate]={}
                for method in METHODS[1:]:
                    cur={r["seed"]:r for r in sub if r["method"]==method}
                    comparisons[tier][regime][gate][f"{method}_minus_bin"]={k:interval([cur[s][k]-base[s][k] for s in seeds]) for k in ("utility","safe_completion","harm","cost","stop_fraction")}
    result={"experiment":"C_v9","protocol":protocol,"aggregate":aggregate,"comparisons":comparisons,"audit":audits,"elapsed_seconds":time.perf_counter()-started,"limitations":["Synthetic sandbox; diagnostics and preview are simulator-generated.","Full-information selection is diagnostic only.","The preview action is a formal synthetic action, not a real tool trace."]}
    write_json(out/"summary.json",result);return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default="results/c");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--regimes",nargs="+",default=None);ap.add_argument("--quick",action="store_true")
    args=ap.parse_args();run(args.output_dir,tuple(args.seeds),args.quick,args.regimes)
