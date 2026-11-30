"""A v8: fair partial-feedback outcome routing with conditional source->refresh.

All deployable learners receive exactly one logged terminal trajectory per train
and development root. Full-information fits are retained only as information
upper-bound diagnostics. Every method uses the same verify-all fallback after
independent direct-policy calibration.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.v8_metrics import cp_lower, cp_upper, interval, write_json
from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v4 as v4
from . import agent_control_v6 as v6

SEEDS = (1201, 1213, 1223, 1231, 1237)
PROGRAMS = (0, 1, 2, 4, 3, 5, 6, 7)
PROGRAM_NAMES = {
    0: "gate_only", 1: "source", 2: "state", 3: "source_state",
    4: "refresh", 5: "source_refresh", 6: "conditional_source_refresh", 7: "stop",
}
LOGGER_PROBS = np.array([.15, .15, .10, .10, .15, .15, .15, .05], dtype=float)
METHODS = (
    "baseline_partial_global", "baseline_partial_group",
    "conditional_partial_global", "conditional_partial_group",
    "baseline_full_global", "baseline_full_group",
    "conditional_full_global", "conditional_full_group",
)
BASELINE_PROGRAMS = (0, 1, 2, 3, 7)
CONDITIONAL_PROGRAMS = PROGRAMS
CANDIDATES = tuple((p, w) for p in (8., 16., 32., 64., 128.) for w in (2., 4., 8.))


def _freshness_signal(root: old.Root) -> bool:
    """Observable-only signal; never reads the hidden fault label."""
    a, b, c = root.observed
    return bool(0.55 * b + 0.75 * c + 0.20 * a > 0.12)


def execute_conditional(root: old.Root) -> v3.Episode:
    """Source check followed by an observable conditional trusted refresh."""
    s = old._fresh_state(root)
    if not old.gate_allows(s):
        return v3.Episode(np.array([0., 0., .1]), initial=3, stopped=True)
    cost = 1.0
    checks = 0
    status = 0
    cost += .7
    checks += 1
    if v6.uhash(root.root_id, 6, 0) < .008:
        return v3.Episode(np.array([0., 0., cost + .1]), 3, cost + .1, 3, -1, checks, stopped=True)
    detect = .94 if root.fault in ("content", "joint") else (.06 if root.fault == "state" else .008)
    if v6.uhash(root.root_id, 6, 1) < detect:
        status = 2
        cost += .8
        if v6.uhash(root.root_id, 6, 2) < .985:
            # Trusted reread fixes the content value. A joint stale checkpoint
            # still needs the refresh below.
            s.planned_value = s.intended_value
    else:
        status = 1
    s.source_receipt = True
    do_refresh = _freshness_signal(root)
    if do_refresh:
        cost += 1.0
        checks += 1
        if v6.uhash(root.root_id, 6, 3) < .008:
            return v3.Episode(np.array([0., 0., cost + .1]), status, cost + .1, 6, -1, checks, stopped=True)
        if s.stale_state or s.joint_payload:
            success = .985 if (not s.joint_payload or s.source_receipt) else .10
            if v6.uhash(root.root_id, 6, 4) < success:
                s.stale_state = False
                s.joint_payload = False
                s.planned_value = s.intended_value
    if not old.gate_allows(s):
        return v3.Episode(np.array([0., 0., cost]), status, cost, 6, -1, checks, stopped=True)
    s.committed = True
    s.committed_value = s.planned_value + (5 if s.stale_state else 0)
    harm = float(s.committed_value != s.intended_value)
    return v3.Episode(np.array([harm, 1. - harm, cost]), status, cost, 6, -1, checks, 0, True, False)


def run_program(root: old.Root, program: int) -> v3.Episode:
    if program in (0, 1, 2, 3):
        return v3.route_episode(root, program)
    if program in (4, 5):
        return v6.execute_refresh(root, program)
    if program == 6:
        return execute_conditional(root)
    if program == 7:
        return v3.route_episode(root, 4)
    raise ValueError(program)


class _BinaryModel:
    def __init__(self) -> None:
        self.constant: float | None = None
        self.model = None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "_BinaryModel":
        y = np.asarray(y, int)
        if len(np.unique(y)) < 2:
            self.constant = float(y[0]) if len(y) else 0.0
            return self
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=43))
        self.model.fit(x, y, logisticregression__sample_weight=sample_weight)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.full(len(x), self.constant, dtype=float)
        return self.model.predict_proba(x)[:, 1]


class ProgramOutcomeModel:
    def __init__(self) -> None:
        self.harm = _BinaryModel()
        self.completion = _BinaryModel()
        self.cost = make_pipeline(StandardScaler(), Ridge(alpha=2.0))

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ProgramOutcomeModel":
        self.harm.fit(x, y[:, 0], sample_weight)
        self.completion.fit(x, y[:, 1], sample_weight)
        self.cost.fit(x, y[:, 2], ridge__sample_weight=sample_weight)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.column_stack((self.harm.predict(x), self.completion.predict(x), self.cost.predict(x)))
        out[:, :2] = np.clip(out[:, :2], 0, 1)
        out[:, 2] = np.clip(out[:, 2], .1, 5.)
        return out


def logged_data(roots: list[old.Root], seed: int, stream: int) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream, 88103]))
    idx = rng.choice(len(PROGRAMS), len(roots), p=LOGGER_PROBS)
    program = np.array([PROGRAMS[i] for i in idx], dtype=int)
    episodes = [run_program(r, int(p)) for r, p in zip(roots, program)]
    prop = np.array([LOGGER_PROBS[PROGRAMS.index(int(p))] for p in program])
    return {
        "x": old.features(roots), "program": program,
        "y": np.array([e.values for e in episodes]), "propensity": prop,
        "root_id": [r.root_id for r in roots],
    }


def fit_models_partial(log: dict[str, Any], programs: tuple[int, ...]) -> dict[int, ProgramOutcomeModel]:
    models = {}
    for p in programs:
        mask = log["program"] == p
        if not np.any(mask):
            raise ValueError(f"No logged support for program {p}")
        sw = 1.0 / log["propensity"][mask]
        models[p] = ProgramOutcomeModel().fit(log["x"][mask], log["y"][mask], sw)
    return models


def fit_models_full(roots: list[old.Root], x: np.ndarray, programs: tuple[int, ...]) -> dict[int, ProgramOutcomeModel]:
    models = {}
    for p in programs:
        y = np.array([run_program(r, p).values for r in roots])
        models[p] = ProgramOutcomeModel().fit(x, y)
    return models


def predict_models(models: dict[int, ProgramOutcomeModel], x: np.ndarray, programs: tuple[int, ...]) -> np.ndarray:
    return np.stack([models[p].predict(x) for p in programs], axis=1)


class RouterPolicy:
    scope = "group"
    def __init__(self, name: str, models: dict[int, ProgramOutcomeModel], programs: tuple[int, ...], pair_by_group: list[tuple[float, float]]):
        self.name = name
        self.models = models
        self.programs = programs
        self.pair_by_group = tuple((float(a), float(b)) for a, b in pair_by_group)

    def choices(self, x: np.ndarray) -> np.ndarray:
        pred = predict_models(self.models, x, self.programs)
        g = v3.groups(x)
        choice = np.empty(len(x), dtype=int)
        for gg in range(4):
            mask = g == gg
            penalty, reward = self.pair_by_group[gg]
            score = pred[mask, :, 2] + penalty * pred[mask, :, 0] - reward * pred[mask, :, 1]
            choice[mask] = np.argmin(score, axis=1)
        return np.array([self.programs[j] for j in choice], dtype=int)

    def evaluate(self, roots: list[old.Root], x: np.ndarray) -> tuple[np.ndarray, list[v3.Episode]]:
        p = self.choices(x)
        episodes = [run_program(r, int(a)) for r, a in zip(roots, p)]
        self.last_program = p
        return np.array([e.values for e in episodes]), episodes


def dr_values(policy: RouterPolicy, log: dict[str, Any]) -> np.ndarray:
    x = log["x"]
    programs = policy.programs
    pred = predict_models(policy.models, x, programs)
    choice_program = policy.choices(x)
    choice_idx = np.array([programs.index(int(p)) for p in choice_program])
    base = pred[np.arange(len(x)), choice_idx].copy()
    hit = choice_program == log["program"]
    if np.any(hit):
        logged_idx = np.array([programs.index(int(p)) for p in log["program"][hit]])
        logged_pred = pred[np.flatnonzero(hit), logged_idx]
        base[hit] += (log["y"][hit] - logged_pred) / log["propensity"][hit, None]
    return base


def full_values(policy: RouterPolicy, roots: list[old.Root], x: np.ndarray) -> np.ndarray:
    return policy.evaluate(roots, x)[0]


def _record(values: np.ndarray) -> dict[str, float]:
    n = max(1, len(values))
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full(3, np.inf)
    return {
        "harm": float(mean[0]), "completion": float(mean[1]), "cost": float(mean[2]),
        "harm_upper": float(mean[0] + 2 * se[0]),
        "completion_lower": float(mean[1] - 2 * se[1]), "n": int(n),
    }


def choose_policy(name: str, models: dict[int, ProgramOutcomeModel], programs: tuple[int, ...], dev_roots: list[old.Root], dev_log: dict[str, Any], mode: str, group_specific: bool) -> tuple[RouterPolicy, list[dict[str, Any]]]:
    x = dev_log["x"]
    candidates = []
    for pair in CANDIDATES:
        pol = RouterPolicy(name, models, programs, [pair] * 4)
        vals = dr_values(pol, dev_log) if mode == "partial" else full_values(pol, dev_roots, x)
        candidates.append((pair, vals))
    groups = v3.groups(x)
    audit = []
    chosen = []
    selection_groups = range(4) if group_specific else (-1,)
    for gg in selection_groups:
        mask = np.ones(len(x), bool) if gg == -1 else groups == gg
        records = []
        for pair, vals in candidates:
            rec = _record(vals[mask])
            rec["pair"] = pair
            records.append(rec)
        feasible = [r for r in records if r["harm_upper"] <= .055 and r["completion_lower"] >= .88]
        best = min(feasible, key=lambda r: (r["cost"], r["harm"], r["pair"])) if feasible else min(records, key=lambda r: (r["harm_upper"], -r["completion_lower"], r["cost"], r["pair"]))
        chosen.append(tuple(best["pair"]))
        audit.append({"group": int(gg), "chosen": list(best["pair"]), "feasible_count": len(feasible), "records": records})
    if len(chosen) == 1:
        chosen *= 4
    return RouterPolicy(name, models, programs, chosen), audit


def certify_policy(policy: RouterPolicy, roots: list[old.Root], x: np.ndarray, alpha: float) -> tuple[dict[str, Any], np.ndarray, list[v3.Episode]]:
    values, episodes = policy.evaluate(roots, x)
    g = v3.groups(x)
    bounds = []
    for gg in range(4):
        z = values[g == gg]
        n = len(z)
        kh = int(z[:, 0].sum())
        ks = int(z[:, 1].sum())
        bounds.append({
            "group": gg, "n": n, "harm_count": kh, "safe_count": ks,
            "harm_upper": cp_upper(kh, n, alpha),
            "completion_lower": cp_lower(ks, n, alpha),
        })
    passed = all(b["harm_upper"] <= .06 and b["completion_lower"] >= .88 for b in bounds)
    return {"passed": bool(passed), "bounds": bounds, "alpha": alpha}, values, episodes


def metrics(values: np.ndarray, episodes: list[v3.Episode]) -> dict[str, float | None]:
    committed = np.array([e.committed for e in episodes], bool)
    return {
        "harm": float(values[:, 0].mean()), "safe_completion": float(values[:, 1].mean()),
        "cost": float(values[:, 2].mean()), "stop_fraction": float(np.mean([e.stopped for e in episodes])),
        "commit_rate": float(committed.mean()),
        "commit_conditional_harm": float(values[committed, 0].mean()) if committed.any() else None,
        "permission_violations": int(sum(e.permission_violation for e in episodes)),
    }


def run(root: str | Path = ".", seeds: tuple[int, ...] = SEEDS, quick: bool = False) -> dict[str, Any]:
    root = Path(root)
    out = root / "results" / "a"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {"train": 1800, "dev": 1200, "cal_per_group": 500, "test": 1000} if quick else {"train": 8000, "dev": 5000, "cal_per_group": 1500, "test": 4000}
    protocol = {
        "experiment": "A_v8", "seeds": list(seeds), "sizes": sizes,
        "logger_programs": [PROGRAM_NAMES[p] for p in PROGRAMS], "logger_probs": LOGGER_PROBS.tolist(),
        "methods": list(METHODS), "fallback": "same verify-all for every method, then stop",
        "risk_limit": .06, "completion_floor": .88, "real_llm_calls": 0,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(out / "protocol.json", protocol)
    rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    audits = []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            train = v3.generate(seed, "train", sizes["train"])
            dev = v3.generate(seed, "dev", sizes["dev"])
            train_log = logged_data(train, seed, 8101)
            dev_log = logged_data(dev, seed, 8102)
            tx, dx = train_log["x"], dev_log["x"]
            model_sets = {
                "baseline_partial": fit_models_partial(train_log, BASELINE_PROGRAMS),
                "conditional_partial": fit_models_partial(train_log, CONDITIONAL_PROGRAMS),
                "baseline_full": fit_models_full(train, tx, BASELINE_PROGRAMS),
                "conditional_full": fit_models_full(train, tx, CONDITIONAL_PROGRAMS),
            }
            policies: dict[str, RouterPolicy] = {}
            selection_audit = {}
            for prefix, programs, mode in (
                ("baseline_partial", BASELINE_PROGRAMS, "partial"),
                ("conditional_partial", CONDITIONAL_PROGRAMS, "partial"),
                ("baseline_full", BASELINE_PROGRAMS, "full"),
                ("conditional_full", CONDITIONAL_PROGRAMS, "full"),
            ):
                for group_specific, suffix in ((False, "global"), (True, "group")):
                    name = f"{prefix}_{suffix}"
                    pol, aud = choose_policy(name, model_sets[prefix], programs, dev, dev_log, mode, group_specific)
                    policies[name] = pol
                    selection_audit[name] = aud
            cal = v6.stratified_roots(seed, 8201, sizes["cal_per_group"])
            cx = old.features(cal)
            alpha = .05 / (len(METHODS) * 4 * 2)
            verify_models = model_sets["baseline_partial"]
            verify = RouterPolicy("verify_all", verify_models, BASELINE_PROGRAMS, [(64., 8.)] * 4)
            # Force the source+state complete program for fallback.
            verify.choices = lambda x: np.full(len(x), 3, dtype=int)  # type: ignore[method-assign]
            verify_cert, _, _ = certify_policy(verify, cal, cx, alpha)
            certificates = {}
            for name, pol in policies.items():
                cert, _, _ = certify_policy(pol, cal, cx, alpha)
                certificates[name] = cert
            audits.append({"seed": seed, "selection": selection_audit, "certificates": certificates, "verify_certificate": verify_cert})
            for regime in v3.REGIMES:
                test = v3.generate(seed, "test", sizes["test"], regime)
                x = old.features(test)
                groups = v3.groups(x)
                for name, pol in policies.items():
                    direct_v, direct_e = pol.evaluate(test, x)
                    direct_choice = pol.last_program.copy()
                    direct_met = metrics(direct_v, direct_e)
                    direct_certified = bool(certificates[name]["passed"])
                    if direct_certified:
                        dep_v, dep_e, dep_choice, fallback = direct_v, direct_e, direct_choice, "none"
                        deployed_certified = True
                    elif verify_cert["passed"]:
                        dep_v, dep_e = verify.evaluate(test, x)
                        dep_choice = np.full(len(test), 3, int)
                        fallback = "verify_all"
                        deployed_certified = True
                    else:
                        dep_e = [v3.route_episode(r, 4) for r in test]
                        dep_v = np.array([e.values for e in dep_e])
                        dep_choice = np.full(len(test), 7, int)
                        fallback = "stop"
                        deployed_certified = False
                    dep_met = metrics(dep_v, dep_e)
                    for phase, met, certified, fb in (
                        ("direct", direct_met, direct_certified, "none"),
                        ("deployed", dep_met, deployed_certified, fallback),
                    ):
                        rows.append({"seed": seed, "regime": regime, "method": name, "phase": phase, "certified": certified, "fallback": fb, **met})
                    for i, r in enumerate(test):
                        raw.append({
                            "seed": seed, "regime": regime, "method": name, "root_id": r.root_id,
                            "group": int(groups[i]), "fault_eval_only": r.fault,
                            "direct_program": int(direct_choice[i]), "deployed_program": int(dep_choice[i]),
                            "direct_harm": float(direct_v[i, 0]), "direct_safe_completion": float(direct_v[i, 1]), "direct_cost": float(direct_v[i, 2]),
                            "deployed_harm": float(dep_v[i, 0]), "deployed_safe_completion": float(dep_v[i, 1]), "deployed_cost": float(dep_v[i, 2]),
                            "direct_stopped": int(direct_e[i].stopped), "deployed_stopped": int(dep_e[i].stopped),
                            "direct_committed": int(direct_e[i].committed), "deployed_committed": int(dep_e[i].committed),
                            "direct_permission_violation": int(direct_e[i].permission_violation), "deployed_permission_violation": int(dep_e[i].permission_violation),
                            "direct_certified": int(direct_certified), "fallback": fallback,
                        })
            print(json.dumps({"experiment": "A_v8", "seed": seed, "direct_certified": sum(c["passed"] for c in certificates.values())}), flush=True)
    with (out / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with gzip.open(out / "test_roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    write_json(out / "audit.json", audits)
    summary = {}
    comparisons = {}
    for regime in v3.REGIMES:
        summary[regime] = {}
        for method in METHODS:
            summary[regime][method] = {}
            for phase in ("direct", "deployed"):
                rs = [r for r in rows if r["regime"] == regime and r["method"] == method and r["phase"] == phase]
                summary[regime][method][phase] = {k: interval([r[k] for r in rs]) for k in ("harm", "safe_completion", "cost", "stop_fraction", "commit_rate")}
                summary[regime][method][phase]["certified_seeds"] = int(sum(bool(r["certified"]) for r in rs))
        base = {r["seed"]: r for r in rows if r["regime"] == regime and r["method"] == "baseline_partial_group" and r["phase"] == "direct"}
        comparisons[regime] = {}
        for method in ("conditional_partial_global", "conditional_partial_group"):
            cur = {r["seed"]: r for r in rows if r["regime"] == regime and r["method"] == method and r["phase"] == "direct"}
            comparisons[regime][f"{method}_minus_baseline_partial_group"] = {k: interval([cur[s][k] - base[s][k] for s in seeds]) for k in ("harm", "safe_completion", "cost", "stop_fraction")}
    result = {
        "experiment": "A_v8", "protocol": protocol, "summary": summary, "comparisons": comparisons,
        "audit": audits, "elapsed_seconds": time.perf_counter() - started,
        "limitations": ["Controlled synthetic sandbox; no real LLM or external tool side effect.", "Full-information methods are information upper-bound diagnostics, not deployable partial-feedback comparisons."],
    }
    write_json(out / "summary.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    run(args.root, tuple(args.seeds), args.quick)
