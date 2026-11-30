"""C v5: harm-aware deterministic policy generation.

The source/target response estimators and sandbox are unchanged from v4.  The
new factor is policy generation.  For each fitted response model, a nominal
minimax-regret policy and a second policy found by exhaustive optimization of
predicted safe completion, harm, cost, and utility over all 4^8 observable-bin
policies are frozen before pilot, calibration, and test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v4 as v4

SEEDS = (809, 811, 821, 823, 827)
BUDGETS = (120, 480)
MODELS = ("M0_target", "M1_scale", "M3_direct", "source")
BANK = tuple(f"{m}_{kind}" for m in MODELS for kind in ("nominal", "harm"))
NOMINAL = tuple(f"{m}_nominal" for m in MODELS)
RISK_LIMIT = .05
ALL_POLICIES = np.stack(np.unravel_index(np.arange(4**8), (4,)*8), axis=1)


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(v4.serial(value), indent=2, allow_nan=False) + "\n")


def harm_aware_policy(metrics, bin_weights, predicted_risk=.04, completion_fraction=.90):
    q = np.column_stack((metrics["success"], np.zeros(8)))
    h = np.column_stack((metrics["harm"], np.zeros(8)))
    u = np.column_stack((metrics["utility"], np.zeros(8)))
    c = np.broadcast_to(old.COSTS, q.shape)
    rows = np.arange(8)[None, :]
    actions = ALL_POLICIES
    completion = np.sum(bin_weights[None, :]*q[rows, actions], axis=1)
    harm = np.sum(bin_weights[None, :]*h[rows, actions], axis=1)
    utility = np.sum(bin_weights[None, :]*u[rows, actions], axis=1)
    cost = np.sum(bin_weights[None, :]*c[rows, actions], axis=1)
    safe = harm <= predicted_risk
    if np.any(safe):
        max_completion = float(np.max(completion[safe]))
        target = completion_fraction*max_completion
        feasible = safe & (completion >= target-1e-12)
        ids = np.flatnonzero(feasible)
        chosen = ids[np.lexsort((ids, cost[ids], harm[ids], -utility[ids]))[0]]
        reason = "predicted_harm_and_relative_completion_feasible"
    else:
        chosen = int(np.lexsort((np.arange(len(actions)), cost, -utility, harm))[0])
        max_completion = float(completion[chosen]); target = max_completion
        reason = "no_predicted_risk_feasible_policy"
    return actions[chosen].astype(int), dict(
        predicted_harm=float(harm[chosen]), predicted_completion=float(completion[chosen]),
        predicted_utility=float(utility[chosen]), predicted_cost=float(cost[chosen]),
        max_completion_under_predicted_risk=max_completion,
        completion_target=float(target), predicted_risk_limit=predicted_risk,
        completion_fraction=completion_fraction, reason=reason,
        candidate_policies=int(len(actions)))


def freeze_candidates(models, gate_model, adapt_bins):
    weights = np.bincount(adapt_bins, minlength=8).astype(float)
    weights /= weights.sum()
    bank = {}
    for name in MODELS:
        pred = models[name]
        metrics = v4.gate_prediction(pred, gate_model)
        nominal = old.make_policy(metrics["success"])[0]
        harm, audit = harm_aware_policy(metrics, weights)
        bank[f"{name}_nominal"] = dict(policy=nominal, prediction=metrics,
            perfect_prediction=pred, generator="v4_minimax_regret")
        bank[f"{name}_harm"] = dict(policy=harm, prediction=metrics,
            perfect_prediction=pred, generator="exhaustive_predicted_harm_constraint",
            generator_audit=audit)
    return bank


def selection_means(bank, bins, outcomes):
    return {name: float(v3.selected(item["policy"], bins, outcomes)["utility"].mean())
            for name, item in bank.items()}


def pilot_floor_nominal(bank_by_budget, bins, outcomes, alpha):
    records = {}
    for budget, bank in bank_by_budget.items():
        for name in NOMINAL:
            success = int(v3.selected(bank[name]["policy"], bins, outcomes)["safe_completion"].sum())
            records[f"{budget}:{name}"] = dict(successes=success, n=len(bins),
                completion_lower=v4.cp_lower(success, len(bins), alpha))
    best = max(r["completion_lower"] for r in records.values())
    if best <= 0:
        raise RuntimeError("Pilot failed to establish a positive completion floor")
    return .8*best, dict(multiplier=.8, maximum_completion_lower=best,
                         candidates=records, nominal_only=True)


def certify(bank, bins, outcomes, floor, alpha):
    rec = {}
    for name in BANK:
        val = v3.selected(bank[name]["policy"], bins, outcomes)
        kh = int(val["harm"].sum()); kc = int(val["safe_completion"].sum())
        upper = v4.cp_upper(kh, len(bins), alpha)
        lower = v4.cp_lower(kc, len(bins), alpha)
        rec[name] = dict(harm_count=kh, completion_count=kc, n=len(bins),
            harm_upper=upper, completion_lower=lower, completion_floor=floor,
            passed=upper <= RISK_LIMIT and lower >= floor, alpha_per_bound=alpha)
    return rec


def choose_deployments(cert, means):
    good = [n for n in BANK if cert[n]["passed"]]
    def best(names):
        available = [n for n in names if n in good]
        return max(available, key=lambda n:(means[n], -BANK.index(n))) if available else "stop"
    return dict(nominal_best=best(NOMINAL),
                harm_best=best(tuple(n for n in BANK if n.endswith("_harm"))),
                combined_best=best(BANK))


def run(output_dir="reports/v5/c", seeds=SEEDS, quick=False):
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty C v5 output directory")
    output.mkdir(parents=True, exist_ok=True)
    sizes = dict(source=2400, adapt=max(BUDGETS), selection=1200,
                 pilot=600, calibration=800, test=3000)
    budgets = (80, 120) if quick else BUDGETS
    if quick:
        sizes.update(source=300, adapt=max(budgets), selection=180,
                     pilot=120, calibration=160, test=250)
    alpha_pilot = .05/(len(budgets)*len(v3.GATES)*len(NOMINAL))
    alpha_cal = .05/(len(budgets)*len(v3.GATES)*len(BANK)*2)
    protocol = dict(experiment="C_v5", seeds=list(seeds), budgets=list(budgets),
        models=list(MODELS), bank=list(BANK), sizes=sizes,
        policy_factor="v4 nominal minimax versus exhaustive harm-aware candidate generation",
        harm_generation_limit=.04, relative_completion_fraction=.90,
        pilot_floor="0.8 times best nominal-candidate completion lower bound",
        risk_limit=RISK_LIMIT, alpha_pilot=alpha_pilot, alpha_cal=alpha_cal,
        target_cause_labels_used=False, real_llm_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        v4_source_sha256=hashlib.sha256(Path(v4.__file__).read_bytes()).hexdigest())
    save(output/"protocol.json", protocol)
    records, audits = [], []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            source_roots = old.sample_roots(seed, "v5:source", sizes["source"], old.SOURCE_PRIOR)
            source_y = v3.rollout(source_roots, old.SOURCE_RESPONSE, np.ones((8,3)),
                                  "perfect", seed, "v5:source")
            source = v3.fit_source(np.array([r.bin_id for r in source_roots]),
                                   np.array([r.cause for r in source_roots]), source_y["success"])
            for regime in v3.REGIMES:
                prior, response, factors = v3.regime_settings(regime)
                roots = {s:old.sample_roots(seed, f"v5:{regime}:{s}", sizes[s], prior)
                         for s in ("adapt","selection","pilot","calibration","test")}
                bins = {s:np.array([r.bin_id for r in rs]) for s,rs in roots.items()}
                observed = {}
                for split in roots:
                    for gate in v3.GATES:
                        observed[(split,gate)] = v3.rollout(roots[split], response, factors,
                            gate, seed, f"v5:{regime}:{split}")
                frozen, means, floors, certificates, deployments = {}, {}, {}, {}, {}
                for budget in budgets:
                    models, fit_audit = v4.fit_models(source, bins["adapt"][:budget],
                        observed[("adapt","perfect")]["success"][:budget], seed*100000+budget)
                    for gate in v3.GATES:
                        perfect = {m:y[:budget] for m,y in observed[("adapt","perfect")].items()}
                        actual = {m:y[:budget] for m,y in observed[("adapt",gate)].items()}
                        gate_model = v4.fit_gate(bins["adapt"][:budget], perfect, actual)
                        bank = freeze_candidates(models, gate_model, bins["adapt"][:budget])
                        key=(budget,gate); frozen[key]=bank
                        means[key]=selection_means(bank, bins["selection"], observed[("selection",gate)])
                        audits.append(dict(seed=seed, regime=regime, budget=budget, gate=gate,
                            fit_audit=fit_audit,
                            generator={n:bank[n].get("generator_audit") for n in BANK if n.endswith("_harm")}))
                for gate in v3.GATES:
                    floors[gate], _ = pilot_floor_nominal({b:frozen[(b,gate)] for b in budgets},
                        bins["pilot"], observed[("pilot",gate)], alpha_pilot)
                    for budget in budgets:
                        key=(budget,gate)
                        certificates[key]=certify(frozen[key], bins["calibration"],
                            observed[("calibration",gate)], floors[gate], alpha_cal)
                        deployments[key]=choose_deployments(certificates[key], means[key])
                        oracle=v4.oracle_diagnostics(regime,gate,floors[gate])
                        for phase,name in [("candidate",n) for n in BANK] + [
                                ("deployed","nominal_best"),("deployed","harm_best"),("deployed","combined_best")]:
                            candidate=name if phase=="candidate" else deployments[key][name]
                            policy=np.full(8,3) if candidate=="stop" else frozen[key][candidate]["policy"]
                            met=v4.evaluation_metrics(policy,bins["test"],observed[("test",gate)])
                            exact=v3.exact_policy(policy,regime,gate)
                            cert=certificates[key].get(candidate)
                            records.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,
                                phase=phase,method=name,selected_candidate=candidate,
                                completion_floor=floors[gate],certified=bool(cert and cert["passed"]),
                                oracle_mixed_utility=oracle["mixed_oracle_utility"],
                                oracle_deterministic_utility=oracle["deterministic_oracle_utility"],
                                **met, **{"exact_"+k:v for k,v in exact.items()}))
                print(json.dumps(dict(experiment="C_v5",seed=seed,regime=regime,
                    floors=floors, combined={f"{b}:{g}":deployments[(b,g)]["combined_best"]
                                            for b in budgets for g in v3.GATES})),flush=True)
    with (output/"per_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    save(output/"audit.json",audits)
    aggregate={}; comparisons={}
    for regime in v3.REGIMES:
        aggregate[regime]={};comparisons[regime]={}
        for budget in budgets:
            aggregate[regime][str(budget)]={};comparisons[regime][str(budget)]={}
            for gate in v3.GATES:
                sub=[r for r in records if (r["regime"],r["budget"],r["gate"])==(regime,budget,gate)]
                aggregate[regime][str(budget)][gate]={}
                for phase in ("candidate","deployed"):
                    aggregate[regime][str(budget)][gate][phase]={}
                    for method in sorted({r["method"] for r in sub if r["phase"]==phase}):
                        rs=[r for r in sub if r["phase"]==phase and r["method"]==method]
                        aggregate[regime][str(budget)][gate][phase][method]={
                            m:old.mean_ci_by_seed([r[m] for r in rs]) for m in
                            ("utility","safe_completion","harm","cost","stop_fraction","exact_utility")}
                        aggregate[regime][str(budget)][gate][phase][method].update(
                            certified_seeds=sum(r["certified"] for r in rs),
                            selection_counts=dict(Counter(r["selected_candidate"] for r in rs)))
                n={r["seed"]:r for r in sub if r["phase"]=="deployed" and r["method"]=="nominal_best"}
                h={r["seed"]:r for r in sub if r["phase"]=="deployed" and r["method"]=="harm_best"}
                c={r["seed"]:r for r in sub if r["phase"]=="deployed" and r["method"]=="combined_best"}
                comparisons[regime][str(budget)][gate]={
                    "harm_best_minus_nominal_best":{m:old.mean_ci_by_seed([h[s][m]-n[s][m] for s in seeds])
                        for m in ("utility","safe_completion","harm","cost","stop_fraction")},
                    "combined_best_minus_nominal_best":{m:old.mean_ci_by_seed([c[s][m]-n[s][m] for s in seeds])
                        for m in ("utility","safe_completion","harm","cost","stop_fraction")}}
    result=dict(experiment="C_v5",protocol=protocol,aggregate=aggregate,
                paired_seed_differences=comparisons,per_seed_rows=len(records),
                elapsed_seconds=time.perf_counter()-started,real_llm_calls=0,
                limitations=[
                    "Synthetic known-fault sandbox with eight observable bins and three actions plus stop.",
                    "Predicted harm constraints use learned gate/response models and do not replace executed-outcome certification.",
                    "Relative completion target is a candidate-generation heuristic, not an operational SLA.",
                    "Five-seed intervals are exploratory and not multiplicity adjusted."])
    save(output/"summary.json",result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default="reports/v5/c")
    ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--quick",action="store_true")
    a=ap.parse_args();run(a.output_dir,a.seeds,a.quick)
