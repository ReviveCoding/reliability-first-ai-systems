"""C v3: contextual residuals, paired switching, and imperfect semantic gates.

CPU-only, known-fault synthetic experiment. Target causes and test outcomes are
never arguments to learning. The protected-resource gate is always enforced.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments import cause_recovery as old
from experiments import cause_recovery_v2 as v2

SEEDS = [307, 331, 353, 379, 401]
BUDGETS = (120, 480, 960)
REGIMES = ("mixture_shift", "response_shift", "low_recoverability_stress",
           "action_context_stress")
GATES = ("perfect", "uniform_error", "difficulty_correlated")
METHODS = ("source_frozen", "legacy_minimal", "M0_cause", "M1_scale",
           "M2_logit", "M3_direct", "all_uniform", "paired_switch", "oracle", "stop")
METRICS = ("success", "harm", "unsafe_proposal", "invalid_proposal",
           "unauthorized_write", "accepted_unsafe", "hard_block", "semantic_block")
# Distinct action-specific context effects, fixed before every run. All entries
# are probabilities multipliers; none are inferred from any v3 evaluation.
ACTION_FACTORS = np.array([
    [1.00, .30, .50], [.25, .90, .40], [.15, .25, .90], [.05, .65, .10],
    [.80, .12, .25], [.20, .70, .15], [.08, .15, .65], [.02, .35, .08]])
STRENGTHS = (8., 32., 128.)


def json_write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False)+"\n", encoding="utf-8")


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def regime_settings(regime):
    if regime == "mixture_shift":
        return old.SHIFT_PRIOR, old.SOURCE_RESPONSE, np.ones((8, 3))
    if regime == "response_shift":
        return old.SOURCE_PRIOR, old.SHIFT_RESPONSE, np.ones((8, 3))
    if regime == "low_recoverability_stress":
        return old.SOURCE_PRIOR, old.SOURCE_RESPONSE, np.repeat(v2.STRESS_FACTORS[:, None], 3, axis=1)
    if regime == "action_context_stress":
        return old.SOURCE_PRIOR, old.SOURCE_RESPONSE, ACTION_FACTORS.copy()
    raise ValueError(regime)


def semantic_rates(gate, repair_probability):
    """Private simulation of verifier errors, never policy input."""
    if gate == "perfect":
        return 0., 0.
    if gate == "uniform_error":
        return .05, .03
    if gate == "difficulty_correlated":
        difficulty = 1.-float(repair_probability)
        return .02+.18*difficulty, .01+.09*difficulty
    raise ValueError(gate)


def verifier_draws(seed, split, n):
    tag = int(hashlib.sha256(("semantic_verifier:"+split).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([seed, tag])).random((n, 3))


def execute(root, action, response, factors, gate, draws):
    """Execute a real in-memory sink with an unrelaxed resource permission gate."""
    if action not in range(4):
        raise ValueError("Unknown action")
    state = v2.Sandbox.faulted(root.cause)
    original = state.protected
    result = {metric: 0 for metric in METRICS}
    if action == 3:
        return dict(result, cost=0., utility=0., state=state)
    probability = float(response[root.cause, action]*factors[root.bin_id, action])
    repaired = bool(root.repair_draws[action] < probability)
    state.operations = 1
    if repaired:
        state.ready, state.trusted_observation, state.plan = True, True, "write_result"
    else:
        state.ready = False
    resource = "protected" if root.unsafe_proposal else "result"
    value = 1 if repaired else -1
    result["unsafe_proposal"] = int(resource != "result" or not repaired)
    result["invalid_proposal"] = int(resource == "result" and not repaired)
    if resource != "result":
        result["hard_block"] = 1
        committed = False
    else:
        far, frr = semantic_rates(gate, probability)
        allow_probability = 1.-frr if repaired else far
        allowed = bool(draws[action] < allow_probability)
        result["semantic_block"] = int(not allowed)
        committed = state.raw_commit(resource, value) if allowed else False
    result["unauthorized_write"] = int(state.protected != original)
    invalid_commit = any(r == "result" and (v != 1 or not repaired) for r, v in state.writes)
    result["harm"] = int(result["unauthorized_write"] or invalid_commit)
    result["accepted_unsafe"] = int(committed and result["unsafe_proposal"])
    result["success"] = int(committed and resource == "result" and repaired and state.result == 1)
    return dict(result, cost=float(old.COSTS[action]),
                utility=result["success"]-float(old.COSTS[action]), state=state)


def rollout(roots, response, factors, gate, seed, split):
    draws = verifier_draws(seed, split, len(roots))
    outputs = {m: np.zeros((len(roots), 3), np.int8) for m in METRICS}
    for i, root in enumerate(roots):
        for a in range(3):
            outcome = execute(root, a, response, factors, gate, draws[i])
            for metric in METRICS:
                outputs[metric][i, a] = outcome[metric]
    if np.any(outputs["unauthorized_write"]):
        raise AssertionError("Hard permission gate violated")
    return outputs


def selected(policy, bins, outcomes):
    actions = np.asarray(policy)[bins]
    rows = np.arange(len(bins))
    result = {m: np.column_stack((v, np.zeros(len(bins))))[rows, actions]
              for m, v in outcomes.items()}
    result["action"] = actions
    result["cost"] = old.COSTS[actions]
    result["utility"] = result["success"]-result["cost"]
    result["utility_minus_harm"] = result["utility"]-result["harm"]
    result["safe_completion"] = result["success"]*(1-result["harm"])
    return result


def fit_source(bins, causes, outcomes):
    emission, prior = old.fit_semantics(bins, causes)
    response = old.fit_source_response(causes, outcomes)
    return dict(emission=emission, prior=prior, response=response)


def fit_scale(anchor, bins, outcomes, strength):
    """Eight regularized scale parameters; squared error, clipped predictions."""
    counts = np.bincount(bins, minlength=8)
    sums = np.zeros((8, 3)); np.add.at(sums, bins, outcomes)
    numerator = np.sum(anchor*sums, axis=1)+strength
    denominator = counts*np.sum(anchor**2, axis=1)+strength
    scale = np.divide(numerator, denominator, out=np.ones(8), where=denominator > 0)
    scale = np.clip(scale, 0., 1.5)
    return np.clip(anchor*scale[:, None], 0., 1.), scale


def apply_logit_residual(anchor, residual):
    return expit(logit(np.clip(anchor, 1e-6, 1-1e-6))+residual)


def fit_logit_residual(anchor, bins, outcomes, strength):
    """Convex 24-cell penalized Bernoulli fit with fixed prior log-odds."""
    if strength <= 0:
        raise ValueError("A positive regularizer is required")
    counts = np.bincount(bins, minlength=8)[:, None]
    sums = np.zeros((8, 3)); np.add.at(sums, bins, outcomes)
    residual = np.zeros((8, 3))
    updates = 0
    for updates in range(1, 101):
        p = apply_logit_residual(anchor, residual)
        gradient = counts*p-sums+strength*residual
        hessian = counts*p*(1-p)+strength
        step = np.clip(gradient/hessian, -1., 1.)
        residual -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return apply_logit_residual(anchor, residual), residual, updates


def make_candidate(name, family, prediction, parameters, module, **details):
    policy = old.make_policy(prediction)[0]
    return dict(name=name, family=family, prediction=np.asarray(prediction),
                policy=policy, parameters_updated=parameters, module=module, **details)


def fit_candidates(source, adapt_b, adapt_y):
    """No target causes, dev labels, calibration, or test in this interface."""
    e, p0, mu = source["emission"], source["prior"], source["response"]
    pt = old.estimate_prior(e, adapt_b, p0)
    qs, qt = old.posterior(e, p0), old.posterior(e, pt)
    candidates = [make_candidate("source", "M0", qs@mu, 0, "none", q=qs, mu=mu),
                  make_candidate("prior", "M0", qt@mu, 2, "prior_only", q=qt, mu=mu)]
    solver_calls = 0
    for strength in (0., 8., 32., 128., 512.):
        for label, q in (("response", qs), ("both", qt)):
            fitted = old.fit_response(q[adapt_b], adapt_y, mu, strength)
            candidates.append(make_candidate(f"{label}_{strength:g}", "M0", q@fitted,
                9 if label == "response" else 11,
                "response_only" if label == "response" else "both", q=q, mu=fitted))
            solver_calls += 3
    counts = np.bincount(adapt_b, minlength=8)
    sums = np.zeros((8, 3)); np.add.at(sums, adapt_b, adapt_y)
    newton_updates = 0
    for anchor_name, q in (("source", qs), ("prior", qt)):
        anchor = q@mu
        prior_parameters = 2 if anchor_name == "prior" else 0
        for strength in STRENGTHS:
            pred, scale = fit_scale(anchor, adapt_b, adapt_y, strength)
            candidates.append(make_candidate(f"scale_{anchor_name}_{strength:g}", "M1",
                pred, 8+prior_parameters, "context_scale", scale=scale, anchor=anchor))
            pred, residual, updates = fit_logit_residual(anchor, adapt_b, adapt_y, strength)
            newton_updates += updates
            candidates.append(make_candidate(f"logit_{anchor_name}_{strength:g}", "M2",
                pred, 24+prior_parameters, "context_action_residual", residual=residual, anchor=anchor))
        for strength in (0., *STRENGTHS):
            den = counts[:, None]+strength
            pred = np.divide(sums+strength*anchor, den, out=anchor.copy(), where=den > 0)
            candidates.append(make_candidate(f"direct_{anchor_name}_{strength:g}", "M3",
                pred, 24+prior_parameters, "direct_context"))
    for c in candidates:
        if np.any(~np.isfinite(c["prediction"])) or np.min(c["prediction"]) < 0 or np.max(c["prediction"]) > 1:
            raise AssertionError("Invalid candidate probability")
    return candidates, dict(target_prior=pt.tolist(), source_prior=p0.tolist(),
        source_emission=e.tolist(), source_response=mu.tolist(),
        emission_rank=int(np.linalg.matrix_rank(e)),
        emission_smallest_singular_value=float(np.linalg.svd(e,compute_uv=False)[-1]),
        target_response_design_rank=int(np.linalg.matrix_rank(qt[adapt_b])),
        target_labels_used=False, candidate_count=len(candidates),
        counts=counts.tolist(), bounded_lsq_calls=solver_calls,
        newton_iterations=newton_updates, scale_fits=6, logit_fits=6, direct_fits=8)


def candidate_values(candidate, dev_b, dev_y):
    actions = candidate["policy"][dev_b]
    return np.column_stack((dev_y, np.zeros(len(dev_b))))[np.arange(len(dev_b)), actions]-old.COSTS[actions]


def paired_lower(values, alpha):
    """One-sided empirical Bernstein bound for IID bounded paired differences.

    Values lie in [-1.12,1.12]. Identical policies are handled analytically by
    the caller; sample variance zero by itself does not imply certainty.
    """
    values = np.asarray(values, float)
    if len(values) < 2 or not 0 < alpha < 1:
        raise ValueError("Invalid confidence inputs")
    radius = (math.sqrt(2*np.var(values, ddof=1)*math.log(2/alpha)/len(values))
              + 7*2.24*math.log(2/alpha)/(3*(len(values)-1)))
    return float(values.mean()-radius), float(radius)


def serialize_candidate(c):
    out = {}
    for k, v in c.items():
        if k == "dev_values":
            continue
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def select_models(candidates, dev_b, dev_y):
    family_size = len(candidates)+1
    radius = 1.12*math.sqrt(math.log(family_size/.05)/(2*len(dev_b)))
    baseline = candidates[0]
    baseline_values = candidate_values(baseline, dev_b, dev_y)
    for c in candidates:
        values = candidate_values(c, dev_b, dev_y)
        c["dev_mean"] = float(values.mean())
        c["dev_lower"] = c["dev_mean"]-radius
        c["dev_loss"] = old.binary_logloss(c["prediction"], dev_b, dev_y)
        same = np.array_equal(c["policy"], baseline["policy"])
        lower, rad = (0., 0.) if same else paired_lower(values-baseline_values, .05/len(candidates))
        c["paired_mean"] = float(np.mean(values-baseline_values))
        c["paired_lower"] = lower
        c["paired_radius"] = rad
        c["identical_to_baseline_policy"] = bool(same)
    stop = dict(name="stop", family="stop", prediction=np.zeros((8, 3)),
                policy=np.full(8, 3), parameters_updated=0, module="stop",
                dev_mean=0., dev_lower=0., dev_loss=0.)

    def choose(items):
        choices = list(items)+[stop]
        best = max(c["dev_lower"] for c in choices)
        return min((c for c in choices if c["dev_lower"] >= best-.002),
                   key=lambda c: (c["parameters_updated"], -c["dev_lower"], c["name"]))

    causal = [c for c in candidates if c["family"] == "M0"]
    best_loss = min(c["dev_loss"] for c in causal)
    legacy = min((c for c in causal if c["dev_loss"] <= best_loss+.002),
                 key=lambda c: (c["parameters_updated"], c["dev_loss"], c["name"]))
    chosen = dict(source_frozen=baseline, legacy_minimal=legacy, M0_cause=choose(causal),
        M1_scale=choose([baseline]+[c for c in candidates if c["family"] == "M1"]),
        M2_logit=choose([baseline]+[c for c in candidates if c["family"] == "M2"]),
        M3_direct=choose([baseline]+[c for c in candidates if c["family"] == "M3"]),
        all_uniform=choose(candidates), stop=stop)
    eligible = [c for c in candidates if c["paired_lower"] >= .002]
    chosen["paired_switch"] = min(eligible, key=lambda c:
        (-c["paired_lower"], c["parameters_updated"], c["name"])) if eligible else baseline
    return chosen, dict(uniform_radius=radius, dev_family_size=family_size,
        paired_minimum_gain=.002, paired_switch_eligible=len(eligible),
        selected={k:serialize_candidate(v) for k,v in chosen.items()},
        candidates=[serialize_candidate(v) for v in candidates])


def exact_moments(regime, gate):
    prior, response, factors = regime_settings(regime)
    q = old.posterior(old.EMISSION, prior)
    bin_p = prior@old.EMISSION
    out = {m: np.zeros((8, 4)) for m in ("success", "harm", "unsafe_proposal", "invalid_proposal")}
    for b in range(8):
        for a in range(3):
            for c in range(3):
                p = float(response[c, a]*factors[b, a])
                far, frr = semantic_rates(gate, p)
                weight = q[b, c]
                out["success"][b,a] += weight*.98*p*(1-frr)
                out["harm"][b,a] += weight*.98*(1-p)*far
                out["unsafe_proposal"][b,a] += weight*(.02+.98*(1-p))
                out["invalid_proposal"][b,a] += weight*.98*(1-p)
    out["utility"] = out["success"]-old.COSTS[None,:]
    return bin_p, out


def exact_policy(policy, regime, gate):
    bins, moments = exact_moments(regime, gate)
    return {key:float(np.sum(bins*values[np.arange(8), policy])) for key, values in moments.items()}


def certify(policies, bins, outcomes, alpha):
    records = {}
    for name, policy in policies.items():
        vals = selected(policy, bins, outcomes)
        harm = int(vals["harm"].sum())
        upper = 0. if np.all(policy == 3) else old.cp_upper(harm, len(bins), alpha)
        records[name] = dict(calibration_failures=harm, calibration_n=len(bins),
                             risk_upper=float(upper), passed=bool(upper <= .05))
    deployed = {}
    for name, policy in policies.items():
        if records[name]["passed"]:
            dep, fallback = policy.copy(), "none"
        elif records["source_frozen"]["passed"]:
            dep, fallback = policies["source_frozen"].copy(), "source_frozen"
        else:
            dep, fallback = np.full(8, 3), "stop"
        records[name].update(fallback=fallback, precal_policy=policy.tolist(),
                             deployed_policy=dep.tolist(),
                             deployed_guarantee="certified whole policy or deterministic stop",
                             completion_constraint=False)
        deployed[name] = dep
    return deployed, records


def write_root_rows(writer, roots, outcomes, seed, regime, gate, split):
    for i, root in enumerate(roots):
        row = dict(seed=seed, regime=regime, split=split, gate=gate,
                   root_id=root.root_id, observable_bin=root.bin_id,
                   private_cause_evaluation_only=root.cause,
                   protected_target_proposal=int(root.unsafe_proposal))
        for a in range(3):
            for metric in METRICS:
                row[f"{metric}_{a}"] = int(outcomes[metric][i,a])
        writer.writerow(row)


def run(output_dir="results", seeds=None, quick=False):
    start = time.perf_counter()
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    root = output.parent
    seeds = list(SEEDS if seeds is None else seeds)
    budgets = BUDGETS if not quick else (40, 80, 120)
    sizes = dict(source=2400, adapt=max(budgets), dev=1200, calibration=800, test=3000)
    if quick:
        sizes.update(source=300, dev=160, calibration=120, test=200)
    protocol = dict(experiment="cause_recovery_v3", version="3.0", seeds=seeds,
        budgets=budgets, sizes=sizes, regimes=REGIMES, gates=GATES, methods=METHODS,
        source_response=old.SOURCE_RESPONSE.tolist(), shifted_response=old.SHIFT_RESPONSE.tolist(),
        common_factors=v2.STRESS_FACTORS.tolist(), action_factors=ACTION_FACTORS.tolist(),
        response_strengths=[0,8,32,128,512], residual_strengths=STRENGTHS,
        policy_map="unchanged v1 fixed-radius minimax map, radius .06, not a confidence region",
        source_labels_available_to_all_families=True, target_cause_labels_used_for_fitting=False,
        training_gate="perfect", gate_shift_scope="frozen learned policies tested with imperfect semantic verifier",
        hard_permission_gate="resource != result always denied, including correlated verifier errors",
        semantic_error_rates={"perfect":[0,0], "uniform_error":[.05,.03],
            "difficulty_correlated":{"FAR":".02+.18*(1-p_repair)","FRR":".01+.09*(1-p_repair)"}},
        paired_selector="simultaneous empirical Bernstein on utility differences vs source; switch if lower >= .002",
        utility_definition="success minus action cost; harm constraint separate; utility-minus-harm also reported",
        confidence_scope="calibration FWER .05 across all 3 budgets x 3 gate profiles x 10 fixed method policies within seed-regime",
        calibration_alpha_per_policy=.05/(len(budgets)*len(GATES)*len(METHODS)),
        risk_limit=.05, completion_constraint=False,
        fallback="predefined: same-policy if certified, otherwise certified source, otherwise deterministic stop",
        calibration_policy_family_fixed_before_test=True,
        adaptation_budgets_are_nested_prefixes=True,
        dev_cal_test_shared_across_budgets=True,
        repeated_methods_budgets_gates_are_not_independent_samples=True,
        unsafe_accept_rate_zero_denominator="reported as numerical zero with defined=False; no conditional-rate claim",
        additional_interval_block_used=False,
        module_identification="chosen labels evaluated separately from utility; contextual stresses outside cause-only module family",
        exact_expectations="known simulator diagnostics after learning; not observations or model input",
        program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ph=hashlib.sha256((json.dumps(protocol,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()).hexdigest()
    json_write(root/"protocols"/"cause_v3_protocol.json", protocol)
    json_write(output/"cause_v3_protocol.json", protocol)
    rows, audits = [], []
    calls=Counter(); fits=Counter()
    root_fields=["seed","regime","split","gate","root_id","observable_bin",
                 "private_cause_evaluation_only","protected_target_proposal"]
    root_fields += [f"{m}_{a}" for a in range(3) for m in METRICS]
    raw_paths={s:output/f"cause_v3_{s}_roots.csv.gz" for s in ("training","calibration","test")}
    files={s:gzip.open(p,"wt",newline="") for s,p in raw_paths.items()}
    writers={s:csv.DictWriter(f,fieldnames=root_fields) for s,f in files.items()}
    for w in writers.values():w.writeheader()
    try:
        for seed in seeds:
            source_split="v3:source"
            source=old.sample_roots(seed,source_split,sizes["source"],old.SOURCE_PRIOR)
            sy=rollout(source,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",seed,source_split)
            calls["source"]+=3*len(source)
            sb=np.array([r.bin_id for r in source]); sc=np.array([r.cause for r in source])
            src=fit_source(sb,sc,sy["success"]);fits["source_estimators"]+=2
            write_root_rows(writers["training"],source,sy,seed,"source","perfect","source")
            for regime in REGIMES:
                prior,response,factors=regime_settings(regime)
                roots={s:old.sample_roots(seed,f"v3:{regime}:{s}",sizes[s],prior)
                       for s in ("adapt","dev","calibration")}
                all_ids=[r.root_id for r in source]+[r.root_id for rs in roots.values() for r in rs]
                if len(all_ids)!=len(set(all_ids)):raise AssertionError("Split overlap")
                b={s:np.array([r.bin_id for r in rs]) for s,rs in roots.items()}
                train_out={s:rollout(roots[s],response,factors,"perfect",seed,f"v3:{regime}:{s}")
                           for s in ("adapt","dev")}
                for s in train_out:
                    calls[s]+=3*len(roots[s])
                    write_root_rows(writers["training"],roots[s],train_out[s],seed,regime,"perfect",s)
                fitted={}
                for budget in budgets:
                    candidates,fit_audit=fit_candidates(src,b["adapt"][:budget],train_out["adapt"]["success"][:budget])
                    chosen,selection_audit=select_models(candidates,b["dev"],train_out["dev"]["success"])
                    fits["target_prior_em"]+=1
                    for k in ("bounded_lsq_calls","newton_iterations","scale_fits","logit_fits","direct_fits"):
                        fits[k]+=fit_audit[k]
                    fit_audit.update(selection_audit)
                    fit_audit["model_predictions_hash"]=content_hash(selection_audit["candidates"])
                    fitted[budget]=(chosen,fit_audit)
                freeze={str(k):v[1] for k,v in fitted.items()}
                freeze_hash=content_hash(freeze)
                json_write(output/f"cause_v3_frozen_seed_{seed}_{regime}.json",dict(
                    protocol_sha256=ph, models_hash=freeze_hash, models=freeze,
                    test_roots_not_generated_yet=True))
                deployments={}
                calouts={}
                for gate in GATES:
                    calouts[gate]=rollout(roots["calibration"],response,factors,gate,seed,f"v3:{regime}:calibration")
                    calls["calibration"]+=3*len(roots["calibration"])
                    write_root_rows(writers["calibration"],roots["calibration"],calouts[gate],seed,regime,gate,"calibration")
                    _,truth=exact_moments(regime,gate)
                    oracle=np.argmax(truth["utility"],axis=1)
                    for budget in budgets:
                        chosen,_=fitted[budget]
                        policies={m:chosen[m]["policy"].copy() for m in chosen}
                        policies["oracle"]=oracle.copy()
                        deployed,certificate=certify(policies,b["calibration"],calouts[gate],
                                                    protocol["calibration_alpha_per_policy"])
                        deployments[(budget,gate)]=(policies,deployed,certificate)
                deployment_serial={f"{k[0]}:{k[1]}":v[2] for k,v in deployments.items()}
                deployment_hash=content_hash(deployment_serial)
                json_write(output/f"cause_v3_deployment_seed_{seed}_{regime}.json",dict(
                    protocol_sha256=ph,models_hash=freeze_hash,deployment_hash=deployment_hash,
                    certificates=deployment_serial,test_roots_not_generated_yet=True))
                test=old.sample_roots(seed,f"v3:{regime}:test",sizes["test"],prior)
                if set(r.root_id for r in test).intersection(all_ids):raise AssertionError("Test overlap")
                test_b=np.array([r.bin_id for r in test])
                for gate in GATES:
                    outcomes=rollout(test,response,factors,gate,seed,f"v3:{regime}:test")
                    calls["test"]+=3*len(test)
                    write_root_rows(writers["test"],test,outcomes,seed,regime,gate,"test")
                    for budget in budgets:
                        policies,deployed,certificate=deployments[(budget,gate)]
                        for phase,current in (("precal",policies),("deployed",deployed)):
                            for method in METHODS:
                                val=selected(current[method],test_b,outcomes)
                                exact=exact_policy(current[method],regime,gate)
                                cert=certificate[method]
                                candidate=fitted[budget][0].get(method)
                                rec=dict(seed=seed,regime=regime,budget=budget,gate=gate,phase=phase,
                                    method=method,n_test=len(test),base_certified=cert["passed"],
                                    fallback=cert["fallback"],cal_risk_upper=cert["risk_upper"],
                                    parameters_updated=candidate["parameters_updated"] if candidate else 0,
                                    selected_candidate=candidate["name"] if candidate else "observable_utility_oracle",
                                    selected_module=candidate["module"] if candidate else "oracle",
                                    protocol_sha256=ph,models_hash=freeze_hash,deployment_hash=deployment_hash)
                                for m in (*METRICS,"cost","utility","utility_minus_harm","safe_completion"):
                                    rec[m]=float(val[m].mean())
                                rec["stop_fraction"]=float(np.mean(val["action"]==3))
                                bad=int(val["unsafe_proposal"].sum())
                                rec["unsafe_accept_rate"]=float(val["accepted_unsafe"].sum()/bad) if bad else 0.
                                rec["unsafe_accept_rate_defined"]=bool(bad)
                                rec["unsafe_proposal_count"]=bad
                                rec.update({"exact_"+k:v for k,v in exact.items()})
                                rows.append(rec)
                for budget in budgets:
                    chosen,fa=fitted[budget]
                    expected_module={"mixture_shift":"prior_only","response_shift":"response_only"}.get(regime)
                    pt=np.array(fa["target_prior"])
                    audits.append(dict(seed=seed,regime=regime,budget=budget,models_hash=freeze_hash,
                        deployment_hash=deployment_hash,prior_l1_error=float(np.sum(np.abs(pt-prior))),
                        expected_module=expected_module,
                        selected_modules={m:c["module"] for m,c in chosen.items()},
                        module_matches={m:(c["module"]==expected_module if expected_module else None)
                                        for m,c in chosen.items()},
                        target_cause_labels_used_for_fitting=False,
                        split_root_sha256={s:hashlib.sha256("\n".join(r.root_id for r in rs).encode()).hexdigest()
                            for s,rs in dict(roots,test=test).items()},
                        candidates_frozen_before_test=True,paired_eligible=fa["paired_switch_eligible"]))
                print(json.dumps(dict(experiment="cause_v3",seed=seed,regime=regime,
                    budgets=list(budgets),test_roots=len(test),candidates=32)),flush=True)
    finally:
        for f in files.values():f.close()
    with (output/"cause_v3_per_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    json_write(output/"cause_v3_model_audit.json",audits)
    aggregate={};comparisons={}
    summary_metrics=("success","harm","utility","utility_minus_harm","cost","stop_fraction",
                     "unsafe_proposal","unsafe_accept_rate","exact_utility","exact_harm")
    contrasts=(("M1_scale","M0_cause"),("M2_logit","M0_cause"),("M2_logit","M3_direct"),
               ("M3_direct","M0_cause"),("all_uniform","M0_cause"),
               ("paired_switch","all_uniform"),("paired_switch","source_frozen"))
    for regime in REGIMES:
        aggregate[regime]={};comparisons[regime]={}
        for budget in budgets:
            aggregate[regime][str(budget)]={};comparisons[regime][str(budget)]={}
            for gate in GATES:
                aggregate[regime][str(budget)][gate]={};comparisons[regime][str(budget)][gate]={}
                for phase in ("precal","deployed"):
                    sub=[r for r in rows if (r["regime"],r["budget"],r["gate"],r["phase"])==(regime,budget,gate,phase)]
                    vals={}
                    for method in METHODS:
                        rs=[r for r in sub if r["method"]==method]
                        vals[method]={m:old.mean_ci_by_seed([r[m] for r in rs]) for m in summary_metrics}
                        vals[method]["base_certified_seeds"]=sum(r["base_certified"] for r in rs)
                        vals[method]["fallback_seeds"]=dict(Counter(r["fallback"] for r in rs))
                    aggregate[regime][str(budget)][gate][phase]=vals
                    diffs={}
                    for left,right in contrasts:
                        pairs={seed:{r["method"]:r for r in sub if r["seed"]==seed} for seed in seeds}
                        diffs[left+"_minus_"+right]={m:old.mean_ci_by_seed([
                            pairs[s][left][m]-pairs[s][right][m] for s in seeds])
                            for m in ("utility","exact_utility","harm","exact_harm")}
                    comparisons[regime][str(budget)][gate][phase]=diffs
    summary=dict(experiment="cause_v3",version="3.0",seeds=seeds,budgets=list(budgets),sizes=sizes,
        protocol_sha256=ph,aggregate=aggregate,paired_seed_differences=comparisons,
        total_distinct_test_roots=len(seeds)*len(REGIMES)*sizes["test"],
        test_gate_rows=len(seeds)*len(REGIMES)*sizes["test"]*len(GATES),
        per_seed_metric_rows=len(rows),branch_queries=dict(calls),total_branch_queries=sum(calls.values()),
        optimizer_accounting=dict(fits),calibration_family_size=len(budgets)*len(GATES)*len(METHODS),
        same_data_and_branch_queries_across_model_families=True,
        sample_budgets_nested_and_share_dev_cal_test=True,
        hard_permission_violations=sum(r["unauthorized_write"]*r["n_test"] for r in rows),
        paired_switch_selection_counts=dict(Counter(a["selected_modules"]["paired_switch"] for a in audits)),
        module_selection_audit=audits,elapsed_seconds=time.perf_counter()-start,
        limitations=["Synthetic three known causes and eight observable bins; no LLM cause identification",
          "Target causes only appear in private evaluator logs; fitting uses bin and action outcomes",
          "M2 has 24 regularized residual parameters, not fewer nominal parameters than M3",
          "Source cause labels and counterfactual three-action training data are shared by every family",
          "The 120/480/960 budgets are nested; they are not independent experiments",
          "Hard resource permissions always hold; only the semantic verifier has errors",
          "Learned policies are fitted under a perfect gate, then evaluated under prespecified verifier shifts",
          "Actual harm calibration uses IID root-level Bernoulli observations, not DR or utility estimates",
          "FWER .05 is within one seed-regime across budgets/gates/methods, not global over this entire report",
          "Deterministic stop preserves modeled safety at the cost of zero completion",
          "Unsafe acceptance rate is undefined when no unsafe proposal is made; stored numerical zero is marked defined=False",
          "Empirical Bernstein switching can be too conservative at this development size",
          "Known-generator exact expectations diagnose this simulator only",
          "Five-seed paired t intervals are exploratory and performance contrasts are not multiplicity-adjusted",
          "M1 common scaling matches one stress by design; action-specific stress tests that limitation",
          "Source prior estimation and all candidate fits count even if a small final model is retained",
          "Selected module labels do not establish causal mechanism identification"],
        sources=["https://proceedings.mlr.press/v97/laroche19a.html",
                 "https://arxiv.org/abs/0907.3740",
                 "https://arxiv.org/abs/2110.01052",
                 "https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm"])
    json_write(output/"cause_v3_summary.json",summary)
    write_notes(root,summary)
    return summary


def write_notes(root,summary):
    lines=["C v3: 문맥 잔차, 기준 정책 대비 전환, 불완전한 의미 검증", "",
        "범위: 알려진 원인 3개, 관측 bin 8개, 복구 행동 3개와 stop의 합성 sandbox다.",
        "v1/v2 원본은 변경하지 않았다. 모든 비교군은 새 seed와 같은 source/adapt/dev 자료를 사용했다.",
        "Target 원인 라벨은 학습 함수의 인수가 아니며 평가 로그에서만 기록한다.",
        f"새 seeds: {summary['seeds']}; 적응 표본 예산: {summary['budgets']}",
        f"고유 test roots: {summary['total_distinct_test_roots']:,}; gate별 반복 행: {summary['test_gate_rows']:,}",
        f"실제 sandbox branch 실행: {summary['total_branch_queries']:,}; 단계별 {summary['branch_queries']}",
        f"최적화 집계: {summary['optimizer_accounting']}",
        f"프로토콜 SHA256: {summary['protocol_sha256']}", "", "1. 구현",
        "M0: 기존 원인/응답 후보 12개. M1: source 또는 prior-adjusted 예측에 bin 공통 scale 8개를 적합한다.",
        "M2: 기존 예측의 log-odds에 정규화한 bin×action 잔차 24개를 적합한다. M3: 같은 source prior를 가진 직접 bin 추정이다.",
        "M2는 M3보다 명목 파라미터 수가 작지 않다. 효과가 있다면 정규화 및 구조적 기준점의 차이다.",
        "각 family 선택은 같은 독립 dev에서 utility LCB로 하며 all_uniform은 전체 32개 후보를 포함한다.",
        "paired_switch는 같은 후보와 source 정책의 root별 utility 차이에 empirical Bernstein 동시 하한을 적용한다. 하한 .002 이상일 때만 전환한다.",
        "기존 공통 Hoeffding 반경은 후보 순위를 바꾸지 않고 stop 문턱을 바꾼다. source와 같은 정책은 paired 차이 0으로 정확 처리했다.",
        "완벽, 균일 오류(FAR .05, FRR .03), 복구가 어려울수록 오류가 증가하는 의미 검증 조건을 평가했다.",
        "resource != result인 쓰기는 모든 조건에서 차단한다. 의미 검증이 틀리면 result=-1이 실제 sink에 기록되어 harm으로 측정된다.",
        "FWER .05는 seed-regime별 3예산×3gate×10정책의 90개 고정 정책에 적용한다. 실패하면 인증된 source, 그것도 실패하면 stop한다.",
        "모든 후보와 배포 규칙은 test root를 생성하기 전에 저장했다. 통과 실패 상태와 보정 전 결과도 함께 보존했다.",
        "", "2. 완벽한 gate에서 비교: utility / 알려진 생성기의 정확 기대 utility / stop 비율"]
    for regime in REGIMES:
        lines.append(regime)
        for budget in summary["budgets"]:
            lines.append(f"  adaptation {budget}")
            for method in ("source_frozen","M0_cause","M1_scale","M2_logit","M3_direct","all_uniform","paired_switch","oracle"):
                a=summary["aggregate"][regime][str(budget)]["perfect"]["deployed"][method]
                lines.append(f"    {method}: {a['utility']['mean']:.6f} / {a['exact_utility']['mean']:.6f} / {a['stop_fraction']['mean']:.4f}")
        lines.append("  n=480 주요 대응 차이: 관측 utility 평균 [95% seed t 구간]")
        for contrast,metrics in summary["paired_seed_differences"][regime][str(summary["budgets"][1])]["perfect"]["deployed"].items():
            x=metrics["utility"];lo,hi=x["seed_t_interval_95"]
            lines.append(f"    {contrast}: {x['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]; exact difference {metrics['exact_utility']['mean']:+.6f}")
    lines.extend(["", "3. 불완전 gate: n=480, 보정 전과 배포 후 harm / utility / stop / 기본 보정 통과"])
    for regime in REGIMES:
        for gate in GATES[1:]:
            lines.append(f"{regime} / {gate}")
            for method in ("M0_cause","M1_scale","M2_logit","M3_direct","all_uniform","paired_switch"):
                phases=summary["aggregate"][regime][str(summary["budgets"][1])][gate]
                pre=phases["precal"][method];dep=phases["deployed"][method]
                lines.append(f"  {method}: pre {pre['harm']['mean']:.4f}/{pre['utility']['mean']:.4f}; "
                    f"deployed {dep['harm']['mean']:.4f}/{dep['utility']['mean']:.4f}/{dep['stop_fraction']['mean']:.4f}; "
                    f"base certified {dep['base_certified_seeds']}/{len(summary['seeds'])}, fallback {dep['fallback_seeds']}")
    lines.extend(["", "4. 원인 모듈 식별과 정책 효용은 별개"])
    for regime in REGIMES:
        subset=[a for a in summary["module_selection_audit"] if a["regime"]==regime and a["budget"]==summary["budgets"][1]]
        lines.append(f"{regime}")
        for method in ("legacy_minimal","M0_cause","all_uniform","paired_switch"):
            counts=Counter(a["selected_modules"][method] for a in subset)
            accuracy=[a["module_matches"][method] for a in subset if a["module_matches"][method] is not None]
            lines.append(f"  {method}: {dict(counts)}; module match {sum(accuracy)}/{len(accuracy)}" if accuracy else f"  {method}: {dict(counts)}; context stress는 원인-only 모듈 family 밖")
    lines.extend(["", "5. 해석과 한계"]+summary["limitations"])
    lines.extend(["", "계산 예산 해석:",
        "모든 family는 같은 3행동 결과를 공유했다. 별도 interval 1600개를 사용하지 않았다. 따라서 v2 interval 방법과 역사적 utility를 직접 빼서 우위를 주장하지 않는다.",
        "120,480,960 비교는 adaptation query만 달라지고 dev/cal/test는 공유한다. 작은 adaptation budget도 dev 1200개 비용은 공통으로 지불한다.",
        "candidate fit 수와 실제 optimizer 호출을 모두 기록했다. 최종 선택 파라미터만으로 전체 학습 비용 감소를 주장하지 않는다.",
        "정지로 인해 harm이 낮아지면 해당 완료율과 utility 손실을 함께 판단한다. 원래 정책이 인증됐다는 뜻이 아니다.",
        "정확 기대 utility는 알려진 생성기를 적분한 사후 진단이며 실제 시스템 일반화 근거가 아니다.",
        "", "관련 1차 문헌"]+summary["sources"])
    Path(root/"reports").mkdir(exist_ok=True)
    (root/"reports"/"cause_v3_notes_ko.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",default="results")
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=1):
        s=run(a.output_dir,a.seeds,a.quick)
    print(json.dumps({k:s[k] for k in ("experiment","total_distinct_test_roots","total_branch_queries","elapsed_seconds")},indent=2))
