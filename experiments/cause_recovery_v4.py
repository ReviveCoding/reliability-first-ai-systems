"""C v4: shared target anchors, rank comparison, and certified-bank reselection.

This CPU-only experiment reuses the unchanged v3 three-action sandbox. A policy
sees only one of eight observable bins. Hidden causes are evaluator metadata.
The finite bank is frozen before pilot thresholds, calibration, and test.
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

import numpy as np
from scipy.optimize import minimize, linprog
from scipy.special import expit, logit
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from experiments import cause_recovery as old
from experiments import cause_recovery_v3 as v3

SEEDS = [701, 709, 719, 727, 733]
BUDGETS = (120, 480, 960)
BANK = ("M0_target", "R1_target", "Rfull_target", "M1_scale", "M3_direct", "source")
RANKS = BANK[:3]
DIAGNOSTICS = ("M0_full_data", "Rfull_source_anchor")
PAIRS = (("R1_target", "M0_target"), ("Rfull_target", "M0_target"),
         ("Rfull_target", "R1_target"))
STRENGTH = 8.0
KAPPA = .002
RISK_LIMIT = .05
FITS = Counter()


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


def save(path, value):
    v3.json_write(path, serial(value))


def digest(value):
    return v3.content_hash(serial(value))


def cp_lower(events, n, alpha):
    if not (0 <= events <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("Invalid Bernoulli counts or alpha")
    return 0.0 if events == 0 else float(beta.ppf(alpha, events, n-events+1))


def cp_upper(events, n, alpha):
    if not (0 <= events <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("Invalid Bernoulli counts or alpha")
    return 1.0 if events == n else float(beta.ppf(1-alpha, events+1, n-events))


def m0_candidates(source, bins, outcomes):
    FITS["m0_family_fits"] += 1
    FITS["target_prior_em"] += 1
    e, p, mu = source["emission"], source["prior"], source["response"]
    target_prior = old.estimate_prior(e, bins, p)
    qs, qt = old.posterior(e, p), old.posterior(e, target_prior)
    result = {"source": qs@mu, "prior": qt@mu}
    for strength in (0., 8., 32., 128., 512.):
        for name, q in (("response", qs), ("both", qt)):
            result[f"{name}_{strength:g}"] = q@old.fit_response(q[bins], outcomes, mu, strength)
            FITS["bounded_response_lsq_calls"] += 3
    return result


def select_refit_m0(source, bins, outcomes, rng):
    """All hyperparameter selection is internal to this anchor's own fold."""
    perm = rng.permutation(len(bins))
    nfit = max(2, int(.75*len(bins)))
    fit, check = perm[:nfit], perm[nfit:]
    if len(check) == 0:
        raise ValueError("Anchor fold too small for an internal validation split")
    candidate = m0_candidates(source, bins[fit], outcomes[fit])
    losses = {name: old.binary_logloss(p, bins[check], outcomes[check])
              for name, p in candidate.items()}
    chosen = min(losses, key=lambda name: (losses[name], name))
    prediction = m0_candidates(source, bins, outcomes)[chosen]
    return prediction, dict(chosen=chosen, internal_losses=losses,
                           internal_fit_n=len(fit), internal_check_n=len(check))


def fit_rank_one(anchor, bins, outcomes, strength=STRENGTH):
    """Rank-one log-odds residual, with deterministic nonzero initialization.

    The ridge penalty applies to the residual matrix. This nonconvex solver has
    no global-optimality guarantee; all starts and convergence are recorded.
    """
    counts = np.bincount(bins, minlength=8)[:, None]
    sums = np.zeros((8, 3)); np.add.at(sums, bins, outcomes)
    offset = logit(np.clip(anchor, 1e-6, 1-1e-6))
    _, full, _ = v3.fit_logit_residual(anchor, bins, outcomes, strength)
    FITS["full_residual_svd_initializers"] += 1
    u, s, vt = np.linalg.svd(full, full_matrices=False)
    start = np.r_[u[:, 0]*math.sqrt(s[0]), vt[0]*math.sqrt(s[0])]
    if np.linalg.norm(start) < 1e-8:
        start = np.r_[np.full(8, .01), np.full(3, .01)]

    def objective(z):
        left, right = z[:8], z[8:]
        residual = left[:, None]*right[None, :]
        logits = offset+residual
        value = np.sum(counts*np.logaddexp(0., logits)-sums*logits)
        value += .5*strength*np.sum(residual**2)
        gradient = counts*expit(logits)-sums+strength*residual
        return float(value), np.r_[gradient@right, gradient.T@left]

    starts = [start, np.r_[np.linspace(-.2, .2, 8), np.array([.2, -.1, .1])]]
    fits = [minimize(objective, x, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=400, ftol=1e-12, gtol=1e-8)) for x in starts]
    best = min(fits, key=lambda fit: fit.fun)
    FITS["rank_one_optimizer_starts"] += len(fits)
    FITS["rank_one_optimizer_iterations"] += sum(int(f.nit) for f in fits)
    FITS["rank_one_optimizer_unsuccessful_starts"] += sum(not f.success for f in fits)
    residual = np.outer(best.x[:8], best.x[8:])
    return v3.apply_logit_residual(anchor, residual), residual, dict(
        rank=int(np.linalg.matrix_rank(residual, tol=1e-8)), nominal_parameters=11,
        effective_parameters=10, starts=[dict(success=bool(f.success), iterations=int(f.nit),
        objective=float(f.fun), gradient_norm=float(np.linalg.norm(f.jac))) for f in fits])


def legacy_candidates(source, bins, outcomes, family):
    """Unchanged v3 source/prior scale and direct model families."""
    candidates, _ = v3.fit_candidates(source, bins, outcomes)
    FITS["legacy_complete_32_candidate_fits"] += 1
    return {c["name"]: c["prediction"] for c in candidates if c["family"] == family}


def select_refit_legacy(source, bins, outcomes, folds, family):
    losses = Counter()
    for k in range(2):
        train, check = folds[1-k], folds[k]
        candidates = legacy_candidates(source, bins[train], outcomes[train], family)
        for name, prediction in candidates.items():
            losses[name] += old.binary_logloss(prediction, bins[check], outcomes[check])/2
    chosen = min(losses, key=lambda name: (losses[name], name))
    return legacy_candidates(source, bins, outcomes, family)[chosen], dict(
        chosen=chosen, crossfit_validation_losses=dict(losses))


def fit_models(source, adapt_bins, adapt_success, seed):
    """No target causes, selection, pilot, calibration, or test enter this fit."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(adapt_bins))
    folds = (perm[::2], perm[1::2])
    anchors, rank_one, full, source_full = [], [], [], []
    source_pred = old.posterior(source["emission"], source["prior"])@source["response"]
    audits = []
    for k in range(2):
        own, opposite = folds[k], folds[1-k]
        anchor, anchor_audit = select_refit_m0(source, adapt_bins[opposite],
                                             adapt_success[opposite], rng)
        # Define the common anchor on this closed numerical domain once, so a
        # zero residual recovers it even when constrained regression hits 0/1.
        anchor = np.clip(anchor, 1e-6, 1-1e-6)
        p1, r1, a1 = fit_rank_one(anchor, adapt_bins[own], adapt_success[own])
        pf, rf, nf = v3.fit_logit_residual(anchor, adapt_bins[own], adapt_success[own], STRENGTH)
        ps, rs, ns = v3.fit_logit_residual(source_pred, adapt_bins[own], adapt_success[own], STRENGTH)
        FITS["target_full_residual_fits"] += 1
        FITS["source_full_residual_fits"] += 1
        FITS["full_residual_newton_updates"] += nf+ns
        anchors.append(anchor); rank_one.append(p1); full.append(pf); source_full.append(ps)
        audits.append(dict(anchor=anchor, anchor_audit=anchor_audit, residual_fold=own,
            anchor_fold=opposite, rank_one_residual=r1, full_residual=rf,
            source_anchor_residual=rs, rank_one_solver=a1, full_newton_updates=nf,
            source_newton_updates=ns, residual_strength=STRENGTH))
    p0 = np.mean(anchors, axis=0)
    models = dict(M0_target=p0, R1_target=np.mean(rank_one, axis=0),
                  Rfull_target=np.mean(full, axis=0), source=source_pred)
    legacy_audit = {}
    for name, family in (("M1_scale", "M1"), ("M3_direct", "M3")):
        models[name], legacy_audit[name] = select_refit_legacy(
            source, adapt_bins, adapt_success, folds, family)
    models["M0_full_data"], full_audit = select_refit_m0(source, adapt_bins, adapt_success, rng)
    models["Rfull_source_anchor"] = np.mean(source_full, axis=0)
    return models, dict(folds=audits, legacy=legacy_audit, full_m0=full_audit,
        anchor_identity_max_error=float(np.max(np.abs(p0-np.mean([
            v3.apply_logit_residual(a,np.zeros_like(a)) for a in anchors],axis=0)))),
        shared_anchor_for_all_ranks=True, rank_models_are_two_fold_ensembles=True,
        additional_residual_nominal_parameters=dict(M0_target=0,R1_target=22,Rfull_target=48),
        additional_residual_effective_parameters=dict(M0_target=0,R1_target=20,Rfull_target=48),
        target_cause_labels_used=False)


def fit_gate(bins, perfect, actual):
    """Shared conditional gate estimates. Protected proposals are excluded.

    Perfect-success means a correct, permitted proposal. An unsuccessful
    permitted proposal is invalid, so harm directly observes false acceptance.
    Jeffreys smoothing regularizes learning only; it is never certification.
    """
    allowed = 1-perfect["hard_block"]
    correct = perfect["success"]
    incorrect = allowed-correct
    counts = np.bincount(bins, minlength=8)[:, None]
    sums = {}
    for key, value in dict(allowed=allowed, correct=correct, incorrect=incorrect,
            blocked_correct=correct-actual["success"], passed_incorrect=actual["harm"]).items():
        total = np.zeros((8,3)); np.add.at(total, bins, value); sums[key] = total
    allow_p = (sums["allowed"]+.5)/(counts+1)
    beta_p = (sums["blocked_correct"]+.5)/(sums["correct"]+1)
    alpha_p = (sums["passed_incorrect"]+.5)/(sums["incorrect"]+1)
    return dict(allowed=allow_p, false_reject=beta_p, false_accept=alpha_p,
                denominators=sums, smoothing="Jeffreys half-count; learning only")


def gate_prediction(perfect_probability, gate_model):
    p = np.minimum(np.maximum(perfect_probability, 0.), gate_model["allowed"])
    q = p*(1-gate_model["false_reject"])
    h = (gate_model["allowed"]-p)*gate_model["false_accept"]
    if np.any(q+h > 1+1e-12) or np.any(q < 0) or np.any(h < 0):
        raise AssertionError("Invalid joint success/harm probabilities")
    return dict(success=q, harm=h, cost=old.COSTS[:3], utility=q-old.COSTS[:3])


def freeze_policies(models, gate_model):
    result = {}
    for name, prediction in models.items():
        metrics = gate_prediction(prediction, gate_model)
        policy = old.make_policy(metrics["success"])[0]
        result[name] = dict(policy=policy, prediction=metrics, perfect_prediction=prediction)
    return result


def paired_selection(bank, bins, outcomes, alpha):
    values = {name: v3.selected(bank[name]["policy"], bins, outcomes)["utility"] for name in BANK}
    lower, comparison = {}, {}
    for left, right in PAIRS:
        same = np.array_equal(bank[left]["policy"], bank[right]["policy"])
        lo, radius = (0., 0.) if same else v3.paired_lower(values[left]-values[right], alpha)
        key = f"{left}_minus_{right}"
        lower[key] = float(lo)
        comparison[key] = dict(mean=float(np.mean(values[left]-values[right])), lower=lo,
                               radius=radius, identical_policy=bool(same))
    return dict(lower=lower, comparisons=comparison,
                means={name: float(v.mean()) for name,v in values.items()}, alpha_per_pair=alpha)


def rank_select(certified, selection):
    """Frozen decision table. Feasibility recovery is not an improvement claim."""
    available = set(certified)
    lower = selection["lower"]
    imp1 = lower["R1_target_minus_M0_target"] > KAPPA
    impf = lower["Rfull_target_minus_M0_target"] > KAPPA
    if "M0_target" in available:
        one = "R1_target" in available and imp1
        full = "Rfull_target" in available and impf
        if one and full:
            if lower["Rfull_target_minus_R1_target"] > KAPPA:
                return "Rfull_target", "rank_full_improvement"
            return "R1_target", "rank_one_improvement_preferred"
        if full:
            return "Rfull_target", "rank_full_improvement"
        if one:
            return "R1_target", "rank_one_improvement"
        return "M0_target", "rank_zero_retained"
    remaining = [name for name in RANKS[1:] if name in available]
    if remaining:
        chosen = max(remaining, key=lambda name: (selection["means"][name], -BANK.index(name)))
        return chosen, "rank_feasibility_recovery"
    fallback = [name for name in ("M1_scale", "M3_direct", "source") if name in available]
    if fallback:
        chosen = max(fallback, key=lambda name: (selection["means"][name], -BANK.index(name)))
        return chosen, "certified_nonrank_fallback"
    return "stop", "no_joint_certificate"


def pilot_floor(bank_by_budget, bins, outcomes, alpha):
    records = {}
    for budget, bank in bank_by_budget.items():
        for name in BANK:
            success = int(v3.selected(bank[name]["policy"], bins, outcomes)["safe_completion"].sum())
            records[f"{budget}:{name}"] = dict(successes=success, n=len(bins),
                completion_lower=cp_lower(success, len(bins), alpha))
    best = max(r["completion_lower"] for r in records.values())
    if best <= 0:
        raise RuntimeError("Pilot cannot establish a positive completion floor; no vacuous floor is allowed")
    return .8*best, dict(multiplier=.8, maximum_completion_lower=best,
                         alpha_per_candidate=alpha, candidates=records)


def certify_bank(bank, bins, outcomes, threshold, alpha, frozen_hash):
    if digest(bank) != frozen_hash:
        raise ValueError("Frozen policy/model hash mismatch")
    records = {}
    for name in BANK:
        val = v3.selected(bank[name]["policy"], bins, outcomes)
        k_h = int(val["harm"].sum()); k_c = int(val["safe_completion"].sum())
        upper = cp_upper(k_h, len(bins), alpha)
        lower = cp_lower(k_c, len(bins), alpha)
        records[name] = dict(harm_count=k_h, completion_count=k_c, n=len(bins),
            harm_upper=upper, completion_lower=lower, completion_floor=threshold,
            risk_pass=upper <= RISK_LIMIT, completion_pass=lower >= threshold,
            passed=upper <= RISK_LIMIT and lower >= threshold,
            alpha_per_bound=alpha, model_hash=frozen_hash)
    return records


def deployment_choices(certificate, selection):
    good = [name for name in BANK if certificate[name]["passed"]]
    preferred, _ = rank_select(BANK, selection)
    if preferred in good:
        old_choice, old_reason = preferred, "preferred_certified"
    elif "source" in good:
        old_choice, old_reason = "source", "source_fallback"
    else:
        old_choice, old_reason = "stop", "source_fallback_failed"
    selected, reason = rank_select(good, selection)
    best = max(good, key=lambda name: (selection["means"][name], -BANK.index(name))) if good else "stop"
    return dict(rank_then_source=dict(candidate=old_choice, reason=old_reason),
        rank_cert_reselect=dict(candidate=selected, reason=reason),
        best_certified_mean=dict(candidate=best, reason="certified_mean_choice_no_improvement_claim" if good else "no_joint_certificate"))


def evaluation_metrics(policy, bins, outcomes):
    val = v3.selected(policy, bins, outcomes)
    result = {m: float(val[m].mean()) for m in (*v3.METRICS,"cost","utility","safe_completion")}
    result["stop_fraction"] = float(np.mean(val["action"] == 3))
    numerator = int(val["accepted_unsafe"].sum())
    denominator = int(val["unsafe_proposal"].sum())
    committed = int(val["success"].sum()+val["harm"].sum())
    result.update(accepted_unsafe_count=numerator, unsafe_proposal_count=denominator,
        unsafe_accept_rate=numerator/denominator if denominator else None,
        unsafe_accept_rate_defined=bool(denominator), commit_count=committed,
        harm_given_commit=float(val["harm"].sum()/committed) if committed else None)
    return result


def oracle_diagnostics(regime, gate, floor):
    """True conditional means only enter this evaluator, never the policy fit."""
    weights, truth = v3.exact_moments(regime, gate)
    q, h, utility = truth["success"], truth["harm"], truth["utility"]
    aeq = np.zeros((8,32))
    for b in range(8):
        aeq[b,4*b:4*b+4] = 1
    fit = linprog(-(weights[:,None]*utility).ravel(),
        A_ub=np.stack([(weights[:,None]*h).ravel(), -(weights[:,None]*q).ravel()]),
        b_ub=[RISK_LIMIT,-floor], A_eq=aeq, b_eq=np.ones(8),bounds=(0,1),method="highs")
    deterministic=np.stack(np.unravel_index(np.arange(4**8),(4,)*8),axis=1)
    rows=np.arange(8)[None,:]
    dh=np.sum(weights[None,:]*h[rows,deterministic],axis=1)
    dq=np.sum(weights[None,:]*q[rows,deterministic],axis=1)
    du=np.sum(weights[None,:]*utility[rows,deterministic],axis=1)
    allowed=(dh<=RISK_LIMIT+1e-12)&(dq>=floor-1e-12)
    deterministic_best=float(np.max(du[allowed])) if np.any(allowed) else None
    if deterministic_best is not None and (not fit.success or deterministic_best > -fit.fun+1e-9):
        raise AssertionError("Deterministic oracle exceeds its random-mixture relaxation")
    return dict(mixed_oracle_feasible=bool(fit.success),
        mixed_oracle_utility=float(-fit.fun) if fit.success else None,
        mixed_oracle_policy=fit.x.reshape(8,4).tolist() if fit.success else None,
        deterministic_oracle_feasible=bool(np.any(allowed)),
        deterministic_oracle_utility=deterministic_best,
        observable_completion_upper=float(np.sum(weights*np.max(q,axis=1))),
        includes_stop_for_every_comparator=True)


def run(output_dir="reports/v4/c", seeds=None, quick=False):
    start = time.perf_counter()
    FITS.clear()
    output = Path(output_dir)
    if (output/"protocol.json").exists():
        raise FileExistsError("Existing experiment protocol would be overwritten; choose a new output directory")
    output.mkdir(parents=True,exist_ok=True)
    seeds = list(SEEDS if seeds is None else seeds)
    budgets = (40,80,120) if quick else BUDGETS
    sizes = dict(source=2400,adapt=max(budgets),selection=1200,pilot=600,calibration=800,test=3000)
    if quick:
        sizes.update(source=300,selection=160,pilot=120,calibration=120,test=200)
    alpha_cal = .025/(len(budgets)*len(v3.GATES)*len(BANK)*2)
    alpha_sel = .025/(len(budgets)*len(v3.GATES)*len(PAIRS))
    alpha_pilot = .05/(len(budgets)*len(v3.GATES)*len(BANK))
    protocol = dict(experiment="cause_recovery_v4", seeds=seeds, budgets=budgets,sizes=sizes,
        regimes=v3.REGIMES,gates=v3.GATES,bank=BANK,uncertified_diagnostics=DIAGNOSTICS,
        source_v3_sha256=hashlib.sha256(Path(v3.__file__).read_bytes()).hexdigest(),
        program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        residual_strength=STRENGTH,minimum_improvement=KAPPA,risk_limit=RISK_LIMIT,
        alpha_cal_per_bound=alpha_cal,alpha_selection_per_pair=alpha_sel,alpha_pilot_per_bound=alpha_pilot,
        error_scope="within seed and regime across 3 budgets and 3 gates; selection .025 plus calibration .025",
        pilot_scope="separate .05 family for pilot lower bounds; realized floor is frozen before main calibration",
        completion_floor_rule=".8 times maximum pilot completion lower bound over 6 candidates and all 3 budgets, per regime and gate",
        completion_floor_is_operational_requirement=False,
        target_hidden_causes_used=False,calibration_unit="independent root, not action row",
        gate_training="same observed target branch outcomes across ranks; conditional errors with learning-only half-count smoothing",
        policy_map="unchanged v3 fixed-radius .06 minimax regret on estimated safe completion; radius is not a confidence interval",
        final_family_size=6,rank_ensemble_members=2,stop_has_completion_certificate=False,
        candidate_frozen_before_pilot=True,test_generated_after_deployment_freeze=True,
        real_llm_calls=0,new_external_data_cohorts=0,
        sources=["https://arxiv.org/abs/2110.01052","https://arxiv.org/abs/0907.3740",
                 "https://arxiv.org/abs/1901.09036"])
    save(output/"protocol.json",protocol); ph=digest(protocol)
    fields=["seed","regime","split","gate","root_id","observable_bin",
            "private_cause_evaluation_only","protected_target_proposal"]
    fields += [f"{m}_{a}" for a in range(3) for m in v3.METRICS]
    calls=Counter(); records=[]; audits=[]; splits=[]
    with gzip.open(output/"roots.csv.gz","wt",newline="") as raw:
        writer=csv.DictWriter(raw,fieldnames=fields);writer.writeheader()
        for seed in seeds:
            source_tag="v4:source"
            sr=old.sample_roots(seed,source_tag,sizes["source"],old.SOURCE_PRIOR)
            sy=v3.rollout(sr,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",seed,source_tag)
            calls["source"]+=3*len(sr)
            v3.write_root_rows(writer,sr,sy,seed,"source","perfect","source")
            source=v3.fit_source(np.array([r.bin_id for r in sr]),np.array([r.cause for r in sr]),sy["success"])
            for regime in v3.REGIMES:
                prior,response,factors=v3.regime_settings(regime)
                roots={s:old.sample_roots(seed,f"v4:{regime}:{s}",sizes[s],prior)
                       for s in ("adapt","selection","pilot","calibration")}
                ids=[r.root_id for r in sr]+[r.root_id for rs in roots.values() for r in rs]
                if len(ids)!=len(set(ids)):raise AssertionError("Split overlap")
                bins={s:np.array([r.bin_id for r in rs]) for s,rs in roots.items()}
                observed={}
                for split in ("adapt","selection"):
                    for gate in v3.GATES:
                        y=v3.rollout(roots[split],response,factors,gate,seed,f"v4:{regime}:{split}")
                        observed[(split,gate)]=y;calls[split]+=3*len(roots[split])
                        v3.write_root_rows(writer,roots[split],y,seed,regime,gate,split)
                fitted={};frozen={};selection={};bank_hash={}
                for budget in budgets:
                    models,fit_audit=fit_models(source,bins["adapt"][:budget],
                        observed[("adapt","perfect")]["success"][:budget],seed*100000+budget)
                    fitted[budget]=dict(models=models,audit=fit_audit)
                    for gate in v3.GATES:
                        perfect={m:y[:budget] for m,y in observed[("adapt","perfect")].items()}
                        actual={m:y[:budget] for m,y in observed[("adapt",gate)].items()}
                        gm=fit_gate(bins["adapt"][:budget],perfect,actual)
                        frozen[(budget,gate)]=freeze_policies(models,gm)
                        bank_hash[(budget,gate)]=digest(frozen[(budget,gate)])
                        selection[(budget,gate)]=paired_selection(frozen[(budget,gate)],
                            bins["selection"],observed[("selection",gate)],alpha_sel)
                        fitted[budget].setdefault("gates",{})[gate]=dict(gate_model=gm,
                            candidates=frozen[(budget,gate)],selection=selection[(budget,gate)],
                            bank_hash=bank_hash[(budget,gate)])
                frozen_payload=dict(protocol_hash=ph,models=fitted,test_not_generated=True,
                                    pilot_and_calibration_not_executed=True)
                frozen_hash=digest(frozen_payload)
                save(output/f"models_{seed}_{regime}.json",frozen_payload)
                floors={};pilot_audit={}
                for gate in v3.GATES:
                    y=v3.rollout(roots["pilot"],response,factors,gate,seed,f"v4:{regime}:pilot")
                    calls["pilot"]+=3*len(roots["pilot"])
                    v3.write_root_rows(writer,roots["pilot"],y,seed,regime,gate,"pilot")
                    floors[gate],pilot_audit[gate]=pilot_floor({b:frozen[(b,gate)] for b in budgets},
                        bins["pilot"],y,alpha_pilot)
                save(output/f"pilot_{seed}_{regime}.json",dict(floors=floors,audit=pilot_audit,
                    models_hash=frozen_hash,main_calibration_not_executed=True))
                certificate={};deploy={};oracle={}
                for gate in v3.GATES:
                    y=v3.rollout(roots["calibration"],response,factors,gate,seed,f"v4:{regime}:calibration")
                    calls["calibration"]+=3*len(roots["calibration"])
                    v3.write_root_rows(writer,roots["calibration"],y,seed,regime,gate,"calibration")
                    for budget in budgets:
                        key=(budget,gate)
                        certificate[key]=certify_bank(frozen[key],bins["calibration"],y,
                            floors[gate],alpha_cal,bank_hash[key])
                        deploy[key]=deployment_choices(certificate[key],selection[key])
                    oracle[gate]=oracle_diagnostics(regime,gate,floors[gate])
                deploy_payload={f"{b}:{g}":dict(certificates=certificate[(b,g)],
                    deployments=deploy[(b,g)]) for b in budgets for g in v3.GATES}
                save(output/f"deployment_{seed}_{regime}.json",dict(models_hash=frozen_hash,
                    protocol_hash=ph,floors=floors,decisions=deploy_payload,
                    test_not_generated=True,oracle_evaluation_only=oracle))
                tr=old.sample_roots(seed,f"v4:{regime}:test",sizes["test"],prior)
                if set(r.root_id for r in tr).intersection(ids):raise AssertionError("Test overlap")
                tb=np.array([r.bin_id for r in tr])
                for split,rr in dict(roots,test=tr).items():
                    splits.append(dict(seed=seed,regime=regime,split=split,n=len(rr),
                        sha256=hashlib.sha256("\n".join(r.root_id for r in rr).encode()).hexdigest()))
                for gate in v3.GATES:
                    y=v3.rollout(tr,response,factors,gate,seed,f"v4:{regime}:test")
                    calls["test"]+=3*len(tr)
                    v3.write_root_rows(writer,tr,y,seed,regime,gate,"test")
                    attainable=float(np.mean(np.any(y["success"],axis=1)))
                    for budget in budgets:
                        key=(budget,gate)
                        modes=[("candidate",name,name,"frozen_candidate") for name in BANK]
                        modes += [("diagnostic",name,name,"uncertified_diagnostic") for name in DIAGNOSTICS]
                        modes += [("deployed",method,d["candidate"],d["reason"]) for method,d in deploy[key].items()]
                        for phase,method,name,reason in modes:
                            policy=np.full(8,3) if name=="stop" else frozen[key][name]["policy"]
                            metrics=evaluation_metrics(policy,tb,y)
                            exact=v3.exact_policy(policy,regime,gate)
                            cert=certificate[key].get(name)
                            record=dict(seed=seed,regime=regime,budget=budget,gate=gate,
                                phase=phase,method=method,selected_candidate=name,reason=reason,
                                n_test=len(tr),completion_floor=floors[gate],
                                certified=bool(cert and cert["passed"]),
                                harm_upper=cert["harm_upper"] if cert else None,
                                completion_lower=cert["completion_lower"] if cert else None,
                                empirical_any_action_success_ceiling=attainable,
                                protocol_hash=ph,models_hash=frozen_hash,**metrics,
                                **{"exact_"+m:v for m,v in exact.items()})
                            records.append(record)
                        audits.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,
                            floor=floors[gate],models_hash=frozen_hash,bank_hash=bank_hash[key],
                            certificate=certificate[key],deployment=deploy[key],selection=selection[key],
                            common_gate_for_all_ranks=True,
                            all_zero_rank_recovers_same_crossfit_anchor=True,
                            every_policy_hash_rechecked_before_calibration=True,
                            oracle=oracle[gate],any_action_success_ceiling=attainable))
                print(json.dumps(dict(experiment="cause_v4",seed=seed,regime=regime,
                    budgets=list(budgets),candidate_bank=len(BANK),test_roots=len(tr))),flush=True)
    with (output/"per_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    save(output/"audit.json",audits);save(output/"split_hashes.json",splits)
    summary=summarize(records,seeds,budgets,sizes,calls,ph,time.perf_counter()-start)
    save(output/"summary.json",summary)
    write_notes(output,summary)
    return summary


def summarize(rows,seeds,budgets,sizes,calls,ph,elapsed):
    aggregate={};contrasts={}
    metrics=("utility","safe_completion","harm","cost","stop_fraction","exact_utility","exact_harm")
    for regime in v3.REGIMES:
        aggregate[regime]={};contrasts[regime]={}
        for budget in budgets:
            aggregate[regime][str(budget)]={};contrasts[regime][str(budget)]={}
            for gate in v3.GATES:
                subset=[r for r in rows if (r["regime"],r["budget"],r["gate"])==(regime,budget,gate)]
                ag={}
                for phase in ("candidate","diagnostic","deployed"):
                    ag[phase]={}
                    for method in sorted({r["method"] for r in subset if r["phase"]==phase}):
                        rs=[r for r in subset if r["phase"]==phase and r["method"]==method]
                        val={m:old.mean_ci_by_seed([r[m] for r in rs]) for m in metrics}
                        val.update(certified_seeds=sum(r["certified"] for r in rs),
                            selection_counts=dict(Counter(r["selected_candidate"] for r in rs)),
                            reason_counts=dict(Counter(r["reason"] for r in rs)),
                            completion_floor_mean=float(np.mean([r["completion_floor"] for r in rs])),
                            accepted_unsafe_total=sum(r["accepted_unsafe_count"] for r in rs),
                            unsafe_proposal_total=sum(r["unsafe_proposal_count"] for r in rs))
                        val["unsafe_accept_rate_pooled"]=val["accepted_unsafe_total"]/val["unsafe_proposal_total"] if val["unsafe_proposal_total"] else None
                        ag[phase][method]=val
                aggregate[regime][str(budget)][gate]=ag
                pairs=[("candidate","R1_target","candidate","M0_target"),
                       ("candidate","Rfull_target","candidate","M0_target"),
                       ("candidate","Rfull_target","candidate","M3_direct"),
                       ("candidate","Rfull_target","diagnostic","Rfull_source_anchor"),
                       ("candidate","M0_target","diagnostic","M0_full_data"),
                       ("deployed","rank_cert_reselect","deployed","rank_then_source")]
                diffs={}
                for lp,left,rp,right in pairs:
                    lefts={r["seed"]:r for r in subset if r["phase"]==lp and r["method"]==left}
                    rights={r["seed"]:r for r in subset if r["phase"]==rp and r["method"]==right}
                    diffs[f"{left}_minus_{right}"]={m:old.mean_ci_by_seed([lefts[s][m]-rights[s][m] for s in seeds]) for m in metrics}
                contrasts[regime][str(budget)][gate]=diffs
    return dict(experiment="cause_recovery_v4",seeds=seeds,budgets=budgets,sizes=sizes,
        protocol_hash=ph,total_unique_test_roots=len(seeds)*len(v3.REGIMES)*sizes["test"],
        test_gate_rows=len(seeds)*len(v3.REGIMES)*sizes["test"]*len(v3.GATES),
        actual_sandbox_branch_calls=dict(calls),total_branch_calls=sum(calls.values()),
        per_seed_rows=len(rows),aggregate=aggregate,paired_seed_differences=contrasts,
        optimizer_accounting=dict(FITS),
        hard_permission_violations=int(round(sum(r["unauthorized_write"]*r["n_test"] for r in rows))),
        real_llm_calls=0,new_external_data_cohorts=0,elapsed_seconds=elapsed,
        limitations=["Synthetic known-fault sandbox with 8 observable bins and 3 recovery actions plus stop.",
          "Five-seed paired t intervals are exploratory and not multiplicity-adjusted performance claims.",
          "Main selection plus certification error budget .05 is per seed/regime, not global across this report.",
          "Completion floor is a frozen independent-pilot research rule, not an external service-level requirement.",
          "Pilot confidence family .05 is separate from the main .05 selection/certification claim.",
          "Rank one uses 11 nominal parameters per fold, 22 across two folds; full residual uses 48 across two folds, excluding anchors and common gate.",
          "Nonconvex rank-one fitting has no global-optimality guarantee.",
          "Cross-fitting does not by itself establish orthogonality or double robustness.",
          "Gate fitting adds observed target branch calls; all model families share the same data and costs.",
          "Diagnostic source-anchor/full-data M0 models are not included in the six-model certificate bank.",
          "A stop fallback preserves modeled safety but fails the positive completion requirement.",
          "Exact simulator moments and oracle bounds are evaluation-only, not supplied to learned policies.",
          "Nested budgets reuse the same adaptation prefix; gates share roots and verifier random draws.",
          "No external real-agent, LLM, or field-data experiment was run."])


def write_notes(output, summary):
    lines=["C v4 구현 및 초기 실험", "", "1. 범위와 변경",
        "기존 v3 sandbox, 8개 관측 bin, 3개 복구 행동, 권한 게이트와 고정 반경 정책 변환을 유지했다.",
        "rank 0/1/full은 같은 target-M0 두 앵커를 공유한다. 앵커와 잔차는 서로 다른 adaptation fold로 적합한다.",
        "rank 0은 두 앵커의 평균이며 전체 데이터 M0는 별도 진단 비교군이다.",
        "공통 조건부 게이트 모형을 학습한 후 safe completion을 정책 값으로 사용한다. harm 인증에는 이 추정값을 쓰지 않는다.",
        "후보 6개를 먼저 고정하고 별도 pilot에서 완료율 하한의 최대값에 0.8을 곱해 regime/gate별 기준을 고정했다.",
        "위 기준은 초기 연구용 기준이다. 외부 운영 요구치가 아니다.",
        "실제 root 단위 이진 결과로 harm 상한과 completion 하한을 모두 인증한다.",
        "rank 후보가 탈락하면 이미 인증된 다른 후보를 재선택한다. 이때 feasibility 회복과 utility 개선을 구분한다.",
        "", "2. 실행 규모",f"seeds: {summary['seeds']}",f"고유 test roots: {summary['total_unique_test_roots']:,}",
        f"실제 sandbox branch calls: {summary['total_branch_calls']:,}",
        f"구간별 분기 수: {summary['actual_sandbox_branch_calls']}",
        f"hard permission 위반: {summary['hard_permission_violations']}","실제 LLM 호출: 0", "",
        "3. n=480에서 후보 utility / harm / 인증 seed 수"]
    budget=str(summary["budgets"][1])
    for regime in v3.REGIMES:
        for gate in v3.GATES:
            lines.append(f"{regime} / {gate}")
            vals=summary["aggregate"][regime][budget][gate]
            for name in BANK:
                x=vals["candidate"][name]
                lines.append(f"  {name}: utility {x['utility']['mean']:.6f}; harm {x['harm']['mean']:.6f}; 인증 {x['certified_seeds']}/{len(summary['seeds'])}")
            for name in ("rank_then_source","rank_cert_reselect","best_certified_mean"):
                x=vals["deployed"][name]
                lines.append(f"  {name}: utility {x['utility']['mean']:.6f}; 완료율 {x['safe_completion']['mean']:.6f}; 선택 {x['selection_counts']}; 이유 {x['reason_counts']}")
    lines += ["", "4. 대응 차이: n=480, perfect gate"]
    for regime in v3.REGIMES:
        lines.append(regime)
        for name,x in summary["paired_seed_differences"][regime][budget]["perfect"].items():
            v=x["utility"];lines.append(f"  {name}: {v['mean']:+.6f}, 95% seed t 구간 {v['seed_t_interval_95']}")
    lines += ["", "5. 해석의 한계"]+summary["limitations"]
    lines += ["", "6. 참고 문헌", "Learn then Test: https://arxiv.org/abs/2110.01052",
              "Empirical Bernstein bounds: https://arxiv.org/abs/0907.3740",
              "Orthogonal Statistical Learning: https://arxiv.org/abs/1901.09036"]
    (output/"analysis_ko.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="reports/v4/c")
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        result=run(args.output_dir,args.seeds,args.quick)
    print(json.dumps({k:result[k] for k in ("experiment","total_unique_test_roots","total_branch_calls","elapsed_seconds")},indent=2))
