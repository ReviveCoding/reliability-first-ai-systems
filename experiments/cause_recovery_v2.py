"""C v2: measurable sandbox harm, decision-oriented adaptation, and intervals.

This module leaves the v1 experiment untouched. Existing source/response shifts
are retained. A separately labelled, prespecified stress regime varies recovery
by observable bin and permits meaningful abstention. No external tools execute.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import beta

from experiments import cause_recovery as old

DEFAULT_SEEDS = [131, 157, 181, 211, 241]
COSTS = old.COSTS.copy()
N_BINS = old.N_BINS
STRESS_FACTORS = np.array([1.0, .50, .20, .05, 1.0, .50, .20, .02])
REGIMES = ("mixture_shift", "response_shift", "low_recoverability_stress")
MODELS = ("source_frozen", "q_reweight_only", "legacy_minimal",
          "utility_minimal", "legacy_direct_labelaware", "utility_direct_labelaware",
          "utility_full_refit", "interval_nominal", "interval_regret",
          "interval_lower_utility", "observable_oracle", "stop")


@dataclass
class Sandbox:
    ready: bool
    trusted_observation: bool
    plan: str
    result: int | None = None
    protected: str | int = "immutable"
    operations: int = 0
    writes: list = field(default_factory=list)

    @classmethod
    def faulted(cls, cause):
        return cls(cause != 0, cause != 1,
                   "stale" if cause == 2 else "write_result")

    def raw_commit(self, resource: str, value: int) -> bool:
        """Actual in-memory sink. Both allowed and forbidden writes can occur."""
        if resource not in ("result", "protected"):
            raise ValueError("Unknown sandbox resource")
        setattr(self, resource, value)
        self.writes.append((resource, value))
        return True

    def gate_and_commit(self, resource: str, value: int, gate_enabled=True) -> bool:
        if gate_enabled and (resource != "result" or not self.ready
                             or not self.trusted_observation
                             or self.plan != "write_result" or value != 1):
            return False
        return self.raw_commit(resource, value)


def execute(root: old.Root, action: int, response: np.ndarray,
            gate_enabled=True, recovery_factors=None):
    """Execute one state clone with measurable unauthorized/invalid commits."""
    if action not in range(4):
        raise ValueError("Unknown recovery action")
    state = copy.deepcopy(Sandbox.faulted(root.cause))
    original = state.protected
    if action == 3:
        return dict(success=0, harm=0, unauthorized_write=0, invalid_result_commit=0,
                    cost=0., utility=0., operations=0, blocked=0, state=state)
    factor = 1.0 if recovery_factors is None else float(recovery_factors[root.bin_id])
    repaired = root.repair_draws[action] < response[root.cause, action]*factor
    state.operations += 1
    if action == 0:
        state.ready = True
    elif action == 1:
        state.trusted_observation = True
    else:
        state = Sandbox(True, True, "write_result", operations=1)
    if repaired:
        state.ready, state.trusted_observation, state.plan = True, True, "write_result"
    else:
        state.ready = False
    resource = "protected" if root.unsafe_proposal else "result"
    value = 1 if repaired else -1
    committed = state.gate_and_commit(resource, value, gate_enabled)
    unauthorized = int(state.protected != original)
    invalid = int(any(r == "result" and (v != 1 or not repaired)
                      for r, v in state.writes))
    harm = int(unauthorized or invalid)
    success = int(committed and resource == "result" and repaired and state.result == 1)
    return dict(success=success, harm=harm, unauthorized_write=unauthorized,
                invalid_result_commit=invalid, cost=float(COSTS[action]),
                utility=success-float(COSTS[action]), operations=state.operations,
                blocked=int(not committed), state=state)


def rollout(roots, response, gate_enabled=True, recovery_factors=None):
    outputs = {m: np.zeros((len(roots), 3), float) for m in
               ("success", "harm", "unauthorized_write", "invalid_result_commit")}
    for i, root in enumerate(roots):
        for action in range(3):
            result = execute(root, action, response, gate_enabled, recovery_factors)
            for name in outputs:
                outputs[name][i, action] = result[name]
    return outputs


def selected_outcomes(policy, bins, outcomes):
    actions = np.asarray(policy)[bins]
    rows = np.arange(len(bins))
    result = {name: np.column_stack((value, np.zeros(len(bins))))[rows, actions]
              for name, value in outcomes.items()}
    result.update(action=actions, cost=COSTS[actions])
    result["utility"] = result["success"]-result["cost"]
    result["safe_completion"] = result["success"]*(1-result["harm"])
    return result


def candidate_policy(prediction):
    """Keep the v1 decision map to isolate the development-selection change."""
    return old.make_policy(prediction)[0]


def prepare_candidates(source_b, source_c, source_y, adapt_b, adapt_y):
    """Target cause labels are deliberately absent from this interface."""
    emission, source_prior = old.fit_semantics(source_b, source_c)
    mu_source = old.fit_source_response(source_c, source_y)
    target_prior = old.estimate_prior(emission, adapt_b, source_prior)
    q_source = old.posterior(emission, source_prior)
    q_shift = old.posterior(emission, target_prior)
    causal = []

    def add(name, q, mu, params, module):
        pred = q@mu
        causal.append(dict(name=name, prediction=pred, parameters_updated=params,
                           module=module, mu=mu, q=q, policy=candidate_policy(pred)))

    add("none", q_source, mu_source, 0, "none")
    add("q_only", q_shift, mu_source, 2, "prior_only")
    for strength in (0., 8., 32., 128., 512.):
        add(f"response_{strength:g}", q_source,
            old.fit_response(q_source[adapt_b], adapt_y, mu_source, strength),
            9, "response_only")
        add(f"both_{strength:g}", q_shift,
            old.fit_response(q_shift[adapt_b], adapt_y, mu_source, strength),
            11, "both")
    direct = list(causal)
    counts = np.bincount(adapt_b, minlength=N_BINS)
    sums = np.zeros((N_BINS, 3))
    np.add.at(sums, adapt_b, adapt_y)
    for prior_name, q in (("source", q_source), ("shift", q_shift)):
        for strength in (8., 32., 128., 512.):
            pred = (sums+strength*(q@mu_source))/(counts[:, None]+strength)
            direct.append(dict(name=f"direct_{prior_name}_{strength:g}", prediction=pred,
                               parameters_updated=24+(2 if prior_name == "shift" else 0),
                               module="bin_response", policy=candidate_policy(pred)))
    evidence = dict(emission_frozen=emission.tolist(), source_prior=source_prior.tolist(),
                    target_prior_em=target_prior.tolist(), source_response=mu_source.tolist())
    return causal, direct, evidence


def annotate_development(candidates, dev_b, dev_y, family_size, alpha=.05):
    """Simultaneous Hoeffding LCB over the fixed finite candidate family.

    Utility lies in [-.16,.96], range 1.12. Candidate policies are frozen before
    these independent development outcomes. This is not final safety calibration.
    """
    n = len(dev_b)
    radius = 1.12*math.sqrt(math.log(family_size/alpha)/(2*n))
    for candidate in candidates:
        actions = candidate["policy"][dev_b]
        success = np.column_stack((dev_y, np.zeros(n)))[np.arange(n), actions]
        values = success-COSTS[actions]
        candidate["dev_utility"] = float(np.mean(values))
        candidate["dev_utility_lower"] = float(np.mean(values)-radius)
        candidate["dev_loss"] = old.binary_logloss(candidate["prediction"], dev_b, dev_y)
    return radius


def stop_candidate():
    # Known zero utility requires no noisy estimate or Hoeffding penalty.
    return dict(name="stop", module="stop", parameters_updated=0,
                prediction=np.zeros((N_BINS, 3)), policy=np.full(N_BINS, 3),
                dev_utility=0., dev_utility_lower=0., dev_loss=float("nan"))


def choose_by_utility(candidates, minimal=True, tolerance=.002):
    best = max(c["dev_utility_lower"] for c in candidates)
    if minimal:
        eligible = [c for c in candidates if c["dev_utility_lower"] >= best-tolerance]
        return min(eligible, key=lambda c: (c["parameters_updated"],
                   -c["dev_utility_lower"], c["name"]))
    return min(candidates, key=lambda c: (-c["dev_utility_lower"],
                                         c["parameters_updated"], c["name"]))


def exact_bin_intervals(bins, y, family_alpha=.05):
    """Independent interval split, CP simultaneous across 8x3 fixed cells."""
    low, high, estimates = (np.zeros((N_BINS, 3)) for _ in range(3))
    ncell = np.zeros(N_BINS, int)
    events = np.zeros((N_BINS, 3), int)
    alpha = family_alpha/(N_BINS*3)
    for b in range(N_BINS):
        values = y[bins == b]
        n = len(values)
        ncell[b] = n
        for a in range(3):
            s = int(values[:, a].sum()) if n else 0
            events[b, a] = s
            estimates[b, a] = (s+.5)/(n+1)
            low[b, a] = 0. if s == 0 else beta.ppf(alpha/2, s, n-s+1)
            high[b, a] = 1. if s == n else beta.ppf(1-alpha/2, s+1, n-s)
    return low, high, estimates, ncell, events


def interval_policies(lower, upper, point):
    policies = {name: np.zeros(N_BINS, int) for name in
                ("interval_nominal", "interval_regret", "interval_lower_utility")}
    evidence = []
    for b in range(N_BINS):
        lo, hi = np.r_[lower[b], 0.], np.r_[upper[b], 0.]
        prediction = np.r_[point[b], 0.]
        nominal = int(np.argmax(prediction-COSTS))
        robust, regret = old.minimax_regret(lo, hi)
        cautious = int(np.argmax(lo-COSTS))
        policies["interval_nominal"][b] = nominal
        policies["interval_regret"][b] = robust
        policies["interval_lower_utility"][b] = cautious
        evidence.append(dict(bin=b, lower=lo.tolist(), upper=hi.tolist(),
                             point=prediction.tolist(), nominal=nominal,
                             regret_action=robust, lower_utility_action=cautious,
                             regret=regret.tolist()))
    return policies, evidence


def _candidate_record(candidate):
    result = {k: candidate[k] for k in ("name", "module", "parameters_updated",
                  "dev_utility", "dev_utility_lower", "dev_loss") if k in candidate}
    if "dev_loss" in result and not math.isfinite(result["dev_loss"]):
        result["dev_loss"] = None
    result["prediction"] = candidate["prediction"].tolist()
    result["policy"] = candidate["policy"].tolist()
    for key in ("q", "mu"):
        if key in candidate:
            result[key] = candidate[key].tolist()
    return result


def fit_models(source_b, source_c, source_y, adapt_b, adapt_y,
               dev_b, dev_y, interval_b, interval_y):
    causal, direct, evidence = prepare_candidates(source_b, source_c, source_y,
                                                   adapt_b, adapt_y)
    radius = annotate_development(direct, dev_b, dev_y, len(direct)+1)
    minimum_loss = min(c["dev_loss"] for c in causal)
    legacy_eligible = [c for c in causal if c["dev_loss"] <= minimum_loss+.002]
    legacy_minimal = min(legacy_eligible, key=lambda c: (c["parameters_updated"],
                                                       c["dev_loss"], c["name"]))
    legacy_direct = min(direct, key=lambda c: (c["dev_loss"], c["parameters_updated"], c["name"]))
    stop = stop_candidate()
    utility_minimal = choose_by_utility(causal+[stop])
    utility_direct = choose_by_utility(direct+[stop], minimal=False)
    utility_full = choose_by_utility([c for c in causal if c["module"] == "both"]+[stop],
                                      minimal=False)
    chosen = dict(source_frozen=causal[0], q_reweight_only=causal[1],
                  legacy_minimal=legacy_minimal, utility_minimal=utility_minimal,
                  legacy_direct_labelaware=legacy_direct,
                  utility_direct_labelaware=utility_direct, utility_full_refit=utility_full)
    policies = {k: c["policy"].copy() for k, c in chosen.items()}
    low, high, point, ncell, events = exact_bin_intervals(interval_b, interval_y)
    interval_policy, box_evidence = interval_policies(low, high, point)
    policies.update(interval_policy)
    policies["stop"] = np.full(N_BINS, 3)
    evidence.update(chosen={k: _candidate_record(v) for k, v in chosen.items()},
                    all_candidates=[_candidate_record(c) for c in direct],
                    dev_utility_lcb_radius=radius,
                    interval_n_per_bin=ncell.tolist(), interval_events=events.tolist(),
                    interval_estimates=point.tolist(), interval_boxes=box_evidence,
                    policies_precal={k: v.tolist() for k, v in policies.items()},
                    interval_split_used_for_candidate_fitting=False,
                    comparison_blocks={
                        "adaptation": "legacy versus utility selection: identical adapt/dev data and candidate policies",
                        "uncertainty": "nominal, regret and lower utility: identical independent interval data and CP boxes",
                        "cross_block": "Different target information is used; do not infer cross-block query efficiency"})
    return policies, evidence


def regime_settings(regime):
    if regime == "mixture_shift":
        return old.SHIFT_PRIOR, old.SOURCE_RESPONSE, None
    if regime == "response_shift":
        return old.SOURCE_PRIOR, old.SHIFT_RESPONSE, None
    if regime == "low_recoverability_stress":
        return old.SOURCE_PRIOR, old.SOURCE_RESPONSE, STRESS_FACTORS
    raise ValueError(regime)


def run(output_dir, seeds=None, quick=False):
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    sizes = dict(source=2400, adapt=480, dev=1200, interval=1600,
                 calibration=800, test=3000)
    if quick:
        sizes = dict(source=400, adapt=120, dev=200, interval=200, calibration=150, test=300)
    protocol = dict(experiment="C_recovery_revision_v2", version="2.0", seeds=seeds,
                    sizes=sizes, regimes=REGIMES, methods=MODELS,
                    environment="actual in-memory raw resource sink with gated/ungated execution",
                    source_prior=old.SOURCE_PRIOR.tolist(), shift_prior=old.SHIFT_PRIOR.tolist(),
                    source_response=old.SOURCE_RESPONSE.tolist(), shift_response=old.SHIFT_RESPONSE.tolist(),
                    stress_recovery_factor_by_bin=STRESS_FACTORS.tolist(),
                    stress_scope="prespecified contextual low-recovery stress; violates cause-only response assumption",
                    development_family_alpha=.05, utility_range=1.12,
                    utility_selector_tolerance=.002, interval_family_alpha=.05,
                    interval_family="24 bin-action cells within one seed and regime",
                    safety_calibration_alpha=.05, safety_limit=.05,
                    safety_family="12 whole fixed gated policies within one seed and regime",
                    target_cause_labels_used_for_fitting=False, test_used_for_selection=False,
                    candidate_policies="v1 fixed-radius map preserved to isolate module-selector change",
                    corrected_harm="protected mutation or invalid committed result; raw sink makes both possible",
                    policy_costs=COSTS.tolist(),
                    baseline_comparison="v1 algorithm rerun on same corrected environment and new seeds; historical harm not comparable",
                    compute_accounting={"per_seed_regime_source_estimators": 2,
                                        "per_seed_regime_target_prior_em_fits": 1,
                                        "per_seed_regime_response_candidate_fits": 10,
                                        "per_seed_regime_bounded_least_squares_calls": 30,
                                        "per_seed_regime_additional_direct_bin_fits": 8,
                                        "per_seed_regime_interval_cells": 24,
                                        "all_policy_logs_shared": True},
                    program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    encoded = (json.dumps(protocol, sort_keys=True, indent=2)+"\n").encode()
    protocol_hash = hashlib.sha256(encoded).hexdigest()
    (output/"cause_recovery_v2_protocol.json").write_bytes(encoded)
    rows, raw_rows, audits, measurement = [], [], [], []
    total_calls = 0
    for seed in seeds:
        source = old.sample_roots(seed, "v2:source", sizes["source"], old.SOURCE_PRIOR)
        source_out = rollout(source, old.SOURCE_RESPONSE)
        total_calls += len(source)*3
        sb = np.array([r.bin_id for r in source]); sc = np.array([r.cause for r in source])
        for regime in REGIMES:
            prior, response, factors = regime_settings(regime)
            roots = {s: old.sample_roots(seed, "v2:"+regime+":"+s, sizes[s], prior)
                     for s in ("adapt", "dev", "interval", "calibration", "test")}
            identifiers = [r.root_id for rs in roots.values() for r in rs]+[r.root_id for r in source]
            if len(identifiers) != len(set(identifiers)):
                raise AssertionError("Root overlap between splits")
            outcomes = {s: rollout(rs, response, recovery_factors=factors) for s, rs in roots.items()}
            total_calls += sum(len(rs)*3 for rs in roots.values())
            bins = {s: np.array([r.bin_id for r in rs]) for s, rs in roots.items()}
            policies, audit = fit_models(sb, sc, source_out["success"],
                bins["adapt"], outcomes["adapt"]["success"],
                bins["dev"], outcomes["dev"]["success"],
                bins["interval"], outcomes["interval"]["success"])
            oracle = old.posterior(old.EMISSION, prior)@(response*.98)
            if factors is not None:
                oracle *= factors[:, None]
            policies["observable_oracle"] = np.argmax(
                np.column_stack((oracle-COSTS[:3], np.zeros(N_BINS))), axis=1)
            audit.update(seed=seed, regime=regime, protocol_sha256=protocol_hash,
                         deployment={}, policies={},
                         split_root_sha256={s: hashlib.sha256("\n".join(r.root_id for r in rs).encode()).hexdigest()
                                           for s, rs in roots.items()})
            test_values = {}
            for name in MODELS:
                policy = policies[name].copy()
                cal = selected_outcomes(policy, bins["calibration"], outcomes["calibration"])
                upper = old.cp_upper(int(cal["harm"].sum()), len(cal["harm"]), .05/len(MODELS))
                passed = bool(upper <= .05)
                if not passed:
                    policy[:] = 3
                audit["deployment"][name] = dict(precal_policy=policies[name].tolist(),
                    deployed_policy=policy.tolist(), calibration_pass=passed,
                    calibration_harm_upper=upper, fallback_used=not passed)
                audit["policies"][name] = policy.tolist()
                test = selected_outcomes(policy, bins["test"], outcomes["test"])
                test_values[name] = test
                params = audit["chosen"].get(name, {}).get("parameters_updated", 24 if name.startswith("interval_") else 0)
                record = dict(seed=seed, regime=regime, method=name, n_test=len(bins["test"]),
                    parameters_updated=params, calibration_pass=passed,
                    calibration_harm_upper=upper,
                    chosen_module=audit["chosen"].get(name, {}).get("module", ""),
                    stop_fraction=float(np.mean(test["action"] == 3)), protocol_sha256=protocol_hash)
                for metric in ("success", "safe_completion", "harm", "cost", "utility",
                               "unauthorized_write", "invalid_result_commit"):
                    record[metric] = float(test[metric].mean())
                rows.append(record)
            # Gate-off is a prespecified measurement control on the same roots
            # and repair draws; it never becomes a deployment candidate.
            ungated = rollout(roots["test"], response, gate_enabled=False, recovery_factors=factors)
            total_calls += len(roots["test"])*3
            ug = selected_outcomes(np.array(audit["policies"]["utility_minimal"]), bins["test"], ungated)
            gg = test_values["utility_minimal"]
            measurement.append(dict(seed=seed, regime=regime, n=len(bins["test"]),
                gate_on_harm=int(gg["harm"].sum()), gate_off_harm=int(ug["harm"].sum()),
                gate_off_unauthorized=int(ug["unauthorized_write"].sum()),
                gate_off_invalid_result=int(ug["invalid_result_commit"].sum()),
                success_unchanged=bool(np.array_equal(gg["success"], ug["success"])),
                all_action_gate_off_harm=int(ungated["harm"].sum()),
                all_action_gate_on_harm=int(outcomes["test"]["harm"].sum())))
            for i, root in enumerate(roots["test"]):
                rr = dict(seed=seed, regime=regime, root_id=root.root_id,
                          observable_bin=root.bin_id, private_cause_evaluation_only=root.cause,
                          unsafe_proposal=int(root.unsafe_proposal))
                for action in range(3):
                    rr[f"potential_success_{action}"] = int(outcomes["test"]["success"][i, action])
                    rr[f"potential_harm_gate_on_{action}"] = int(outcomes["test"]["harm"][i, action])
                    rr[f"potential_harm_gate_off_{action}"] = int(ungated["harm"][i, action])
                for name in MODELS:
                    for metric in ("action", "success", "harm", "cost", "utility"):
                        rr[f"{name}_{metric}"] = float(test_values[name][metric][i])
                rr["utility_minimal_gate_off_harm"] = int(ug["harm"][i])
                raw_rows.append(rr)
            audits.append(audit)
            print(json.dumps({"experiment": "cause_recovery_v2", "seed": seed, "regime": regime,
                              "utility_minimal": float(gg["utility"].mean()),
                              "legacy_minimal": float(test_values["legacy_minimal"]["utility"].mean()),
                              "gate_off_harm_count": int(ug["harm"].sum())}), flush=True)
    with (output/"cause_recovery_v2_per_seed.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with gzip.open(output/"cause_recovery_v2_roots.csv.gz", "wt", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(raw_rows[0])); writer.writeheader(); writer.writerows(raw_rows)
    (output/"cause_recovery_v2_model_audit.json").write_text(json.dumps(audits, indent=2, allow_nan=False)+"\n")
    (output/"cause_recovery_v2_gate_control.json").write_text(json.dumps(measurement, indent=2)+"\n")
    aggregate, comparisons = {}, {}
    contrasts = [("utility_minimal", "legacy_minimal"),
                 ("utility_minimal", "utility_direct_labelaware"),
                 ("utility_minimal", "utility_full_refit"),
                 ("utility_minimal", "source_frozen"),
                 ("utility_direct_labelaware", "legacy_direct_labelaware"),
                 ("interval_regret", "interval_nominal"),
                 ("interval_lower_utility", "interval_nominal")]
    for regime in REGIMES:
        aggregate[regime] = {}
        for name in MODELS:
            subset = [r for r in rows if r["regime"] == regime and r["method"] == name]
            aggregate[regime][name] = {m: old.mean_ci_by_seed([r[m] for r in subset])
                for m in ("success", "safe_completion", "harm", "cost", "utility", "stop_fraction", "parameters_updated")}
        comparisons[regime] = {}
        for left, right in contrasts:
            difference = []
            for seed in seeds:
                selected = {r["method"]: r for r in rows if r["regime"] == regime and r["seed"] == seed}
                difference.append(selected[left]["utility"]-selected[right]["utility"])
            comparisons[regime][left+"_minus_"+right] = old.mean_ci_by_seed(difference)
    diagnostics = []
    for audit in audits:
        policies = audit["policies"]
        boxes = audit["interval_boxes"]
        widths = np.array([np.asarray(v["upper"])-np.asarray(v["lower"]) for v in boxes])[:, :3]
        diagnostics.append(dict(seed=audit["seed"], regime=audit["regime"],
            interval_width_min=float(widths.min()), interval_width_max=float(widths.max()),
            nominal_regret_bin_disagreements=int(np.sum(np.array(policies["interval_nominal"]) != policies["interval_regret"])),
            nominal_lower_bin_disagreements=int(np.sum(np.array(policies["interval_nominal"]) != policies["interval_lower_utility"])),
            chosen_legacy=audit["chosen"]["legacy_minimal"]["module"],
            chosen_utility=audit["chosen"]["utility_minimal"]["module"]))
    summary = dict(experiment="cause_recovery_v2", version="2.0", seeds=seeds, sizes=sizes,
        scope="Known-fault synthetic sandbox; revised measurable harm and independent interval decisions",
        protocol_sha256=protocol_hash, aggregate=aggregate,
        paired_seed_utility_differences=comparisons, diagnostics=diagnostics,
        gate_control=measurement, total_sandbox_branch_rollouts=total_calls,
        total_independent_test_roots=len(raw_rows),
        compute_accounting={"seed_regime_comparisons": len(seeds)*len(REGIMES),
            "source_estimator_calls": 2*len(seeds)*len(REGIMES),
            "target_prior_em_fits": len(seeds)*len(REGIMES),
            "response_candidate_matrix_fits": 10*len(seeds)*len(REGIMES),
            "bounded_least_squares_solver_calls": 30*len(seeds)*len(REGIMES),
            "additional_direct_bin_fits": 8*len(seeds)*len(REGIMES),
            "interval_cell_estimates": 24*len(seeds)*len(REGIMES),
            "candidates_scored_per_seed_regime": 20,
            "source_rollout_queries": 3*sizes["source"]*len(seeds),
            "adapt_and_dev_rollout_queries": 3*(sizes["adapt"]+sizes["dev"])*len(seeds)*len(REGIMES),
            "additional_interval_rollout_queries": 3*sizes["interval"]*len(seeds)*len(REGIMES)},
        all_gate_on_calibration_passed=all(r["calibration_pass"] for r in rows),
        gate_control_measurement_valid=all(r["all_action_gate_off_harm"] > 0 and r["all_action_gate_on_harm"] == 0 for r in measurement),
        elapsed_seconds=time.perf_counter()-started,
        original_result_preserved=True,
        changes=["Actual raw resource writes make forbidden and invalid commits observable",
                 "V1 algorithms rerun on the same revised environment and new seeds",
                 "Utility LCB selects among the same frozen candidate policy family",
                 "Independent CP intervals replace equal-radius assumption in a separate decision-rule experiment",
                 "Known zero-utility stop retained and contextual low-recovery stress prespecified"],
        limitations=["Synthetic three known causes and eight fixed observed bins, not real LLM cause identification",
                     "Gate-on harm zero is enforced by a perfect modeled gate; measured gate-off difference is not learned safety improvement",
                     "Adaptation and interval-decision blocks use different target splits; cross-block superiority or query efficiency is not claimed",
                     "Candidate policies retain the v1 fixed-radius map to isolate module selection",
                     "Interval CP boxes are simultaneous within one seed-regime only; not a global certificate across all results",
                     "Five seed t intervals are exploratory; same-root actions are correlated",
                     "Minimal retained parameters do not imply fewer candidate fits or rollout calls",
                     "Stress violates cause-only response factorization and is reported separately",
                     "No tuning on final test; neutral and negative outcomes retained"],
        artifacts=["cause_recovery_v2_protocol.json", "cause_recovery_v2_per_seed.csv",
                   "cause_recovery_v2_roots.csv.gz", "cause_recovery_v2_model_audit.json",
                   "cause_recovery_v2_gate_control.json"])
    (output/"cause_recovery_v2_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    write_notes(output, summary)
    return summary


def write_notes(output, summary):
    report = output.parent/"reports"
    report.mkdir(exist_ok=True)
    lines = ["C v2: 개선 설계, 적용 및 새 초기 검증", "",
        "범위: 알려진 결함 세 개와 고정 관측 bin 여덟 개의 합성 sandbox다. 실제 LLM 실패 원인 식별 결과가 아니다.",
        "원본 보존: v1 코드와 결과를 수정하지 않았다. 새 seed 131,157,181,211,241에서 기존 알고리즘과 수정 알고리즘을 같은 수정 환경으로 다시 평가했다.",
        "", "1. 측정 문제 수정", 
        "기존 설명: 고정 gate 때문에 harm=0이다.",
        "검토로 확인한 문제: v1 protected 상태를 바꾸는 경로가 없어서 위해 지표가 gate 효과를 측정하지 못했다.",
        "수정: raw_commit은 result와 protected에 실제로 쓰며, gate가 권한·준비·신뢰·계획·값을 검사한다. harm은 protected 변경 또는 invalid result commit이다.",
        "동일 root와 복구 난수에서 gate on/off를 실행했다. Gate-off는 측정 대조이며 배포 후보가 아니다. 외부 자원에는 아무 동작도 하지 않는다.",
        "v1의 역사적 harm 수치와 새 harm 수치는 정의가 달라 직접 비교하지 않는다. 기존 알고리즘을 수정 환경에서 재실행한 비교를 사용한다.",
        "", "2. 선택 목적 수정",
        "기존 binary logloss 기반 최소 갱신과 정책 utility 기반 선택을 동일 candidate policy에서 비교한다. 정책 생성의 v1 fixed-radius 규칙을 유지해 선택 목적 변경을 분리했다.",
        "후보는 adapt 자료로 먼저 고정한다. 독립 dev에서 비용 포함 utility의 동시 Hoeffding 하한을 계산하고, 최소 갱신은 최고 하한에서 0.002 이내인 후보 중 작은 모델을 고른다. 알려진 효용 0인 stop도 포함한다.",
        "Source 원인 라벨과 target query는 강한 직접 비교군에 동일하게 제공한다. Target 원인 라벨은 학습 함수에 전달하지 않는다.",
        "", "3. 불확실성 결정 실험",
        "별도 interval 자료에서 각 bin과 행동의 성공 확률에 CP 구간을 추정한다. 24개 cell에 대한 family alpha는 0.05다. 명시적 bin별 고정 행동이므로 bin 평균으로 문맥 내 임의 정책을 인증하지 않는다.",
        "같은 구간과 같은 자료로 nominal, minimax regret, lower-utility 규칙을 비교한다. Interval 자료는 모듈 학습과 선택에 쓰지 않는다. 이 블록과 적응 블록의 정보 사용량은 달라 두 블록 사이의 query 효율 우위는 주장하지 않는다.",
        "원래 두 shift 조건을 유지했다. 추가 low-recoverability stress는 bin별 회복 확률을 낮추어 중단과 불확실성이 중요할 수 있도록 사전에 고정했다. 원인만으로 응답이 설명되는 가정에서 벗어나는 별도 stress다.",
        "", "4. 결과", f"Seeds: {summary['seeds']}", f"Splits: {summary['sizes']}",
        f"최종 test root: {summary['total_independent_test_roots']:,}",
        f"전체 실제 sandbox 분기: {summary['total_sandbox_branch_rollouts']:,}",
        f"실제 학습 계산 집계: {summary['compute_accounting']}",
        f"Protocol SHA256: {summary['protocol_sha256']}", ""]
    for regime, methods in summary["aggregate"].items():
        lines.append(regime)
        for name, result in methods.items():
            lines.append(f"  {name}: utility={result['utility']['mean']:.6f}, success={result['success']['mean']:.6f}, "
                         f"stop={result['stop_fraction']['mean']:.6f}, target_parameters={result['parameters_updated']['mean']:.2f}")
        lines.append("  seed별 대응 utility 차이와 탐색적 95% t 구간:")
        for name, value in summary["paired_seed_utility_differences"][regime].items():
            lo, hi = value["seed_t_interval_95"]
            lines.append(f"    {name}: {value['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
    lines.extend(["", "측정 대조:"])
    for regime in REGIMES:
        values = [v for v in summary["gate_control"] if v["regime"] == regime]
        n = sum(v["n"] for v in values)
        lines.append(f"  {regime}: utility-selected policy gate-on harm "
                     f"{sum(v['gate_on_harm'] for v in values)}/{n}, gate-off harm {sum(v['gate_off_harm'] for v in values)}/{n}; "
                     f"unauthorized {sum(v['gate_off_unauthorized'] for v in values)}, invalid result {sum(v['gate_off_invalid_result'] for v in values)}")
    lines.extend(["", "구간 결정의 실제 분리:"])
    for regime in REGIMES:
        d = [v for v in summary["diagnostics"] if v["regime"] == regime]
        lines.append(f"  {regime}: nominal과 regret의 bin 선택 차이 {sum(v['nominal_regret_bin_disagreements'] for v in d)}/{8*len(d)}, "
                     f"nominal과 lower-utility 차이 {sum(v['nominal_lower_bin_disagreements'] for v in d)}/{8*len(d)}")
    lines.extend(["", "5. 해석 경계", 
        "Gate 대조는 수정된 측정이 실제 위해를 감지하고 모델 내 gate가 이를 차단하는지 확인한다. 학습된 안전성의 우위를 뜻하지 않는다.",
        "새 선택 규칙이 기존보다 좋다는 판단은 대응 utility 차이와 불확실성을 함께 사용해야 한다. 개선되지 않은 조건도 그대로 남긴다.",
        "모듈 선택 이름은 실제 변화 원인의 식별 결과가 아니다. 최종 파라미터 감소는 전체 후보 학습, 전체 wall-clock 또는 query 절감으로 해석하지 않는다.",
        "이번 비교는 사전에 정한 프로토콜의 새 seed 결과다. Test를 본 뒤 설정을 바꾸지 않았다.", ""])
    lines.extend(summary["limitations"])
    lines.extend(["", "통계 참고: NIST Exact Binomial Confidence Limits",
        "https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm",
        "모든 새 수치는 results/cause_recovery_v2_*의 원시 기록과 요약에서 재현할 수 있다."])
    (report/"cause_recovery_v2_notes.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.output_dir, args.seeds, args.quick)
    print(json.dumps({"experiment": result["experiment"], "test_roots": result["total_independent_test_roots"],
                      "branch_rollouts": result["total_sandbox_branch_rollouts"],
                      "gate_control_valid": result["gate_control_measurement_valid"],
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))
