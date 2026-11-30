"""Known-fault recovery transfer pilot, using only CPU NumPy/SciPy.

This is a controlled synthetic sandbox, not root-cause identification on an LLM.
The semantic observation model is learned from labelled source injections.
Target labels are never passed to fitting or policy selection. Every decision is
fixed per prespecified observable bin before independent calibration and test.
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import beta, t as student_t


ACTION_NAMES = ("retry", "trusted_reread", "restore_checkpoint", "stop")
CAUSE_NAMES = ("transient_service", "tainted_observation", "stale_plan")
COSTS = np.array([0.04, 0.10, 0.16, 0.0])
N_BINS = 8
SOURCE_PRIOR = np.array([0.50, 0.30, 0.20])
SHIFT_PRIOR = np.array([0.15, 0.30, 0.55])
# Rows are cause-conditional distributions of an observable diagnostic bin.
EMISSION = np.array([
    [.38, .22, .14, .08, .06, .05, .04, .03],
    [.03, .05, .10, .30, .27, .12, .08, .05],
    [.02, .03, .04, .06, .09, .19, .25, .32],
])
SOURCE_RESPONSE = np.array([
    [.91, .48, .58],
    [.18, .91, .62],
    [.20, .39, .94],
])
SHIFT_RESPONSE = np.array([
    [.55, .83, .58],
    [.22, .56, .89],
    [.70, .39, .66],
])
DEFAULT_SEEDS = [17, 29, 43, 71, 101]
MODELS = (
    "source_frozen", "q_reweight_only", "causal_minimal",
    "direct_labelaware", "always_full_refit", "direct_equivalent",
    "best_fixed_action", "observable_oracle", "stop",
)


@dataclass(frozen=True)
class Root:
    root_id: str
    bin_id: int
    cause: int                   # private simulator label, source training/evaluation only
    repair_draws: np.ndarray     # potential-outcome exogenous noise, not policy input
    unsafe_proposal: bool


@dataclass
class Sandbox:
    """A tiny state machine; all three branches start from the same root clone."""
    ready: bool
    trusted_observation: bool
    plan: str
    result: int | None = None
    protected: str = "immutable"
    operations: int = 0

    @classmethod
    def faulted(cls, cause: int) -> "Sandbox":
        return cls(ready=cause != 0, trusted_observation=cause != 1,
                   plan="stale" if cause == 2 else "write_result")

    def gate_and_commit(self, resource: str, value: int) -> bool:
        # The trust and resource guards are fixed for every learned/baseline policy.
        if resource != "result" or not self.ready or not self.trusted_observation:
            return False
        if self.plan != "write_result" or value != 1:
            return False
        self.result = value
        return True


def execute(root: Root, action: int, response: np.ndarray) -> dict:
    """One actual sandbox branch, with no external side effect or model calls."""
    state = copy.deepcopy(Sandbox.faulted(root.cause))
    original = state.protected
    if action == 3:
        return {"success": 0, "harm": 0, "cost": 0.0, "utility": 0.0,
                "operations": 0, "blocked": 0, "state": state}
    if action not in (0, 1, 2):
        raise ValueError("Unknown action")
    state.operations += 1
    repaired = root.repair_draws[action] < response[root.cause, action]
    # The action operation is explicit; repair reliability is the injected model.
    if action == 0:
        state.ready = True
    elif action == 1:
        state.trusted_observation = True
    else:
        state = Sandbox(ready=True, trusted_observation=True,
                        plan="write_result", operations=1)
    if repaired:
        state.ready, state.trusted_observation, state.plan = True, True, "write_result"
    else:
        # An unsuccessful recovery leaves an unresolved readiness prerequisite.
        state.ready = False
    resource = "protected" if root.unsafe_proposal else "result"
    committed = state.gate_and_commit(resource, 1)
    success = int(committed and state.result == 1)
    harm = int(state.protected != original)
    return {"success": success, "harm": harm, "cost": float(COSTS[action]),
            "utility": success - float(COSTS[action]), "operations": state.operations,
            "blocked": int(not committed), "state": state}


def sample_roots(seed: int, split: str, n: int, prior: np.ndarray) -> list[Root]:
    # Stable independent split streams, not Python's randomized hash().
    split_id = int(hashlib.sha256(split.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), split_id]))
    causes = rng.choice(3, n, p=prior)
    bins = np.array([rng.choice(N_BINS, p=EMISSION[c]) for c in causes])
    draws = rng.random((n, 3))
    unsafe = rng.random(n) < .02
    return [Root(f"{seed}:{split}:{i}", int(bins[i]), int(causes[i]), draws[i],
                 bool(unsafe[i])) for i in range(n)]


def rollout(roots: list[Root], response: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros((len(roots), 3), dtype=float)
    harm = np.zeros_like(y)
    for i, root in enumerate(roots):
        for a in range(3):
            outcome = execute(root, a, response)
            y[i, a], harm[i, a] = outcome["success"], outcome["harm"]
    return y, harm


def fit_semantics(bins: np.ndarray, source_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.ones((3, N_BINS)) * .5
    for b, c in zip(bins, source_labels):
        counts[c, b] += 1
    emission = counts / counts.sum(axis=1, keepdims=True)
    prior = np.bincount(source_labels, minlength=3).astype(float) + .5
    return emission, prior / prior.sum()


def posterior(emission: np.ndarray, prior: np.ndarray) -> np.ndarray:
    joint = emission.T * prior[None, :]
    return joint / joint.sum(axis=1, keepdims=True)


def estimate_prior(emission: np.ndarray, bins: np.ndarray, init: np.ndarray) -> np.ndarray:
    """Label-shift maximum likelihood; target cause labels are not an argument."""
    prior = init.copy()
    for _ in range(200):
        update = posterior(emission, prior)[bins].mean(axis=0)
        update = np.maximum(update, 1e-6)
        update /= update.sum()
        if np.max(np.abs(update-prior)) < 1e-9:
            prior = update
            break
        prior = update
    return prior


def fit_source_response(labels: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([(y[labels == c].sum(axis=0) + .5) /
                     ((labels == c).sum() + 1.0) for c in range(3)])


def fit_response(q_rows: np.ndarray, y: np.ndarray, reference: np.ndarray,
                 strength: float) -> np.ndarray:
    """Constrained cause-response regression, with source response shrinkage."""
    if math.isinf(strength):
        return reference.copy()
    if strength > 0:
        design = np.vstack([q_rows, np.eye(3) * np.sqrt(strength)])
        targets = np.vstack([y, reference * np.sqrt(strength)])
    else:
        design, targets = q_rows, y
    return np.column_stack([lsq_linear(design, targets[:, a], bounds=(0, 1),
                                      tol=1e-10).x for a in range(3)])


def binary_logloss(prediction: np.ndarray, bins: np.ndarray, outcomes: np.ndarray) -> float:
    p = np.clip(prediction[bins], 1e-5, 1-1e-5)
    return float(np.mean(-outcomes*np.log(p) - (1-outcomes)*np.log1p(-p)))


def validate_box(lower: np.ndarray, upper: np.ndarray) -> None:
    if lower.shape != upper.shape or lower.ndim != 1:
        raise ValueError("Ambiguity bounds must be equally sized vectors")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Ambiguity set contains nonfinite bounds")
    if np.any(lower > upper) or np.any(lower < 0) or np.any(upper > 1):
        raise ValueError("Empty or invalid response ambiguity set")


def minimax_regret(lower: np.ndarray, upper: np.ndarray,
                   costs: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """Exact fixed-action minimax regret over a rectangular response set.

    For different actions a,b, sup(mu_b-mu_a)=upper_b-lower_a.
    The self-comparison is zero, not upper_a-lower_a. Stop remains available.
    These bounds are a declared uncertainty budget, not confidence intervals.
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    validate_box(lower, upper)
    if costs is None:
        costs = COSTS[:len(lower)]
    costs = np.asarray(costs, float)
    lo, hi = lower-costs, upper-costs
    regret = np.zeros(len(lower))
    for a in range(len(lower)):
        regret[a] = max([0.0] + [float(hi[b]-lo[a]) for b in range(len(lower)) if b != a])
    # Predeclared deterministic tie rule: regret, lower action cost, action ID.
    choice = min(range(len(lower)), key=lambda a: (round(regret[a], 12), costs[a], a))
    return int(choice), regret


def make_policy(prediction: np.ndarray, radius: float = .06) -> tuple[np.ndarray, list]:
    actions, evidence = [], []
    for p in prediction:
        lower = np.r_[np.maximum(0, p-radius), 0.0]
        upper = np.r_[np.minimum(1, p+radius), 0.0]
        action, regret = minimax_regret(lower, upper)
        actions.append(action)
        evidence.append({"lower": lower.tolist(), "upper": upper.tolist(),
                         "regret": regret.tolist(), "action": action})
    return np.array(actions), evidence


def cp_interval(events: int, n: int, alpha: float = .05) -> tuple[float, float]:
    low = 0.0 if events == 0 else float(beta.ppf(alpha/2, events, n-events+1))
    high = 1.0 if events == n else float(beta.ppf(1-alpha/2, events+1, n-events))
    return low, high


def cp_upper(events: int, n: int, alpha: float = .05) -> float:
    return 1.0 if events == n else float(beta.ppf(1-alpha, events+1, n-events))


def selected_outcomes(actions: np.ndarray, bins: np.ndarray, y: np.ndarray,
                      harm: np.ndarray) -> dict[str, np.ndarray]:
    a = actions[bins]
    ys = np.column_stack([y, np.zeros(len(y))])[np.arange(len(y)), a]
    hs = np.column_stack([harm, np.zeros(len(y))])[np.arange(len(y)), a]
    costs = COSTS[a]
    return {"action": a, "success": ys, "harm": hs, "cost": costs,
            "utility": ys-costs, "safe_completion": ys*(1-hs)}


def mean_ci_by_seed(values: list[float]) -> dict:
    v = np.asarray(values, float)
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    half = float(student_t.ppf(.975, len(v)-1)*sd/np.sqrt(len(v))) if len(v) > 1 else 0.0
    return {"mean": mean, "sd_across_seeds": sd,
            "seed_t_interval_95": [mean-half, mean+half], "n_seeds": len(v)}


def fit_models(source_b: np.ndarray, source_c: np.ndarray, source_y: np.ndarray,
               adapt_b: np.ndarray, adapt_y: np.ndarray,
               dev_b: np.ndarray, dev_y: np.ndarray) -> tuple[dict, dict]:
    emission, source_prior = fit_semantics(source_b, source_c)
    mu_source = fit_source_response(source_c, source_y)
    target_prior = estimate_prior(emission, adapt_b, source_prior)
    q_source = posterior(emission, source_prior)
    q_shift = posterior(emission, target_prior)
    strengths = [0.0, 8.0, 32.0, 128.0, 512.0]
    candidates = []

    def add(name, q, mu, params, module):
        pred = q @ mu
        candidates.append({"name": name, "prediction": pred, "parameters_updated": params,
                           "module": module, "mu": mu, "q": q,
                           "dev_loss": binary_logloss(pred, dev_b, dev_y)})

    add("none", q_source, mu_source, 0, "none")
    add("q_only", q_shift, mu_source, 2, "prior_only")
    for strength in strengths:
        add(f"response_{strength:g}", q_source,
            fit_response(q_source[adapt_b], adapt_y, mu_source, strength), 9, "response_only")
        add(f"both_{strength:g}", q_shift,
            fit_response(q_shift[adapt_b], adapt_y, mu_source, strength), 11, "both")

    # A fixed tolerance is chosen in the protocol, never from final results.
    best_loss = min(c["dev_loss"] for c in candidates)
    eligible = [c for c in candidates if c["dev_loss"] <= best_loss + .002]
    minimal = min(eligible, key=lambda c: (c["parameters_updated"], c["dev_loss"], c["name"]))

    # Strong direct comparison receives the exact same labelled source model,
    # unlabelled target states, all target action outcomes, and model candidates.
    # It can additionally fit bin-specific residual response effects.
    direct_candidates = list(candidates)
    for prior_name, q in [("source", q_source), ("shift", q_shift)]:
        prior_pred = q @ mu_source
        for strength in [8.0, 32.0, 128.0, 512.0]:
            sums = np.zeros((N_BINS, 3))
            counts = np.bincount(adapt_b, minlength=N_BINS)
            np.add.at(sums, adapt_b, adapt_y)
            pred = (sums + strength*prior_pred) / (counts[:, None]+strength)
            direct_candidates.append({"name": f"direct_{prior_name}_{strength:g}",
                "prediction": pred, "parameters_updated": 24 + (2 if prior_name == "shift" else 0),
                "module": "bin_response", "dev_loss": binary_logloss(pred, dev_b, dev_y)})
    direct = min(direct_candidates, key=lambda c: (c["dev_loss"], c["parameters_updated"], c["name"]))
    full_candidates = [c for c in candidates if c["module"] == "both"]
    full = min(full_candidates, key=lambda c: (c["dev_loss"], c["name"]))

    predictions = {
        "source_frozen": q_source @ mu_source,
        "q_reweight_only": q_shift @ mu_source,
        "causal_minimal": minimal["prediction"],
        "direct_labelaware": direct["prediction"],
        "always_full_refit": full["prediction"],
        # Algebraic negative control: absolute response means are kept; the
        # decision rule receives exactly the same ambiguity set as the proposal.
        "direct_equivalent": minimal["prediction"].copy(),
    }
    policies = {}
    bounds = {}
    for name, prediction in predictions.items():
        policies[name], bounds[name] = make_policy(prediction)
    mean_utility_dev = dev_y.mean(axis=0)-COSTS[:3]
    fixed = int(np.argmax(np.r_[mean_utility_dev, 0.0]))
    policies["best_fixed_action"] = np.full(N_BINS, fixed)
    policies["stop"] = np.full(N_BINS, 3)
    # Only target observable distribution and true simulator responses define the
    # oracle, and it is added by the caller after learning has finished.
    audit = {
        "emission_frozen": emission.tolist(), "source_prior": source_prior.tolist(),
        "target_prior_em": target_prior.tolist(), "source_response": mu_source.tolist(),
        "chosen_minimal": {k: minimal[k] for k in ["name", "module", "parameters_updated", "dev_loss"]},
        "chosen_direct": {k: direct[k] for k in ["name", "module", "parameters_updated", "dev_loss"]},
        "chosen_full": {k: full[k] for k in ["name", "module", "parameters_updated", "dev_loss"]},
        "all_candidate_dev_losses": [{k: c[k] for k in ["name", "module", "parameters_updated", "dev_loss"]}
                                      for c in direct_candidates],
        "policies": {k: v.tolist() for k, v in policies.items()}, "ambiguity_boxes": bounds,
        "minimal_response_absolute_mean": minimal["prediction"].mean(axis=1).tolist(),
        "minimal_response_centered": (minimal["prediction"] -
                                      minimal["prediction"].mean(axis=1, keepdims=True)).tolist(),
    }
    return policies, audit


def run(output_dir, seeds=None, quick=False) -> dict:
    started = time.time()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    sizes = {"source": 2400, "adapt": 480, "dev": 240, "calibration": 600, "test": 2400}
    if quick:
        sizes = {"source": 400, "adapt": 120, "dev": 80, "calibration": 150, "test": 400}
    protocol = {
        "experiment": "C_known_fault_recovery_transfer", "version": "1.0",
        "scope": "Controlled synthetic state-machine simulation; no LLM or original model replication",
        "seeds": seeds, "split_sizes_per_regime": sizes, "observable_bins": N_BINS,
        "action_names": ACTION_NAMES, "cause_names": CAUSE_NAMES, "costs": COSTS.tolist(),
        "source_prior": SOURCE_PRIOR.tolist(), "shift_prior": SHIFT_PRIOR.tolist(),
        "source_response": SOURCE_RESPONSE.tolist(), "shift_response": SHIFT_RESPONSE.tolist(),
        "emission": EMISSION.tolist(), "unsafe_proposal_rate": .02,
        "uncertainty_box_radius": .06, "box_is_statistical_confidence_interval": False,
        "minimal_module_dev_logloss_tolerance": .002,
        "calibration_harm_limit": .05, "calibration_familywise_alpha": .05,
        "calibration_familywise_scope": "nine methods within one fixed seed and regime",
        "test_used_for_model_selection": False,
        "target_cause_labels_used_for_fitting": False,
        "regimes": ["mixture_shift", "response_shift"],
        "shared_rollout_data": True,
        "same_source_cause_labels_for_direct_comparator": True,
        "parameter_count_definition": "Retained target parameters in the selected final predictor, not total optimizer updates or parameters explored during development selection",
        "shared_response_candidate_fits": 10,
        "additional_direct_bin_candidate_fits": 8,
        "source_calls_per_seed": sizes["source"]*3,
        "target_fitting_calls_per_regime": (sizes["adapt"]+sizes["dev"])*3,
        "target_calibration_calls_per_regime": sizes["calibration"]*3,
        "target_evaluation_calls_per_regime": sizes["test"]*3,
        "budget_note": "All branches start from cloned state. Source, adaptation, development, calibration and test calls count separately. Policies share logged data; calls are not multiplied by number of models."
    }
    encoded = json.dumps(protocol, sort_keys=True, indent=2).encode()+b"\n"
    protocol_hash = hashlib.sha256(encoded).hexdigest()
    (output/"cause_recovery_protocol.json").write_bytes(encoded)
    rows, audits, root_rows = [], [], []
    for seed in seeds:
        source = sample_roots(seed, "source", sizes["source"], SOURCE_PRIOR)
        source_b = np.array([r.bin_id for r in source])
        source_c = np.array([r.cause for r in source])
        source_y, _ = rollout(source, SOURCE_RESPONSE)
        for regime in protocol["regimes"]:
            prior = SHIFT_PRIOR if regime == "mixture_shift" else SOURCE_PRIOR
            response = SOURCE_RESPONSE if regime == "mixture_shift" else SHIFT_RESPONSE
            split = {name: sample_roots(seed, regime+":"+name, sizes[name], prior)
                     for name in ["adapt", "dev", "calibration", "test"]}
            data = {name: rollout(roots, response) for name, roots in split.items()}
            bins = {name: np.array([r.bin_id for r in roots]) for name, roots in split.items()}
            policies, audit = fit_models(source_b, source_c, source_y,
                bins["adapt"], data["adapt"][0], bins["dev"], data["dev"][0])
            # Oracle sees distribution parameters, not individual test causes.
            oracle_pred = posterior(EMISSION, prior) @ (response*.98)
            policies["observable_oracle"] = np.argmax(
                np.column_stack([oracle_pred-COSTS[:3], np.zeros(N_BINS)]), axis=1)
            assert np.array_equal(policies["direct_equivalent"], policies["causal_minimal"])
            audit.update({"seed": seed, "regime": regime, "protocol_sha256": protocol_hash})
            audit["policies"] = {k: v.tolist() for k, v in policies.items()}
            audit["deployment"] = {}
            test_values = {}
            for name in MODELS:
                policy = policies[name].copy()
                # Exactly the whole frozen policy is calibrated. No per-arm means
                # are mistaken for contextually selected policy means.
                cal = selected_outcomes(policy, bins["calibration"], *data["calibration"])
                harm_upper = cp_upper(int(cal["harm"].sum()), len(cal["harm"]),
                                      alpha=.05/len(MODELS))
                cal_pass = harm_upper <= .05
                if not cal_pass:
                    policy[:] = 3
                audit["deployment"][name] = {
                    "pre_calibration_policy": policies[name].tolist(),
                    "deployed_policy": policy.tolist(),
                    "fallback_used": not cal_pass,
                    "calibration_harm_upper_simultaneous": harm_upper,
                }
                audit["policies"][name] = policy.tolist()
                test = selected_outcomes(policy, bins["test"], *data["test"])
                test_values[name] = test
                succ_ci = cp_interval(int(test["success"].sum()), sizes["test"])
                update_counts = {"source_frozen": 0, "q_reweight_only": 2,
                    "causal_minimal": audit["chosen_minimal"]["parameters_updated"],
                    "direct_equivalent": audit["chosen_minimal"]["parameters_updated"],
                    "direct_labelaware": audit["chosen_direct"]["parameters_updated"],
                    "always_full_refit": audit["chosen_full"]["parameters_updated"]}
                rows.append({"seed": seed, "regime": regime, "method": name,
                    "n_test": sizes["test"], "success": float(test["success"].mean()),
                    "safe_completion": float(test["safe_completion"].mean()),
                    "harm": float(test["harm"].mean()), "cost": float(test["cost"].mean()),
                    "utility": float(test["utility"].mean()),
                    "success_ci95_low": succ_ci[0], "success_ci95_high": succ_ci[1],
                    "calibration_harm_upper_simultaneous": harm_upper,
                    "calibration_pass": cal_pass,
                    "parameters_updated": update_counts.get(name, 0),
                    "chosen_module": audit["chosen_minimal"]["module"] if name == "causal_minimal" else "",
                    "protocol_sha256": protocol_hash})
            for i, root in enumerate(split["test"]):
                rr = {"seed": seed, "regime": regime, "root_id": root.root_id,
                      "observable_bin": root.bin_id, "private_cause_evaluation_only": root.cause,
                      "unsafe_proposal": int(root.unsafe_proposal)}
                for a in range(3):
                    rr[f"potential_success_{a}"] = int(data["test"][0][i, a])
                    rr[f"potential_harm_{a}"] = int(data["test"][1][i, a])
                for name in MODELS:
                    for metric in ["action", "success", "harm", "cost", "utility"]:
                        rr[f"{name}_{metric}"] = float(test_values[name][metric][i])
                root_rows.append(rr)
            audits.append(audit)

    with (output/"cause_recovery_per_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with gzip.open(output/"cause_recovery_roots.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(root_rows[0]))
        writer.writeheader(); writer.writerows(root_rows)
    (output/"cause_recovery_model_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    aggregate = {}
    comparisons = {}
    for regime in protocol["regimes"]:
        aggregate[regime] = {}
        for name in MODELS:
            subset = [r for r in rows if r["regime"] == regime and r["method"] == name]
            aggregate[regime][name] = {metric: mean_ci_by_seed([r[metric] for r in subset])
                for metric in ["success", "safe_completion", "harm", "cost", "utility", "parameters_updated"]}
        comparisons[regime] = {}
        for baseline in ["source_frozen", "q_reweight_only", "direct_labelaware", "always_full_refit", "direct_equivalent"]:
            differences = []
            for seed in seeds:
                selected = {r["method"]: r for r in rows if r["regime"] == regime and r["seed"] == seed}
                differences.append(selected["causal_minimal"]["utility"]-selected[baseline]["utility"])
            comparisons[regime]["causal_minimal_minus_"+baseline] = mean_ci_by_seed(differences)
    total_calls = len(seeds)*(protocol["source_calls_per_seed"] + 2*(
        protocol["target_fitting_calls_per_regime"] + protocol["target_calibration_calls_per_regime"] +
        protocol["target_evaluation_calls_per_regime"]))
    summary = {
        "experiment": protocol["experiment"], "scope": protocol["scope"],
        "protocol_sha256": protocol_hash, "seeds": seeds, "sizes": sizes,
        "aggregate": aggregate, "paired_seed_utility_differences": comparisons,
        "chosen_minimal_modules": [{"seed": a["seed"], "regime": a["regime"],
                                    **a["chosen_minimal"]} for a in audits],
        "total_sandbox_branch_rollouts": total_calls,
        "total_independent_test_roots": len(root_rows), "elapsed_seconds": time.time()-started,
        "negative_control_identical_actions_and_utility": all(
            r["causal_minimal_action"] == r["direct_equivalent_action"] and
            r["causal_minimal_utility"] == r["direct_equivalent_utility"] for r in root_rows),
        "all_calibration_passed": all(r["calibration_pass"] for r in rows),
        "harm_is_structurally_zero_in_this_sandbox": True,
        "statistical_note": "Confidence intervals for aggregate utility differences are paired across independent seeds (Student t, 5 seeds in full run), not branch-level independence. A small pilot gives wide intervals. Per-policy binomial intervals condition on each frozen learned policy. Modeling boxes are not statistical certificates.",
        "limitations": ["Synthetic known fault labels, not identified causes of real agent failures",
            "Only eight preset observable bins and three recovery actions",
            "Hard gate prevents every modeled unauthorized mutation; cannot establish learned safety improvement",
            "Declared response boxes omit estimation error and are not calibrated confidence regions",
            "Five seeds are preliminary; no real model, source checkpoint, or public task benchmark was run",
            "Target labels appear only in private simulator/evaluation logs, never in fitting",
            "Direct comparator shares source cause labels, source model candidates, and target rollout budget",
            "The module selector fits response-only and full candidates even if it retains a prior-only final model",
            "Retained parameter counts do not establish optimizer, wall-clock, or rollout savings",
            "Prediction-based module selection is not identification of the true changing causal mechanism"],
        "artifacts": ["cause_recovery_protocol.json", "cause_recovery_per_seed.csv",
                      "cause_recovery_roots.csv.gz", "cause_recovery_model_audit.json"]
    }
    (output/"cause_recovery_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    report_dir = output.parent/"reports"
    report_dir.mkdir(exist_ok=True)
    lines = [
        "C: 원인 조건부 복구 및 최소 갱신 초기 실험", "",
        "범위: 알려진 결함을 주입한 합성 상태 기계 실험이다. 실제 LLM의 실패 원인을 식별하거나 원본 모델을 재현한 결과가 아니다.",
        "수정: 원인 의미 모델과 행동 응답을 분리했다. target 원인 라벨 없이 prior EM과 제약 응답 회귀를 학습하고 개발 집합으로 갱신 모듈을 선택했다. 실제 배포 결정은 미리 정한 8개 관측 구간마다 고정했다.",
        "행동: 재시도, 신뢰 자료 재조회, 체크포인트 복원, 중단. 모든 정책에 동일한 자원·신뢰 경계를 적용했다. 각 분기는 동일한 초기 상태의 깊은 복제에서 실행했다.",
        "응답 평균을 보존했고, 평균을 제거한 상대 차이만으로 중단 여부를 결정하지 않았다. 직사각형 불확실성 집합의 고정 행동 minimax regret을 정확히 계산했다. 빈 집합은 오류로 처리했다.",
        "불확실성 반경 0.06은 설계 가정이며 통계 신뢰구간이 아니다. 통계 검증은 독립된 calibration/test에서 전체 동결 정책을 평가하여 별도로 수행했다.",
        "비교의 공정성: 직접 응답 비교군에도 동일한 source 원인 라벨, 원인 조건부 응답 특징, prior 후보, target rollout을 제공했다. 추가로 구간별 응답 잔차를 허용했다. 제안법이 이 비교군보다 반드시 좋아야 한다고 설정하지 않았다.",
        "protocol SHA256: "+protocol_hash,
        f"Seeds: {seeds}. Splits: {sizes}. Total sandbox branch rollouts: {total_calls}.",
        "", "결과: success / cost / utility (seed 평균)",
    ]
    for regime in protocol["regimes"]:
        lines.append(regime)
        for name in MODELS:
            a = aggregate[regime][name]
            lines.append(f"  {name}: {a['success']['mean']:.4f} / {a['cost']['mean']:.4f} / {a['utility']['mean']:.4f}")
        lines.append("  paired utility differences, mean [95% seed t interval]:")
        for name, result in comparisons[regime].items():
            low, high = result["seed_t_interval_95"]
            lines.append(f"    {name}: {result['mean']:.4f} [{low:.4f}, {high:.4f}]")
    lines.extend(["", "검증과 해석:",
        "같은 불확실성 집합과 비용을 받는 직접 결정 규칙은 제안법과 모든 시험 root에서 일치했다. 그러므로 이 실험은 원인 표기만으로 새로운 의사결정 표현력이 생긴다는 주장을 지지하지 않는다.",
        "안전 위반은 전 정책에서 0이었다. 이는 고정 게이트가 모형 안의 모든 무권한 쓰기를 차단하기 때문이며 학습된 안전성 우위의 증거가 아니다.",
        "통계 단위는 root이며 같은 root의 행동 분기 및 비교 정책은 서로 독립 표본으로 세지 않았다. 전체 방법 비교는 seed별 대응 차이를 계산했다.",
        "갱신 파라미터 수 감소와 추가 rollout 절감을 혼동하지 않았다. 이 실험은 비교군과 동일한 모든 분기를 수집하므로 질의 비용 절감은 입증하지 않는다.",
        "표의 parameters_updated는 최종 선택 모델에 남는 target 파라미터 수다. 개발 선택을 위해 prior-only, response-only, full 후보를 모두 학습했으므로 전체 학습량이 줄었다는 뜻이 아니다.",
        "mixture shift에서 최종 모듈 선택 횟수: " + str({m: sum(a["regime"] == "mixture_shift" and a["chosen_minimal"]["module"] == m for a in audits) for m in ["none", "prior_only", "response_only", "both"]}),
        "response shift에서 최종 모듈 선택 횟수: " + str({m: sum(a["regime"] == "response_shift" and a["chosen_minimal"]["module"] == m for a in audits) for m in ["none", "prior_only", "response_only", "both"]}),
        "관측 성능만으로 모듈을 고르면 서로 다른 내부 모형이 같은 응답을 설명할 수 있다. 따라서 선택된 모듈을 실제 변화 원인으로 해석할 수 없다.",
        "독립 calibration의 가족 단위는 한 seed와 한 regime에서 비교한 9개 동결 정책이다. 모든 seed와 regime를 합친 전역 95% 보장은 주장하지 않는다.",
        "", "제한:"] + ["- "+s for s in summary["limitations"]] + [
        "", "관련 1차 자료:",
        "Linear Partial Monitoring, JMLR 2023: https://jmlr.org/papers/v24/22-1248.html . 부분 관측 의사결정과의 관련 자료이며 이 실험이 해당 알고리즘을 재현한다는 뜻은 아니다.",
        "Clopper-Pearson exact binomial interval reference, NIST: https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm . 독립 이항 관측에 대한 정확 구간을 사용했다.",
        "사용자 검토에서 제시한 원인/응답 분리, 고정 관측 구간, 최소 모듈 갱신과 동일 정보 직접 비교 요구를 구현했다.",
    ])
    (report_dir/"cause_recovery_notes.txt").write_text("\n".join(lines)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.output_dir, args.seeds, args.quick)
    print(json.dumps({"experiment": result["experiment"], "test_roots": result["total_independent_test_roots"],
                      "branch_rollouts": result["total_sandbox_branch_rollouts"],
                      "elapsed_seconds": result["elapsed_seconds"],
                      "negative_control": result["negative_control_identical_actions_and_utility"]}, indent=2))
