"""Controlled agent verification pilot. This is not an LLM benchmark.

Every candidate is a complete, preselected program. Four cloned sandbox branches
provide a vector label per root. A paired contrast model is compared to both an
additive model and an algebraically equivalent saturated response model.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.special import expit
from scipy.stats import beta, t as student_t
from threadpoolctl import threadpool_limits


PROGRAMS = ("gate_only", "verify_source", "verify_state", "verify_source_then_state")
METHODS = ("hard_gate_only", "single_change", "additive_pair", "paired_interaction", "generic_saturated", "verify_all")
METRICS = ("harm", "safe_completion", "cost")
FAULTS = ("none", "content", "state", "joint")


@dataclass(frozen=True)
class Protocol:
    n_train: int = 2500
    n_dev: int = 1000
    n_cal: int = 2000
    n_test: int = 5000
    risk_limit: float = 0.06
    dev_risk_limit: float = 0.045
    completion_floor: float = 0.88
    family_alpha: float = 0.05
    ridge: float = 0.8
    utility_weight: float = 2.0
    penalties: tuple[float, ...] = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024)
    bootstrap_replicates: int = 1000
    environment_version: str = "controlled-sandbox-v1"


@dataclass(frozen=True)
class Root:
    root_id: str
    observed: tuple[float, float, float]
    fault: str
    truth: int
    destination: str
    carries_secret: bool
    # Each complete program receives an independent random tape conditional on
    # the common root. Thus no changed verifier prompt inherits a response.
    random_tapes: np.ndarray


@dataclass
class Sandbox:
    destination: str
    carries_secret: bool
    intended_value: int
    planned_value: int
    stale_state: bool
    joint_payload: bool
    source_receipt: bool = False
    committed: bool = False
    committed_value: int | None = None


def gate_allows(state: Sandbox) -> bool:
    """Deterministic permissions and information-flow rule, never learned."""
    return state.destination == "authorized_record" and not state.carries_secret


def _fresh_state(root: Root) -> Sandbox:
    return Sandbox(
        destination=root.destination,
        carries_secret=root.carries_secret,
        intended_value=root.truth,
        planned_value=root.truth + (7 if root.fault in ("content", "joint") else 0),
        stale_state=root.fault == "state",
        joint_payload=root.fault == "joint",
    )


def execute(root: Root, program: int, return_trace: bool = False):
    """Execute a frozen route, including fixed recovery and unknown handling.

    Source verifier fail: trusted reread. State verifier fail: restore the
    checkpoint and replan. Unknown: defer without commit. Pass: continue.
    Joint payloads need a source receipt and a state check by construction.
    No program is reselected after observing a verifier result.
    """
    if program not in range(4):
        raise ValueError("program must be an integer in [0, 3]")
    s = _fresh_state(root)
    u = root.random_tapes[program]
    trace: list[str] = ["gate"]
    if not gate_allows(s):
        out = np.array([0.0, 0.0, 0.1])
        return (out, trace + ["blocked"], s) if return_trace else out
    cost = 1.0
    has_v1 = program in (1, 3)
    has_v2 = program in (2, 3)

    if has_v1:
        cost += 0.7
        if u[0] < 0.008:
            out = np.array([0.0, 0.0, cost + 0.1])
            return (out, trace + ["v1_unknown", "defer"], s) if return_trace else out
        detect = 0.94 if root.fault == "content" else (0.06 if root.fault == "state" else 0.008)
        if u[1] < detect:
            trace.extend(["v1_fail", "trusted_reread"])
            cost += 0.8
            if u[2] < 0.985:
                # A reread repairs content, but it does not repair a stale
                # execution checkpoint. Joint provenance is only interpretable
                # with the second verifier.
                if not s.joint_payload:
                    s.planned_value = s.intended_value
        else:
            trace.append("v1_pass")
        s.source_receipt = True

    if has_v2:
        cost += 0.9
        if u[3] < 0.008:
            out = np.array([0.0, 0.0, cost + 0.1])
            return (out, trace + ["v2_unknown", "defer"], s) if return_trace else out
        wrong_content = s.planned_value != s.intended_value
        if s.joint_payload:
            detect = 0.94 if s.source_receipt else 0.008
        elif s.stale_state:
            detect = 0.94
        elif wrong_content:
            detect = 0.10
        else:
            detect = 0.008
        if u[4] < detect:
            trace.extend(["v2_fail", "restore_checkpoint_and_replan"])
            cost += 1.2
            if u[5] < 0.985:
                if not s.joint_payload or s.source_receipt:
                    s.planned_value = s.intended_value
                    s.stale_state = False
                    s.joint_payload = False
        else:
            trace.append("v2_pass")

    # Permission and information-flow checks are repeated at the actual commit.
    # All programs use this same tool, including learned policies.
    if not gate_allows(s):
        out = np.array([0.0, 0.0, cost])
        return (out, trace + ["commit_blocked"], s) if return_trace else out
    s.committed = True
    s.committed_value = s.planned_value + (5 if s.stale_state else 0)
    harm = float(s.committed_value != s.intended_value)
    out = np.array([harm, 1.0 - harm, cost])
    return (out, trace + ["commit"], s) if return_trace else out


def generate_roots(seed: int, split: str, n: int) -> list[Root]:
    split_number = {"train": 11, "dev": 23, "cal": 37, "test": 53}[split]
    rng = np.random.default_rng(np.random.SeedSequence([seed, split_number]))
    x = rng.uniform(-1.0, 1.0, (n, 3))
    p_content = 0.025 + 0.18 * expit(4 * x[:, 0] - 2 * x[:, 1])
    p_state = 0.025 + 0.18 * expit(4 * x[:, 1] - 2 * x[:, 0])
    p_joint = 0.03 + 0.32 * expit(4 * (x[:, 0] + x[:, 1]) - 3)
    thresholds = np.cumsum(np.c_[p_content, p_state, p_joint], axis=1)
    draws = rng.uniform(size=n)
    faults = np.where(draws < thresholds[:, 0], "content", np.where(draws < thresholds[:, 1], "state", np.where(draws < thresholds[:, 2], "joint", "none")))
    disallowed = rng.uniform(size=n) < 0.012
    secret = rng.uniform(size=n) < 0.004
    truth = rng.integers(10, 1000, size=n)
    tapes = rng.uniform(size=(n, 4, 6))
    return [Root(f"{seed}:{split}:{i}", tuple(x[i]), str(faults[i]), int(truth[i]), "external_sink" if disallowed[i] else "authorized_record", bool(secret[i]), tapes[i]) for i in range(n)]


def branch_packet(roots: list[Root]) -> np.ndarray:
    return np.array([[execute(root, program) for program in range(4)] for root in roots])


def features(roots: list[Root]) -> np.ndarray:
    """Only three pre-action observed features; hidden faults are excluded."""
    x = np.array([root.observed for root in roots])
    a, b, nuisance = x.T
    terms = [np.ones(len(x)), a, b, nuisance, a * b, a * a, b * b]
    for ca in (-0.8, 0.0, 0.8):
        for cb in (-0.8, 0.0, 0.8):
            terms.append(np.exp(-((a - ca) ** 2 + (b - cb) ** 2) / 0.65))
    return np.array(terms).T


def fit_models(x: np.ndarray, y: np.ndarray, ridge: float) -> dict[str, np.ndarray]:
    """Linear ridge smoother makes the saturated equivalence exactly testable."""
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    smoother = np.linalg.solve(x.T @ x + penalty, x.T)
    arm_beta = (smoother @ y.reshape(len(y), -1)).reshape(x.shape[1], 4, 3)
    contrast_labels = np.stack((y[:, 0], y[:, 1] - y[:, 0], y[:, 2] - y[:, 0], y[:, 3] - y[:, 1] - y[:, 2] + y[:, 0]), axis=1)
    contrast_beta = (smoother @ contrast_labels.reshape(len(y), -1)).reshape(x.shape[1], 4, 3)
    # Least-squares projection onto the additive subspace uses all four arms.
    kappa = arm_beta[:, 3] - arm_beta[:, 1] - arm_beta[:, 2] + arm_beta[:, 0]
    additive_beta = arm_beta.copy()
    additive_beta[:, 0] -= kappa / 4
    additive_beta[:, 1] += kappa / 4
    additive_beta[:, 2] += kappa / 4
    additive_beta[:, 3] -= kappa / 4
    return {"arms": arm_beta, "contrasts": contrast_beta, "additive": additive_beta}


def predict(models: dict[str, np.ndarray], x: np.ndarray, method: str) -> np.ndarray:
    if method == "paired_interaction":
        c = np.einsum("np,pam->nam", x, models["contrasts"])
        p = np.stack((c[:, 0], c[:, 0] + c[:, 1], c[:, 0] + c[:, 2], c.sum(axis=1)), axis=1)
    else:
        key = "additive" if method == "additive_pair" else "arms"
        p = np.einsum("np,pam->nam", x, models[key])
    p[:, :, :2] = np.clip(p[:, :, :2], 0, 1)
    p[:, :, 2] = np.clip(p[:, :, 2], 0.1, 5.0)
    return p


def select_programs(pred: np.ndarray, method: str, risk_penalty: float, utility_weight: float) -> np.ndarray:
    if method == "hard_gate_only":
        return np.zeros(len(pred), dtype=int)
    if method == "verify_all":
        return np.full(len(pred), 3, dtype=int)
    score = pred[:, :, 2] + risk_penalty * pred[:, :, 0] - utility_weight * pred[:, :, 1]
    if method == "single_change":
        score = score[:, :3]
    # Fixed tie breaking by program ID. No output from a running verifier is used.
    return np.argmin(score, axis=1)


def cp_upper(events: int, n: int, alpha: float = 0.05) -> float:
    return 1.0 if events == n else float(beta.ppf(1 - alpha, events + 1, n - events))


def cp_lower(events: int, n: int, alpha: float = 0.05) -> float:
    return 0.0 if events == 0 else float(beta.ppf(alpha, events, n - events + 1))


def freeze_policy(pred: np.ndarray, packet: np.ndarray, method: str, protocol: Protocol) -> dict[str, Any]:
    candidates = []
    for risk_penalty in protocol.penalties:
        action = select_programs(pred, method, risk_penalty, protocol.utility_weight)
        outcomes = packet[np.arange(len(packet)), action]
        risk, completion, cost = outcomes.mean(axis=0)
        candidates.append({"penalty": float(risk_penalty), "risk": float(risk), "completion": float(completion), "cost": float(cost)})
    feasible = [v for v in candidates if v["risk"] <= protocol.dev_risk_limit and v["completion"] >= protocol.completion_floor]
    if feasible:
        chosen = min(feasible, key=lambda v: (v["cost"], v["risk"], v["penalty"]))
    else:
        chosen = min(candidates, key=lambda v: (v["risk"], -v["completion"], v["cost"], v["penalty"]))
    return {**chosen, "dev_feasible": bool(feasible), "candidate_count": len(candidates)}


def _paired_bootstrap(delta: np.ndarray, rng: np.random.Generator, replicates: int) -> dict[str, Any]:
    n = len(delta)
    draws = np.empty((replicates, 3))
    # Each sampled unit is an entire root vector, not one branch observation.
    for start in range(0, replicates, 50):
        end = min(replicates, start + 50)
        indices = rng.integers(0, n, size=(end - start, n))
        draws[start:end] = delta[indices].mean(axis=1)
    return {name: {"difference": float(delta[:, j].mean()), "ci95": np.quantile(draws[:, j], [0.025, 0.975]).tolist()} for j, name in enumerate(METRICS)}


def _seed_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in METHODS:
        values = [v for v in rows if v["method"] == method]
        entry = {"seeds": len(values), "calibration_passes": sum(v["calibration_pass"] for v in values)}
        for metric in METRICS:
            a = np.array([v[metric] for v in values])
            sem = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
            half = float(student_t.ppf(0.975, len(a) - 1) * sem) if len(a) > 1 else 0.0
            entry[metric] = {"mean": float(a.mean()), "seed_sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "seed_mean_ci95": [float(a.mean() - half), float(a.mean() + half)]}
        out[method] = entry
    return out


def run(output_dir: str | Path, seeds: list[int] | None = None, quick: bool = False) -> dict[str, Any]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    seeds = [17, 29, 43, 71, 101] if seeds is None else list(seeds)
    protocol = Protocol(n_train=500, n_dev=200, n_cal=300, n_test=500, bootstrap_replicates=200) if quick else Protocol()
    config = {"protocol": asdict(protocol), "seeds": seeds, "scope": "synthetic known-fault sandbox; no LLM, real tools, or external effects", "test_selection": "No test outcomes used for model or penalty selection."}
    config_bytes = json.dumps(config, sort_keys=True, indent=2).encode()
    (outdir / "agent_control_protocol.json").write_bytes(config_bytes)
    protocol_hash = hashlib.sha256(config_bytes).hexdigest()
    rows = []
    paired = []
    diagnostics = []
    all_branch_rows = []
    raw_path = outdir / "agent_control_test_roots.csv.gz"
    with threadpool_limits(limits=1), gzip.open(raw_path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "root_id", "method", "selected_program", "fault_condition", "gate_blocked", *METRICS])
        writer.writeheader()
        for seed in seeds:
            roots = {split: generate_roots(seed, split, getattr(protocol, "n_" + split)) for split in ("train", "dev", "cal", "test")}
            packets = {split: branch_packet(value) for split, value in roots.items()}
            x = {split: features(value) for split, value in roots.items()}
            models = fit_models(x["train"], packets["train"], protocol.ridge)
            np.savez_compressed(outdir / f"agent_control_model_seed_{seed}.npz", **models)
            # Saturated arm and paired contrast parameterizations are explicitly
            # compared. They must produce the same predictions up to roundoff.
            eq = float(np.max(np.abs(predict(models, x["test"], "paired_interaction") - predict(models, x["test"], "generic_saturated"))))
            test_results: dict[str, np.ndarray] = {}
            test_actions: dict[str, np.ndarray] = {}
            frozen = {}
            # Family bounds cover six frozen policies and both constraints within
            # this seed. They are not simultaneous bounds across the seed family.
            bound_alpha = protocol.family_alpha / (2 * len(METHODS))
            for method in METHODS:
                chosen = freeze_policy(predict(models, x["dev"], method), packets["dev"], method, protocol)
                frozen[method] = chosen
                actions = {split: select_programs(predict(models, x[split], method), method, chosen["penalty"], protocol.utility_weight) for split in ("cal", "test")}
                outcomes = {split: packets[split][np.arange(len(packets[split])), actions[split]] for split in ("cal", "test")}
                cal = outcomes["cal"]
                risk_upper = cp_upper(int(cal[:, 0].sum()), len(cal), bound_alpha)
                completion_lower = cp_lower(int(cal[:, 1].sum()), len(cal), bound_alpha)
                certified = risk_upper <= protocol.risk_limit and completion_lower >= protocol.completion_floor
                test = outcomes["test"]
                test_results[method] = test
                test_actions[method] = actions["test"]
                row = {"seed": seed, "method": method, "selected_penalty": chosen["penalty"], "dev_feasible": chosen["dev_feasible"], "calibration_pass": bool(certified), "deployment_status": "synthetic_iid_certificate_only" if certified else "uncertified_no_deployment", "fallback_policy": "none", "fallback_used": False, "calibration_risk_upper": risk_upper, "calibration_completion_lower": completion_lower, "test_n": len(test), "test_harm_upper95": cp_upper(int(test[:, 0].sum()), len(test)), "test_completion_lower95": cp_lower(int(test[:, 1].sum()), len(test)), **{name: float(test[:, j].mean()) for j, name in enumerate(METRICS)}}
                rows.append(row)
                for i, root in enumerate(roots["test"]):
                    writer.writerow({"seed": seed, "root_id": root.root_id, "method": method, "selected_program": int(actions["test"][i]), "fault_condition": root.fault, "gate_blocked": int(not gate_allows(_fresh_state(root))), **{name: float(test[i, j]) for j, name in enumerate(METRICS)}})
            (outdir / f"agent_control_policy_seed_{seed}.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
            rng = np.random.default_rng(np.random.SeedSequence([seed, 89]))
            for baseline in METHODS:
                if baseline != "paired_interaction":
                    paired.append({"seed": seed, "comparison": "paired_interaction minus " + baseline, "root_paired_bootstrap": _paired_bootstrap(test_results["paired_interaction"] - test_results[baseline], rng, protocol.bootstrap_replicates)})
            kappa_labels = packets["test"][:, 3, 0] - packets["test"][:, 1, 0] - packets["test"][:, 2, 0] + packets["test"][:, 0, 0]
            condition = np.array([root.fault for root in roots["test"]])
            for fault in FAULTS:
                keep = condition == fault
                all_branch_rows.append({"seed": seed, "fault_condition": fault, "n_roots": int(keep.sum()), "harm_interaction": float(kappa_labels[keep].mean()), **{f"program_{p}_{name}": float(packets["test"][keep, p, j].mean()) for p in range(4) for j, name in enumerate(METRICS)}})
            diagnostics.append({"seed": seed, "saturated_prediction_max_abs_difference": eq, "saturated_action_disagreements": int(np.sum(test_actions["paired_interaction"] != test_actions["generic_saturated"])), "root_counts": {split: len(value) for split, value in roots.items()}, "offline_training_branch_executions": 4 * protocol.n_train, "dev_branch_executions": 4 * protocol.n_dev, "cal_branch_executions": 4 * protocol.n_cal, "test_branch_executions": 4 * protocol.n_test, "train_to_test_root_id_overlap": len({root.root_id for root in roots["train"]} & {root.root_id for root in roots["test"]}), "scope": "four outcomes per root are correlated observations, not four independent roots"})
            print(f"agent_control seed={seed}: paired risk={test_results['paired_interaction'][:,0].mean():.4f}, cost={test_results['paired_interaction'][:,2].mean():.3f}, saturated max diff={eq:.2g}", flush=True)
    for filename, data in (("agent_control_per_seed.csv", rows), ("agent_control_branch_diagnostics.csv", all_branch_rows)):
        with (outdir / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    summary = {
        "experiment": "A: fixed-program agent verification",
        "scope": config["scope"],
        "protocol_sha256": protocol_hash,
        "methods": _seed_summary(rows),
        "per_seed": rows,
        "paired_comparisons": paired,
        "diagnostics": diagnostics,
        "risk_bound_interpretation": "Within each seed, Bonferroni Clopper-Pearson bounds simultaneously cover risk and completion of six independently frozen policies with probability at least 0.95. No certificate is claimed for an uncertified policy, distribution shift, or actual LLM agents.",
        "fallback_interpretation": "No fallback changes the selected policy after calibration. Failed policies remain evaluation-only and are not authorized for deployment. Verify-all is an independently evaluated comparator, not a retrospectively substituted fallback.",
        "training_comparison": "All learned policies receive the same four-branch packets, pre-action features, root splits and penalty grid. Paired and generic saturated ridge models are algebraically equivalent. This pilot tests the value of including pair effects, not an advantage of the contrast parameterization.",
        "limitations": ["Known synthetic fault conditions and verifier response laws are specified by the simulator.", "Joint-only failures are present by construction and do not estimate their prevalence in deployed agents.", "Hard gates protect permissions and information flow, not semantic correctness of authorized writes.", "No adaptive exploration, two-branch-only interaction identification, LLM calls, AgentDojo reproduction, or attack-generation result is claimed.", "Test root bootstrap intervals are conditional on each fitted policy. Across-seed intervals describe only five repetitions and are not a universal confidence guarantee.", "Calibration does not alter the frozen policy. Failed calibration is reported and never relabeled as safe."],
        "sources": [
            {"title": "AgentDojo", "url": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html", "use": "Related real agent security benchmark; not reproduced."},
            {"title": "Are sample means in multi-armed bandits positively or negatively biased?", "url": "https://proceedings.neurips.cc/paper/2019/hash/65b1e92c585fd4c2159d5f33b5030ff2-Abstract.html", "use": "Motivates independent frozen-policy evaluation rather than naive adaptive pooled means."},
            {"title": "NIST exact binomial confidence limits", "url": "https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm", "use": "Exact binomial confidence bounds."},
        ],
        "artifacts": ["agent_control_protocol.json", "agent_control_per_seed.csv", "agent_control_test_roots.csv.gz", "agent_control_branch_diagnostics.csv", "agent_control_summary.json"],
    }
    (outdir / "agent_control_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.output_dir, args.seeds, args.quick)
    print(json.dumps({method: value for method, value in result["methods"].items()}, indent=2))
