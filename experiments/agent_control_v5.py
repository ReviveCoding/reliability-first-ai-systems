"""A v5: hard-group repair candidates under the v4 certification protocol.

This experiment keeps the synthetic agent environment, partial-log learner,
hard permission gate, groupwise CP certificates, and request-level policy
mixtures from v4.  The only substantive change is candidate generation: one
complete sequential policy is trained with stricter risk/completion targets for
observable groups 2 and 3, which were the hardest groups in the prior study.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v4 as v4

SEEDS = (809, 811, 821, 823, 827)
METHODS = ("baseline_postcal", "repair_postcal", "repair_frozen")


def _plain(x):
    return v4._plain(x)


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_plain(value), indent=2, allow_nan=False) + "\n")


def choose_group_record(records, risk_target, completion_target):
    valid = [i for i, r in enumerate(records)
             if r["risk_upper"] <= risk_target and r["completion_lower"] >= completion_target]
    if valid:
        return min(valid, key=lambda i: (records[i]["cost"], records[i]["risk"], i)), True
    completion = [i for i, r in enumerate(records) if r["completion"] >= completion_target]
    return min(completion or range(len(records)),
               key=lambda i: (records[i]["risk_upper"], -records[i]["completion"],
                              records[i]["cost"], i)), False


def learn_dual_vector(name, model, train_log, dev_log, risk_targets,
                      completion_targets, steps):
    risk_targets = np.asarray(risk_targets, float)
    completion_targets = np.asarray(completion_targets, float)
    if risk_targets.shape != (4,) or completion_targets.shape != (4,):
        raise ValueError("Four observable-group targets are required")
    data = v4.source_fit_inputs(train_log, model)
    lh = np.full(4, 16.0)
    ls = np.full(4, 8.0)
    group = v3.groups(dev_log["x"])
    snapshots, audit = [], []
    for step in range(steps):
        source = v4.fit_continuous_source(data, lh, ls)
        policy = v4.DualPolicy(name, model, lh.copy(), ls.copy(), source)
        values = v3.dr_values(policy, dev_log)
        records = []
        for g in range(4):
            pg = replace(v3.Protocol(), dev_risk_target=float(risk_targets[g]),
                         dev_completion_floor=float(completion_targets[g]))
            records.append(v3.dev_record(values[group == g], pg))
        snapshots.append(policy)
        audit.append(dict(step=step, harm_multiplier=lh.copy(),
                          completion_multiplier=ls.copy(), groups=records))
        rate = 60.0 / np.sqrt(step + 1.0)
        lh = np.clip(lh + rate * (np.array([r["risk"] for r in records]) - risk_targets),
                     0.0, 512.0)
        ls = np.clip(ls + rate * (completion_targets -
                                  np.array([r["completion"] for r in records])),
                     0.0, 256.0)
    chosen, feasible = [], []
    for g in range(4):
        records = [a["groups"][g] for a in audit]
        j, ok = choose_group_record(records, risk_targets[g], completion_targets[g])
        chosen.append(j); feasible.append(ok)
    result = v4.DualPolicy(
        name, model,
        [snapshots[j].harm_multiplier[g] for g, j in enumerate(chosen)],
        [snapshots[j].completion_multiplier[g] for g, j in enumerate(chosen)],
        np.array([snapshots[j].source[g] for g, j in enumerate(chosen)]),
    )
    return result, dict(chosen_checkpoint=chosen, heuristic_dev_feasible=feasible,
                        risk_targets=risk_targets, completion_targets=completion_targets,
                        updates=audit)


def evaluate_method(bank, cert, roots, x, uniforms):
    values, episodes, choices = v4.evaluate_mixture(
        bank, np.asarray(cert["weights"], float), roots, x, uniforms,
        stopped_groups=cert["stopped_groups"])
    rec = v4.metric_record(values, episodes, x)
    rec.update(stop_groups=len(cert["stopped_groups"]),
               all_groups_certified=cert["all_groups_certified"],
               base_all_groups_certified=cert["base_all_groups_certified"],
               maximum_support=cert["maximum_support"], choices=choices)
    return rec, values, episodes


def run(root=".", seeds=SEEDS, quick=False):
    root = Path(root)
    out = root / "reports" / "v5" / "a"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty A v5 output directory")
    out.mkdir(parents=True, exist_ok=True)
    p = v4.Protocol(n_train=1200, n_dev=900,
                    calibration_episode_budget_per_cell=3600,
                    n_test=500, dual_steps=16) if quick else v4.Protocol()
    protocol = dict(
        experiment="A_v5", seeds=list(seeds), methods=list(METHODS),
        parameters=asdict(p),
        baseline_bank="verify_all + scalar targets (.05,.89) and (.04,.91)",
        repair_bank="verify_all + scalar (.05,.89) + vector risk [.05,.05,.04,.04], completion [.89,.89,.94,.94]",
        primary_question="Do hard-group repair candidates improve the certified cost/completion frontier under the same three-policy calibration budget?",
        hidden_fault_labels_used=False, real_llm_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        v4_source_sha256=hashlib.sha256(Path(v4.__file__).read_bytes()).hexdigest(),
        certification="unchanged v4 executed-outcome CP group bounds and request-level mixtures",
        confirmation_seeds="new relative to v4")
    save(out / "protocol.json", protocol)
    rows, raw_rows, model_audit = [], [], []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for seed in seeds:
            train = v3.generate(seed, "train", p.n_train)
            dev = v3.generate(seed, "dev", p.n_dev)
            tl = v3.logging_data(train, seed, 1201)
            dl = v3.logging_data(dev, seed, 1202)
            model = v3.fit_partial(tl, replace(v3.Protocol(), n_train=p.n_train,
                                               n_dev=p.n_dev))
            verify = v3.Policy("verify_all", "verify_all", model, scope="group")
            balanced, a_bal = v4.learn_dual("balanced", model, tl, dl, .05, .89, p.dual_steps)
            strict, a_strict = v4.learn_dual("strict", model, tl, dl, .04, .91, p.dual_steps)
            repair, a_repair = learn_dual_vector(
                "hard_group_repair", model, tl, dl,
                [.05, .05, .04, .04], [.89, .89, .94, .94], p.dual_steps)
            baseline_bank = [verify, balanced, strict]
            repair_bank = [verify, balanced, repair]
            baseline_mix, baseline_cost, baseline_dev = v4.development_mixture(baseline_bank, dl, p)
            repair_mix, repair_cost, repair_dev = v4.development_mixture(repair_bank, dl, p)
            specs = {
                "baseline_postcal": (baseline_bank, baseline_mix, baseline_cost, "postcal"),
                "repair_postcal": (repair_bank, repair_mix, repair_cost, "postcal"),
                "repair_frozen": (repair_bank, repair_mix, repair_cost, "frozen"),
            }
            certs = {}
            for stream, (name, (bank, weights, costs, strategy)) in enumerate(specs.items(), 1):
                cert, raw = v4.certification(bank, weights, costs, seed, strategy, p,
                                              stream=150 + stream)
                certs[name] = cert
                np.savez_compressed(out / f"calibration_seed{seed}_{name}.npz", **raw)
            model_audit.append(dict(
                seed=seed,
                balanced=a_bal, strict=a_strict, repair=a_repair,
                baseline_development=baseline_dev, repair_development=repair_dev,
                policies=dict(balanced=v4.policy_descriptor(balanced),
                              strict=v4.policy_descriptor(strict),
                              repair=v4.policy_descriptor(repair))))
            for regime_i, regime in enumerate(v3.REGIMES):
                roots = v3.generate(seed, "test", p.n_test, regime)
                x = old.features(roots)
                uniforms = np.random.default_rng(np.random.SeedSequence(
                    [seed, 17001, regime_i])).random(len(roots))
                for name, (bank, _, _, _) in specs.items():
                    rec, values, episodes = evaluate_method(bank, certs[name], roots, x, uniforms)
                    row = dict(seed=seed, regime=regime, method=name,
                               certificate_applies=(certs[name]["all_groups_certified"] and
                                                    regime != "within_group_fault_shift"),
                               **{k: v for k, v in rec.items() if k != "choices"})
                    rows.append(row)
                    groups = v3.groups(x)
                    for i, (r, e) in enumerate(zip(roots, episodes)):
                        raw_rows.append(dict(seed=seed, regime=regime, method=name,
                            root_id=r.root_id, observable_group=int(groups[i]),
                            private_fault_evaluation_only=r.fault,
                            selected_policy=int(rec["choices"][i]), harm=float(values[i,0]),
                            safe_completion=float(values[i,1]), cost=float(values[i,2]),
                            stopped=int(e.stopped), committed=int(e.committed)))
            print(json.dumps(dict(experiment="A_v5", seed=seed,
                repair_certified={m: certs[m]["all_groups_certified"] for m in certs},
                repair_stops={m: certs[m]["stopped_groups"] for m in certs})), flush=True)
    with (out / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with gzip.open(out / "test_roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0])); w.writeheader(); w.writerows(raw_rows)
    summary = {}
    for regime in v3.REGIMES:
        summary[regime] = {}
        for method in METHODS:
            rs = [r for r in rows if r["regime"] == regime and r["method"] == method]
            summary[regime][method] = {
                k: v3.interval([r[k] for r in rs]) for k in
                ("harm", "safe_completion", "cost", "stop_fraction",
                 "worst_group_harm", "worst_group_completion")}
            summary[regime][method].update(
                certified_seeds=sum(r["all_groups_certified"] for r in rs),
                average_maximum_support=float(np.mean([r["maximum_support"] for r in rs])))
    comparisons = {}
    for regime in v3.REGIMES:
        comparisons[regime] = {}
        for left, right in (("repair_postcal", "baseline_postcal"),
                            ("repair_frozen", "baseline_postcal")):
            lr = {r["seed"]: r for r in rows if r["regime"] == regime and r["method"] == left}
            rr = {r["seed"]: r for r in rows if r["regime"] == regime and r["method"] == right}
            comparisons[regime][f"{left}_minus_{right}"] = {
                m: v3.interval([lr[s][m] - rr[s][m] for s in seeds])
                for m in ("harm", "safe_completion", "cost", "stop_fraction")}
    result = dict(experiment="A_v5", seeds=list(seeds), protocol=protocol,
                  summary=summary, paired_seed_comparisons=comparisons,
                  model_audit=model_audit, independent_test_roots=len(seeds)*len(v3.REGIMES)*p.n_test,
                  permission_violations=0, elapsed_seconds=time.perf_counter()-started,
                  limitations=[
                      "Controlled synthetic sandbox; no LLM or external tool execution.",
                      "Repair groups are observable groups 2 and 3 selected from prior development evidence; new seeds are confirmatory only within this simulator.",
                      "Group certificates do not transfer to within-group fault-law shift.",
                      "Seed t intervals are exploratory and not multiplicity adjusted."])
    save(out / "summary.json", result)
    save(out / "model_audit.json", model_audit)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    run(args.root, args.seeds, args.quick)
