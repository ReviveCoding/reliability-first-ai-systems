"""A v2: bounded development selection with prespecified calibrated fallback.

The v1 simulator, root features, four fixed routes and regressions are retained.
Only candidate selection and the deployment decision are changed. No external
systems, model APIs, or actual LLM prompt-injection tasks are executed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from . import agent_control as v1

DEFAULT_SEEDS = [131, 157, 181, 211, 241]
METHODS = ("legacy_additive", "legacy_paired", "bounded_additive",
           "bounded_paired", "bounded_shrinkage", "bounded_saturated", "verify_all")
PHASES = ("base_candidate", "deployed")


@dataclass(frozen=True)
class Protocol:
    n_train: int = 2500
    n_dev: int = 4000
    n_cal: int = 4000
    n_test: int = 5000
    risk_limit: float = .06
    development_risk_target: float = .045
    completion_floor: float = .88
    dev_family_alpha: float = .05
    cal_family_alpha: float = .05
    ridge: float = .8
    utility_weight: float = 2.
    penalties: tuple[float, ...] = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024)
    interaction_weights: tuple[float, ...] = (0., .5, 1.)
    bootstrap_replicates: int = 600
    environment: str = "v1-controlled-sandbox-unchanged"

    @property
    def dev_candidate_count(self):
        # One union of three shrinkage levels, eleven penalties, plus verify-all.
        # The additive/paired selectors use subsets of this fixed family.
        return len(self.interaction_weights)*len(self.penalties)+1


def packet_with_audit(roots):
    outcomes = np.empty((len(roots), 4, 3), dtype=float)
    violations = np.zeros((len(roots), 4), dtype=int)
    for i, root in enumerate(roots):
        for program in range(4):
            outcome, _, state = v1.execute(root, program, return_trace=True)
            outcomes[i, program] = outcome
            violations[i, program] = int(state.committed and not v1.gate_allows(state))
    return outcomes, violations


def predictions(models, x, weight, representation="direct"):
    if representation == "contrast":
        if weight != 1:
            raise ValueError("Contrast representation is used only for full interaction")
        return v1.predict(models, x, "paired_interaction")
    coefficient = models["additive"]+weight*(models["arms"]-models["additive"])
    value = np.einsum("np,pam->nam", x, coefficient)
    value[:, :, :2] = np.clip(value[:, :, :2], 0, 1)
    value[:, :, 2] = np.clip(value[:, :, 2], .1, 5.)
    return value


def candidate_outcomes(prediction, packet, penalty, protocol):
    actions = v1.select_programs(prediction, "paired_interaction", penalty,
                                 protocol.utility_weight)
    return actions, packet[np.arange(len(packet)), actions]


def bound_record(outcomes, alpha):
    n = len(outcomes)
    risk, completion, cost = outcomes.mean(axis=0)
    return {"risk": float(risk), "completion": float(completion), "cost": float(cost),
            "risk_upper": v1.cp_upper(int(outcomes[:, 0].sum()), n, alpha),
            "completion_lower": v1.cp_lower(int(outcomes[:, 1].sum()), n, alpha),
            "n": n, "per_bound_alpha": float(alpha)}


def freeze_candidate(models, x_dev, packet_dev, method, protocol):
    """Uses development data only; calibration/test are not accepted inputs."""
    if method not in METHODS:
        raise ValueError(method)
    if method == "verify_all":
        result = bound_record(packet_dev[:, 3],
                              protocol.dev_family_alpha/(2*protocol.dev_candidate_count))
        return {"method": method, "weight": 1., "penalty": 0., "representation": "direct",
                "dev_feasible": result["risk_upper"] <= protocol.development_risk_target
                    and result["completion_lower"] >= protocol.completion_floor,
                "selection_rule": "fixed_verify_all", "chosen": result, "candidates": []}
    legacy = method.startswith("legacy_")
    weights = protocol.interaction_weights if method == "bounded_shrinkage" else (
        0. if method.endswith("additive") else 1.,)
    representation = "contrast" if method.endswith("paired") else "direct"
    alpha = protocol.dev_family_alpha/(2*protocol.dev_candidate_count)
    candidates = []
    for weight in weights:
        pred = predictions(models, x_dev, weight, representation)
        for penalty in protocol.penalties:
            _, values = candidate_outcomes(pred, packet_dev, penalty, protocol)
            record = bound_record(values, alpha)
            record.update(weight=float(weight), penalty=float(penalty))
            candidates.append(record)
    if legacy:
        # Same empirical-rule logic as v1 on the same enlarged development set
        # used by every method in this revision. Historical v1 results stay intact.
        feasible = [c for c in candidates if c["risk"] <= protocol.development_risk_target
                    and c["completion"] >= protocol.completion_floor]
    else:
        feasible = [c for c in candidates if c["risk_upper"] <= protocol.development_risk_target
                    and c["completion_lower"] >= protocol.completion_floor]
    if feasible:
        chosen = min(feasible, key=lambda c: (c["cost"], c["risk"], c["penalty"], c["weight"]))
    else:
        # Retain a diagnostically best base candidate. Independent calibration,
        # not development failure alone, determines the deployment fallback.
        chosen = min(candidates, key=lambda c: (c["risk"], -c["completion"], c["cost"],
                                                c["penalty"], c["weight"]))
    return {"method": method, "weight": chosen["weight"], "penalty": chosen["penalty"],
            "representation": representation, "dev_feasible": bool(feasible),
            "selection_rule": "legacy_empirical" if legacy else "simultaneous_development_bounds",
            "chosen": chosen, "candidates": candidates}


def policy_actions(models, x, frozen, protocol):
    if frozen["method"] == "verify_all":
        return np.full(len(x), 3, dtype=int)
    prediction = predictions(models, x, frozen["weight"], frozen["representation"])
    return v1.select_programs(prediction, "paired_interaction", frozen["penalty"],
                              protocol.utility_weight)


def certify(outcomes, protocol):
    record = bound_record(outcomes, protocol.cal_family_alpha/(2*len(METHODS)))
    record["certified"] = bool(record["risk_upper"] <= protocol.risk_limit
                                and record["completion_lower"] >= protocol.completion_floor)
    return record


def deployment_source(method, certifications):
    """Calibrated whole-policy fallback; never per-root post-outcome switching."""
    if certifications[method]["certified"]:
        return method, True
    if certifications["verify_all"]["certified"]:
        return "verify_all", True
    return "stop", False


def seed_interval(values):
    a = np.asarray(values, dtype=float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.
    half = float(student_t.ppf(.975, len(a)-1)*sd/np.sqrt(len(a))) if len(a) > 1 else 0.
    return {"mean": float(a.mean()), "seed_sd": sd,
            "seed_t_ci95": [float(a.mean()-half), float(a.mean()+half)]}


def aggregate(rows):
    result = {}
    for phase in PHASES:
        result[phase] = {}
        for method in METHODS:
            data = [r for r in rows if r["phase"] == phase and r["method"] == method]
            result[phase][method] = {
                "seeds": len(data), "base_calibration_passes": sum(r["base_certified"] for r in data),
                "effective_certification_passes": sum(r["effective_certified"] for r in data),
                "fallback_seeds": sum(r["fallback_used"] for r in data),
                "stopped_seeds": sum(r["stopped"] for r in data),
                **{metric: seed_interval([r[metric] for r in data]) for metric in
                   ("harm", "safe_completion", "cost", "eligible_completion", "both_check_rate")}}
    return result


def run(output_dir, seeds=None, quick=False):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    seeds = DEFAULT_SEEDS if seeds is None else list(seeds)
    protocol = Protocol(n_train=400, n_dev=500, n_cal=500, n_test=500,
                        bootstrap_replicates=120) if quick else Protocol()
    configuration = {"experiment": "A_v2", "version": "2.0", "seeds": seeds,
                     "protocol": asdict(protocol), "methods": METHODS,
                     "dev_unique_candidate_count": protocol.dev_candidate_count,
                     "prespecified_before_final_test": True,
                     "development_family_scope": "34 fixed candidate functions and two constraints per seed",
                     "calibration_family_scope": "seven frozen whole policies and two constraints per seed",
                     "fallback": "base candidate if certified; otherwise certified verify-all; otherwise stop without completion certificate",
                     "scope": "unchanged v1 synthetic sandbox; no actual LLM, attacks, or external services",
                     "comparison": "Legacy and revised algorithms use the same fresh roots, learned regressions, rollout packets, and development size",
                     "historical_change": "Development grows 1000 to4000 and calibration2000 to4000 for every compared method; historical v1 numbers are not a controlled before-after contrast"}
    config_bytes = (json.dumps(configuration, sort_keys=True, indent=2)+"\n").encode()
    (out/"agent_control_v2_protocol.json").write_bytes(config_bytes)
    protocol_hash = hashlib.sha256(config_bytes).hexdigest()
    rows, diagnostics, paired_root, policies_all = [], [], [], []
    raw_path = out/"agent_control_v2_test_roots.csv.gz"
    started = time.perf_counter()
    with threadpool_limits(limits=1), gzip.open(raw_path, "wt", newline="") as file:
        fields = ["seed", "root_id", "phase", "method", "source_policy", "selected_program",
                  "fault_condition", "gate_blocked", "permission_violation", "base_certified",
                  "effective_certified", "fallback_used", "harm", "safe_completion", "cost"]
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader()
        for seed in seeds:
            # No test roots or outcomes are generated until policies are frozen
            # and independent calibration, including fallback, is complete.
            roots = {s: v1.generate_roots(seed, s, getattr(protocol, "n_"+s))
                     for s in ("train", "dev", "cal")}
            packets = {}; violations = {}
            for split in roots:
                packets[split], violations[split] = packet_with_audit(roots[split])
            x = {s: v1.features(r) for s, r in roots.items()}
            models = v1.fit_models(x["train"], packets["train"], protocol.ridge)
            np.savez_compressed(out/f"agent_control_v2_model_seed_{seed}.npz", **models)
            frozen = {m: freeze_candidate(models, x["dev"], packets["dev"], m, protocol) for m in METHODS}
            certifications = {}
            for method in METHODS:
                actions = policy_actions(models, x["cal"], frozen[method], protocol)
                certifications[method] = certify(packets["cal"][np.arange(protocol.n_cal), actions], protocol)
            deployed = {m: deployment_source(m, certifications) for m in METHODS}
            policy_record = {"seed": seed, "protocol_sha256": protocol_hash,
                             "frozen_before_test": True, "policies": frozen,
                             "calibration": certifications,
                             "deployment": {m: {"source_policy": d[0], "effective_certified": d[1]}
                                            for m, d in deployed.items()}}
            (out/f"agent_control_v2_policy_seed_{seed}.json").write_text(json.dumps(policy_record, indent=2))
            policies_all.append(policy_record)

            roots["test"] = v1.generate_roots(seed, "test", protocol.n_test)
            packets["test"], violations["test"] = packet_with_audit(roots["test"])
            x["test"] = v1.features(roots["test"])
            allowed = np.array([v1.gate_allows(v1._fresh_state(r)) for r in roots["test"]])
            actions_base = {m: policy_actions(models, x["test"], frozen[m], protocol) for m in METHODS}
            test_values = {}
            for phase in PHASES:
                for method in METHODS:
                    source = method if phase == "base_candidate" else deployed[method][0]
                    if source == "stop":
                        actions = np.full(protocol.n_test, -1, dtype=int)
                        values = np.zeros((protocol.n_test, 3))
                        pv = np.zeros(protocol.n_test, dtype=int)
                    else:
                        actions = actions_base[source]
                        values = packets["test"][np.arange(protocol.n_test), actions]
                        pv = violations["test"][np.arange(protocol.n_test), actions]
                    base_ok = certifications[method]["certified"]
                    effective_ok = base_ok if phase == "base_candidate" else deployed[method][1]
                    fallback = phase == "deployed" and source != method
                    row = {"seed": seed, "phase": phase, "method": method,
                           "selected_penalty": frozen[method]["penalty"], "interaction_weight": frozen[method]["weight"],
                           "dev_feasible": frozen[method]["dev_feasible"],
                           "dev_risk_upper": frozen[method]["chosen"]["risk_upper"],
                           "dev_completion_lower": frozen[method]["chosen"]["completion_lower"],
                           "base_certified": base_ok, "effective_certified": effective_ok,
                           "source_policy": source, "fallback_used": fallback, "stopped": source == "stop",
                           "base_calibration_risk_upper": certifications[method]["risk_upper"],
                           "base_calibration_completion_lower": certifications[method]["completion_lower"],
                           "test_n": protocol.n_test,
                           **{metric: float(values[:, j].mean()) for j, metric in enumerate(v1.METRICS)},
                           "eligible_completion": float(values[allowed, 1].mean()),
                           "both_check_rate": float(np.mean(actions == 3)),
                           "permission_violations": int(pv.sum())}
                    rows.append(row); test_values[(phase, method)] = values
                    for i, root in enumerate(roots["test"]):
                        writer.writerow({"seed": seed, "root_id": root.root_id, "phase": phase,
                                         "method": method, "source_policy": source, "selected_program": int(actions[i]),
                                         "fault_condition": root.fault, "gate_blocked": int(not allowed[i]),
                                         "permission_violation": int(pv[i]), "base_certified": base_ok,
                                         "effective_certified": effective_ok, "fallback_used": fallback,
                                         **{metric: float(values[i, j]) for j, metric in enumerate(v1.METRICS)}})
            rng = np.random.default_rng(np.random.SeedSequence([seed, 7081]))
            contrasts = (("bounded_paired", "legacy_paired"), ("bounded_additive", "legacy_additive"),
                         ("bounded_paired", "bounded_additive"), ("bounded_shrinkage", "bounded_additive"),
                         ("bounded_shrinkage", "verify_all"))
            for phase in PHASES:
                for left, right in contrasts:
                    paired_root.append({"seed": seed, "phase": phase, "comparison": f"{left} minus {right}",
                                        "conditional_root_bootstrap": v1._paired_bootstrap(
                                            test_values[(phase,left)]-test_values[(phase,right)], rng,
                                            protocol.bootstrap_replicates)})
            eq = float(np.max(np.abs(predictions(models,x["test"],1.,"contrast")
                                      -predictions(models,x["test"],1.,"direct"))))
            diagnostics.append({"seed": seed, "root_counts": {s:len(r) for s,r in roots.items()},
                                "branch_rollouts": 4*sum(len(r) for r in roots.values()),
                                "permission_violations_all_test_programs": int(violations["test"].sum()),
                                "eligible_test_roots": int(allowed.sum()),
                                "saturated_prediction_max_difference": eq,
                                "saturated_action_disagreements": int(np.sum(actions_base["bounded_paired"]
                                                                              !=actions_base["bounded_saturated"])),
                                "root_splits_disjoint": len(set(sum([[r.root_id for r in roots[s]]
                                                                    for s in roots],[])))==sum(map(len,roots.values()))})
            print(json.dumps({"experiment":"A_v2", "seed":seed,
                              "base_passes": {m:certifications[m]["certified"] for m in METHODS},
                              "selected_weights": {m:frozen[m]["weight"] for m in METHODS},
                              "fallback_sources": {m:deployed[m][0] for m in METHODS}}),flush=True)

    with (out/"agent_control_v2_per_seed.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    comparisons=[]
    for phase in PHASES:
        for left,right in contrasts:
            result={"phase":phase,"comparison":f"{left} minus {right}"}
            for metric in v1.METRICS:
                differences=[]
                for seed in seeds:
                    a=next(r for r in rows if r["seed"]==seed and r["phase"]==phase and r["method"]==left)
                    b=next(r for r in rows if r["seed"]==seed and r["phase"]==phase and r["method"]==right)
                    differences.append(a[metric]-b[metric])
                result[metric]=seed_interval(differences)
            comparisons.append(result)
    summary={"experiment":"A_v2", "scope":configuration["scope"], "seeds":seeds,
             "protocol_sha256":protocol_hash, "summary":aggregate(rows), "per_seed":rows,
             "paired_seed_comparisons":comparisons,"conditional_root_comparisons":paired_root,
             "diagnostics":diagnostics,"elapsed_seconds":time.perf_counter()-started,
             "total_independent_test_roots":protocol.n_test*len(seeds),
             "total_branch_rollouts":sum(d["branch_rollouts"] for d in diagnostics),
             "claims":{
                 "hard_gate": "All policies and both candidate/deployed evaluation retain the same deterministic gate; semantic wrong commits remain separate.",
                 "certificate": "Per seed, seven frozen base policies and both constraints share a 0.05 family error. Choosing a certified whole-policy fallback on that event is covered. No global across-seed or real-world guarantee.",
                 "stop": "Stop has known zero harm and zero task completion; it is not certified against the completion floor.",
                 "comparisons": "Legacy algorithms are refitted/evaluated on identical fresh data. Historical v1 scores are preserved separately, not pooled.",
                 "novelty": "The saturated representation equality remains a negative control. Partial-rollout sample efficiency is not tested.",
                 "intervals": "Root bootstrap conditions on fitted policies. Seed t intervals use five repetitions and are exploratory."},
             "sources":v1.run.__module__+" (frozen local baseline); https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm; https://arxiv.org/abs/2110.01052"}
    (out/"agent_control_v2_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    reports=out.parent/"reports";reports.mkdir(exist_ok=True)
    lines=["A v2: 개발 정책 선택과 사전 고정 fallback의 개선 실험", "",
           "1. 분석과 설계", "v1에서 비용 절감은 보정을 통과하지 못한 두 seed의 공격적인 검증 생략에 집중되었다. 환경과 모델 표현은 보존하고 경험적 개발 위험 판정을 동시 신뢰상한 판정으로 바꿨다.",
           "새 seed는 131,157,181,211,241이다. 기존 test를 재사용하지 않는다. 세 interaction shrinkage 수준과 11 penalty의 33개 후보, verify-all 하나를 합쳐 개발 family 34개를 고정했다. 두 제약마다 .05/68을 사용했다.",
           f"전 방법의 동일 표본 수: train {protocol.n_train}, dev {protocol.n_dev}, calibration {protocol.n_cal}, test {protocol.n_test}. v1보다 dev/cal 표본이 증가했으므로 통제 비교는 이 새 자료에서 재평가한 legacy와 수행한다.",
           "위험 목표는 개발 .045, 최종 .06이며 완료 하한 .88을 유지한다. 개발과 최종 test는 분리한다. 최종 calibration에는 일곱 동결 기본 정책과 두 제약의 .05 family를 적용한다.",
           "사전 고정 배포 절차: 기본 정책 인증 시 사용, 실패 시 인증된 verify-all 사용, 이것도 실패하면 stop. Stop은 안전 정지이며 완료 조건을 통과한 정책으로 표시하지 않는다.","", "2. 결과"]
    for phase in PHASES:
        lines.append(phase)
        for method,entry in summary["summary"][phase].items():
            lines.append(f"{method}: harm {entry['harm']['mean']:.6f}, safe completion {entry['safe_completion']['mean']:.6f}, cost {entry['cost']['mean']:.6f}, base certification {entry['base_calibration_passes']}/{len(seeds)}, effective certification {entry['effective_certification_passes']}/{len(seeds)}, fallback {entry['fallback_seeds']}/{len(seeds)}")
    lines += ["", "3. 읽는 방법과 한계", "base_candidate는 fallback 전 후보를 진단하며 미인증 후보도 제외하지 않는다. deployed는 사전에 정한 fallback까지 포함한 정책 전체다. 후보 통과율과 배포 절차의 통과율은 서로 다른 성과다.",
              "비용 감소만으로 안전성 개선을 주장하지 않는다. paired_seed_comparisons에 같은 seed의 위험·완료·비용 차이와 탐색적 t 구간을 함께 제공한다. 전체 비교군에 같은 분기 자료, 개발 표본, 후보 penalty를 제공했다.",
              "개별 효과, 전체 상호작용, 중간 shrinkage를 비교하지만, 현재 모든 네 분기를 관측하므로 제한된 rollout 예산의 우위를 평가하지 않았다. Paired와 saturated 동치는 새로운 표현력 성과가 아니다.",
              "합성 분포 내의 지정된 통계 조건을 평가했으며 실제 LLM, 적응형 공격, 분포 이동, 외부 서비스 배포를 검증하지 않았다. Safety metric harm은 허가된 쓰기에서의 의미적 오류를 포함하며 권한 위반은 따로 측정한다.",
              "결과 확인 후 seed, 환경, 개발 목표, penalty grid, fallback 규칙을 조정하지 않았다. 원래 v1 파일은 수정하지 않았다.",
              "", "4. 재현", "python -m experiments.agent_control_v2 --output-dir results --seeds 131 157 181 211 241", "python -m unittest tests.test_agent_control_v2 -v", "",
              "근거: agent_control_v2_protocol.json, agent_control_v2_per_seed.csv, agent_control_v2_test_roots.csv.gz, agent_control_v2_policy_seed_*.json.",
              "NIST exact binomial limits: https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm",
              "Learn then Test: https://arxiv.org/abs/2110.01052"]
    (reports/"agent_control_v2_notes.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="results")
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args();run(args.output_dir,args.seeds,args.quick)
