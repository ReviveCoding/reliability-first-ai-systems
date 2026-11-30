"""PHT v3: bidirectional calibration and blackout-aware shape selection.

This is a CPU postprediction experiment, not a reproduction of PHT LSTM.
All learning and shape selection precede independent final calibration. Public
C-MAPSS results concern a randomly held-out finite cohort and are development
evidence because the same public engines were available in earlier versions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.stats import binom, t as student_t
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments import pht_alarm as v1
from experiments import pht_alarm_v2 as v2

SEEDS = [307, 331, 353, 379, 401]
METHODS = ("legacy_point_uniform", "engine_uniform", "engine_pair",
           "calibrated_constant", "calibrated_context", "calibrated_prefix_mse",
           "calibrated_cost_prefix")
SHAPE_METHODS = METHODS[3:]
BETAS = (0., .25, .5, 1., 1.5, 2.)
GAMMAS = (-1., 0., 1.)
COST_CAPS = (.10, .20, .30, .40)
FAILURE_COSTS = (0., 1., 2., 5., 10.)


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def alarm_prediction(prediction, shape, safety_margin):
    """Inference uses current/past predictions and one fixed scalar only."""
    return np.maximum(0., np.asarray(prediction)-np.asarray(shape)-safety_margin)


def exact_outcome(q, failure, h, delay, blackout):
    """Exact O(T log T) first-delivery evaluation over every blackout start.

    Only blackout windows containing the earliest alarm can change first ack.
    Tests compare this implementation with the original exhaustive matrix.
    """
    q = np.asarray(q)
    if len(q) != failure or not 1 <= blackout < failure:
        raise ValueError("Invalid trajectory or blackout")
    alarms = np.flatnonzero(q <= h)+1
    starts = np.arange(1, failure-blackout+2)
    if not len(alarms):
        first = np.full(len(starts), failure+1)
    else:
        first = np.full(len(starts), alarms[0])
        hit = (starts <= alarms[0]) & (alarms[0] < starts+blackout)
        positions = np.searchsorted(alarms, starts[hit]+blackout, side="left")
        padded = np.concatenate((alarms, [failure+1]))
        first[hit] = padded[positions]
    return dict(unsafe=int(np.any(first > failure-delay)),
                waste=float(np.mean(np.maximum(0., failure-(first+delay))/failure)),
                mean_ack=float(np.mean(first)),
                mean_blackout_failure=float(np.mean(first > failure-delay)))


def required_shift(prediction, shape, h, delay, blackout):
    """Smallest real scalar shift, with a representable-safe upward guard.

    In real arithmetic S=-Z(h-f+g) and unsafe iff S>s. Labels defining the
    deadline are used to compute training/calibration scores, never features.
    """
    prediction = np.asarray(prediction, dtype=float)
    shape = np.asarray(shape, dtype=float)
    if prediction.shape != shape.shape or h < 0:
        raise ValueError("Shape mismatch or negative threshold")
    n = len(prediction)-delay
    if not 1 <= blackout < n:
        return float("inf")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(shape)):
        raise ValueError("Non-finite prediction/shape")
    # Use the same subtraction order as deployed inference.
    centered = prediction-shape
    score = -v1.pair_value_gradient(h-centered[:n], blackout)[0]
    def safe(s):
        q = alarm_prediction(prediction, shape, s)
        return v1.pair_value_gradient(h-q[:n], blackout)[0] >= 0
    if safe(score):
        return float(score)
    score = float(np.nextafter(score, np.inf))
    if safe(score):
        return score
    scale = max(1., abs(h), abs(score), float(np.max(np.abs(centered))))
    score = float(np.nextafter(score+4*np.spacing(scale), np.inf))
    if not safe(score):
        raise FloatingPointError("Cannot construct representable safe threshold")
    return score


def calibrate_shift(scores, n_test, epsilon, delta, public):
    """Choose the (n-k+1)th shift score; strict failures are S>s."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0 or np.any(np.isnan(scores)):
        raise ValueError("Empty or NaN scores")
    if public:
        k, allowed, tail = v2.finite_order(len(scores), n_test, epsilon, delta)
    else:
        valid = [j for j in range(1, len(scores)+1)
                 if binom.cdf(j-1, len(scores), epsilon) <= delta]
        k = max(valid) if valid else None
        allowed = None
        tail = float(binom.cdf(k-1, len(scores), epsilon)) if k else None
    result = dict(n=len(scores), n_test=n_test, epsilon=epsilon, delta=delta,
                  order_k=k, exact_rank_tail=tail,
                  allowed_test_failures=allowed,
                  scope="finite_random_split_remainder" if public
                        else "iid_synthetic_engine_population",
                  future_population_certificate=False)
    if k is None:
        return dict(result, certified=False, safety_margin=0., reason="sample_count")
    boundary = float(np.sort(scores)[len(scores)-k])
    if not np.isfinite(boundary):
        return dict(result, certified=False, safety_margin=0., reason="physical_endpoint_infeasible")
    selected = float(np.nextafter(boundary, np.inf))
    result.update(certified=True, safety_margin=selected, reason="certified",
                  future_population_certificate=not public,
                  calibration_failures=int(np.sum(scores > selected)),
                  selected_score=boundary)
    return result


def feature_views(engine, prediction):
    """Feature map uses x and f only, never failure, y, or final lifetime."""
    x = engine.x
    dim = (x.shape[1]-1)//3
    context_indices = [2, 3] if engine.domain == "synthetic" else [0, 1, 2]
    context = x[:, context_indices]
    prefix = np.column_stack((prediction, x[:, :min(dim, 5)],
                 x[:, dim:dim+min(dim, 5)],
                 x[:, 2*dim:2*dim+min(dim, 5)], x[:, -1]))
    return context, prefix


def fit_shapes(groups, predictions, margin):
    """Two residual models, trained on endpoint engines with equal engine mass."""
    contexts, prefixes, targets, weights, ages = [], [], [], [], []
    for e, f in zip(groups["endpoint"], predictions["endpoint"]):
        c, p = feature_views(e, f)
        c, p, y = c[::3], p[::3], (f-e.y)[::3]
        contexts.append(c); prefixes.append(p); targets.append(y)
        weights.append(np.full(len(y), 1./len(y)))
        ages.append(e.x[::3, -1])
    target = np.concatenate(targets)
    weight = np.concatenate(weights); weight *= len(weight)/weight.sum()
    models = {}
    for family, rows in (("context", contexts), ("prefix", prefixes)):
        x = np.concatenate(rows)
        scaler = StandardScaler().fit(x)
        model = Ridge(alpha=20.).fit(scaler.transform(x), target,
                                    sample_weight=weight)
        models[family] = dict(scaler=scaler, model=model)
    age = np.concatenate(ages)
    models["age_mean"] = float(age.mean())
    models["age_scale"] = max(float(age.std()), 1e-8)
    models["baseline_margin"] = margin
    return models


def shape_components(e, prediction, shape_models, h):
    c, p = feature_views(e, prediction)
    context = shape_models["context"]["model"].predict(
        shape_models["context"]["scaler"].transform(c))
    prefix = shape_models["prefix"]["model"].predict(
        shape_models["prefix"]["scaler"].transform(p))
    age = .5*h*np.clip((e.x[:, -1]-shape_models["age_mean"])
                       /shape_models["age_scale"], -6, 6)
    return dict(constant=np.full(len(prediction), shape_models["baseline_margin"]),
                context=context, prefix=prefix, age=age)


def make_shape(components, choice):
    if choice["family"] == "constant":
        return components["constant"].copy()
    return (components["constant"]+choice["beta"]*components[choice["family"]]
            +choice.get("gamma", 0.)*components["age"])


def candidate_shapes():
    candidates = [dict(family="context", beta=1., gamma=0.)]
    for beta in BETAS:
        for gamma in GAMMAS:
            family = "constant" if beta == 0 and gamma == 0 else "prefix"
            candidates.append(dict(family=family, beta=beta, gamma=gamma))
    return candidates


def select_cost_shape(engines, predictions, components, h, delay, blackout):
    """Training-only 2-fold temporary calibration with exact blackout cost.

    Inner maxima are a training heuristic, not a statistical certificate.
    The final calibration engines never enter this candidate search.
    """
    if len(engines) < 4:
        raise ValueError("At least four shape-training engines are required")
    folds = (np.arange(0, len(engines), 2), np.arange(1, len(engines), 2))
    audit = []
    for index, choice in enumerate(candidate_shapes()):
        shapes = [make_shape(c, choice) for c in components]
        scores = np.array([required_shift(f, g, h, delay, blackout)
                           for f, g in zip(predictions, shapes)])
        costs, risks, wastes, scenario = [], [], [], []
        fold_details = []
        for inner, validation in (folds, folds[::-1]):
            offset = float(np.nextafter(np.max(scores[inner]), np.inf))
            observations = [exact_outcome(alarm_prediction(predictions[j], shapes[j], offset),
                              engines[j].failure, h, delay, blackout) for j in validation]
            for o in observations:
                costs.append(o["waste"]+2.*o["mean_blackout_failure"])
                risks.append(o["unsafe"]); wastes.append(o["waste"])
                scenario.append(o["mean_blackout_failure"])
            fold_details.append(dict(inner_ids=[engines[j].root for j in inner],
                validation_ids=[engines[j].root for j in validation],
                temporary_margin=offset))
        complexity = 0 if choice["family"] == "constant" else (
            1+int(choice["beta"] != 0)+int(choice["gamma"] != 0))
        audit.append(dict(index=index, choice=choice, complexity=complexity,
                          objective=float(np.mean(costs)), risk=float(np.mean(risks)),
                          waste=float(np.mean(wastes)),
                          mean_blackout_failure=float(np.mean(scenario)), folds=fold_details))
    selected = min(audit, key=lambda a:(a["objective"], a["complexity"], a["index"]))
    return selected["choice"].copy(), audit


def describe_shape_models(models):
    result = {key:models[key] for key in ("baseline_margin", "age_mean", "age_scale")}
    for family in ("context", "prefix"):
        fitted = models[family]
        result[family] = dict(coef=fitted["model"].coef_.tolist(),
            intercept=float(fitted["model"].intercept_),
            scaler_mean=fitted["scaler"].mean_.tolist(),
            scaler_scale=fitted["scaler"].scale_.tolist())
    return result


def run_one(groups, seed, dataset, root, protocol_sha, quick=False):
    start = time.perf_counter()
    public = dataset != "synthetic"
    h, delay, blackout = (20. if public else 9.), 5, 4
    epsilon = .10 if public else .05
    alpha = .05/(len(METHODS)*(2 if public else 1))
    ids = {split:[e.root for e in engines] for split, engines in groups.items()}
    flat = sum(ids.values(), [])
    if len(flat) != len(set(flat)):
        raise ValueError("Split overlap")
    frozen, baseline_models, margin_audit = v2.fit_endpoints(groups, seed, h, delay, blackout)
    base = baseline_models["base"]
    predictions = {split:[base.predict(e.x) for e in engines]
                   for split, engines in groups.items()}
    shape_models = fit_shapes(groups, predictions, margin_audit["engine"]["margin"])
    components = {split:[shape_components(e, f, shape_models, h)
                         for e, f in zip(engines, predictions[split])]
                  for split, engines in groups.items()}
    cost_choice, search = select_cost_shape(groups["head"], predictions["head"],
                                           components["head"], h, delay, blackout)
    choices = {"calibrated_constant":dict(family="constant", beta=0., gamma=0.),
               "calibrated_context":dict(family="context", beta=1., gamma=0.),
               "calibrated_prefix_mse":dict(family="prefix", beta=1., gamma=0.),
               "calibrated_cost_prefix":cost_choice}
    dimension = frozen["engine"]["head"][0].features.shape[1]
    heads = {"legacy_point_uniform":np.zeros(dimension),
             "engine_uniform":np.zeros(dimension)}
    heads["engine_pair"], history = v1.train_head(frozen["engine"]["head"],
                "pair_softmin", h, delay, blackout, 12 if quick else 65)
    # Freeze models/shape selection before inspecting final calibration scores.
    selection = dict(seed=seed, dataset=dataset, protocol_sha256=protocol_sha,
        split_ids=ids, shape_parameters=describe_shape_models(shape_models),
        selected_shapes=choices, shape_training_search=search,
        baseline_head_parameters={m:t.tolist() for m,t in heads.items()},
        final_calibration_used_for_training=False, test_used_for_selection=False)
    selection_path = root/"results"/f"pht_v3_selection_{dataset}_{seed}.json"
    json_write(selection_path, selection)
    calibrations, scores_by_method = {}, {}
    for method in METHODS:
        if method in SHAPE_METHODS:
            scores = np.array([required_shift(f, make_shape(c, choices[method]), h, delay, blackout)
                for f,c in zip(predictions["cal"], components["cal"])])
            cal = calibrate_shift(scores, len(groups["test"]), epsilon, alpha, public)
        else:
            family = "point" if method == "legacy_point_uniform" else "engine"
            scores = np.array([v1.critical_lambda(e, heads[method], h, delay, blackout)
                              for e in frozen[family]["cal"]])
            if public:
                cal = v2.finite_calibrate(scores, len(groups["test"]), epsilon, alpha)
            else:
                cal = v1.tolerance_calibrate(scores, epsilon, alpha)
                cal.update(scope="iid_synthetic_engine_population",
                           future_population_certificate=bool(cal["certified"]))
                if cal["certified"]:
                    cal["lambda"] = max(0., float(np.nextafter(cal["lambda"], -np.inf)))
        cal["deployment_status"] = "eligible_in_stated_risk_scope" if cal["certified"] else "diagnostic_only"
        calibrations[method] = cal
        scores_by_method[method] = [float(v) if np.isfinite(v) else None for v in scores]
    calibration_path = root/"results"/f"pht_v3_calibration_{dataset}_{seed}.json"
    json_write(calibration_path, dict(seed=seed,dataset=dataset,
        protocol_sha256=protocol_sha,selection_sha256=sha(selection_path),
        calibration=calibrations, scores=scores_by_method,
        all_frozen_before_test_evaluation=True))
    # Test starts here. No model or threshold changes are allowed below.
    rows, results, records_by_method = [], [], {}
    for method in METHODS:
        cal = calibrations[method]
        observations = []
        for j,e in enumerate(groups["test"]):
            if method in SHAPE_METHODS:
                shape = make_shape(components["test"][j], choices[method])
                q = alarm_prediction(predictions["test"][j], shape, cal["safety_margin"])
            else:
                family = "point" if method == "legacy_point_uniform" else "engine"
                q = v1.predict(frozen[family]["test"][j], heads[method], cal["lambda"])
            o = exact_outcome(q, e.failure, h, delay, blackout)
            observations.append(o)
            rows.append(dict(seed=seed,dataset=dataset,root_id=e.root,method=method,
                certified=cal["certified"],certificate_scope=cal["scope"],
                safety_margin=cal.get("safety_margin"),lambda_value=cal.get("lambda"),
                **o))
        records_by_method[method] = observations
        summary = {metric:float(np.mean([o[metric] for o in observations]))
                   for metric in ("unsafe","waste","mean_ack","mean_blackout_failure")}
        summary["risk"] = summary.pop("unsafe")
        summary.update(method=method,test_n=len(observations),
              test_failures=sum(o["unsafe"] for o in observations),calibration=cal,
              cost_sensitivity={str(k):summary["waste"]+k*summary["mean_blackout_failure"]
                                for k in FAILURE_COSTS},
              descriptive_cost_caps={str(cap):bool(cal["certified"] and summary["waste"]<=cap)
                                     for cap in COST_CAPS})
        results.append(summary)
    pairs = [("engine_uniform","legacy_point_uniform"),
             ("calibrated_constant","engine_uniform"),
             ("calibrated_constant","legacy_point_uniform"),
             ("calibrated_context","calibrated_constant"),
             ("calibrated_prefix_mse","calibrated_context"),
             ("calibrated_cost_prefix","calibrated_prefix_mse"),
             ("calibrated_cost_prefix","calibrated_constant")]
    comparisons=[]
    for left,right in pairs:
        for metric in ("unsafe","waste","mean_blackout_failure"):
            delta=np.array([a[metric]-b[metric] for a,b in
                zip(records_by_method[left],records_by_method[right])])
            comparisons.append(dict(left=left,right=right,metric=metric,
                difference=float(delta.mean()),
                paired_test_root_bootstrap95=v1.paired_bootstrap(delta,seed+997,iterations=400),
                uncertainty_scope="conditional on fitted policies; exploratory, not multiplicity adjusted"))
    q0={family:{split:sum(exact_outcome(e.q0,e.failure,h,delay,blackout)["unsafe"]
                             for e in frozen[family][split])
                for split in ("margin","cal","test")}
        for family in ("point","engine")}
    detail=dict(seed=seed,dataset=dataset,protocol_sha256=protocol_sha,
        selection_sha256=sha(selection_path),calibration_sha256=sha(calibration_path),
        split_ids=ids,baseline_margins=margin_audit,q0_failures=q0,
        results=results,comparisons=comparisons,cost_shape_choice=cost_choice,
        baseline_pair_training_history=history,
        sizes={k:len(v) for k,v in groups.items()},
        compute=dict(base_hgbr_fits=1,endpoint_hgbr_fits=2,residual_ridge_fits=2,
                     baseline_pair_steps=12 if quick else 65,
                     shape_candidates=len(search),
                     shape_training_engine_evaluations=2*len(search)*len(groups["head"]),
                     test_engine_policy_evaluations=len(METHODS)*len(groups["test"])),
        parameters=dict(h=h,delay=delay,blackout=blackout,epsilon=epsilon,
                        delta_per_method=alpha),
        cost_cap_scope="descriptive test mean only; no statistical cost certificate",
        public_external_validation=False if public else None,
        elapsed_seconds=time.perf_counter()-start)
    json_write(root/"results"/f"pht_v3_{dataset}_{seed}.json",detail)
    (root/"models").mkdir(exist_ok=True)
    with (root/"models"/f"pht_v3_{dataset}_{seed}.pkl").open("wb") as f:
        pickle.dump(dict(baseline_models=baseline_models,heads=heads,
                         shape_models=shape_models,choices=choices,
                         calibration=calibrations,parameters=detail["parameters"]),f)
    return detail,rows


def aggregate(details):
    results=[]
    for dataset in sorted({d["dataset"] for d in details}):
        for method in METHODS:
            entries=[r for d in details if d["dataset"]==dataset
                     for r in d["results"] if r["method"]==method]
            n=len(entries)
            row=dict(dataset=dataset,method=method,seeds=n,
                     certificates=sum(r["calibration"]["certified"] for r in entries),
                     test_appearances=sum(r["test_n"] for r in entries),
                     test_failures=sum(r["test_failures"] for r in entries))
            for metric in ("risk","waste","mean_blackout_failure"):
                values=np.array([r[metric] for r in entries])
                row[metric]=float(values.mean())
                row[metric+"_seed_sd"]=float(values.std(ddof=1)) if n>1 else None
            row["descriptive_cost_caps"]={str(cap):sum(r["descriptive_cost_caps"][str(cap)] for r in entries)
                                           for cap in COST_CAPS}
            row["cost_sensitivity"]={str(k):float(np.mean([r["cost_sensitivity"][str(k)] for r in entries]))
                                      for k in FAILURE_COSTS}
            results.append(row)
    paired=[]
    for dataset in sorted({d["dataset"] for d in details}):
        ds=[d for d in details if d["dataset"]==dataset]
        keys=[(c["left"],c["right"],c["metric"]) for c in ds[0]["comparisons"]]
        for left,right,metric in keys:
            values=np.array([next(c["difference"] for c in d["comparisons"]
                if (c["left"],c["right"],c["metric"])==(left,right,metric)) for d in ds])
            half=float(student_t.ppf(.975,len(values)-1)*values.std(ddof=1)/math.sqrt(len(values))) if len(values)>1 else None
            paired.append(dict(dataset=dataset,left=left,right=right,metric=metric,
                mean_difference=float(values.mean()),
                seed_t_ci95=[float(values.mean()-half),float(values.mean()+half)] if half is not None else None,
                scope="exploratory seed variation; public splits overlap and are not new independent fleets"))
    return results,paired


def write_report(root,summary,details):
    lines=["PHT v3: 안전 margin 보정과 단절 비용 학습", "",
        "1. 완료 범위",
        "기존 예측기와 실행 의미를 유지하고 일곱 방법을 같은 새 분할에서 비교했다.",
        "새 q=max(0,f-g-s) 정책군은 s를 실수 전체에서 선택하므로 calibration이 더 이른 경보도 선택한다.",
        "g는 endpoint 학습 엔진으로만 학습한다. 최종 calibration은 g 및 shape 선택에 사용하지 않았다.",
        "상수, 현재 운전조건 residual, prefix residual MSE, prefix의 단절 비용 선택을 단계별로 비교했다.",
        "이 파일럿은 HGBR 예측기를 쓰며 원본 3단계 PHT LSTM 재현이 아니다.", "",
        "2. 보장과 계산",
        "엔진 score S=-Z(h-f+g), 실패 사건은 S>s이다. 실제 추론의 부동소수점 경계를 재확인한다.",
        "공개 자료의 family는 seed당 FD002/FD004 × 일곱 방법이며 delta=.05/14이다.",
        "cal80/test40, 허용 실패4에서 k=1, 정확한 rank tail=.0034526961로 delta=.0035714286 이하다.",
        "새 margin은 calibration score의 최댓값 바로 위를 사용한다. 정책군과 학습된 shape가 고정돼 있어 유효한 nested calibration이다.",
        "물리적으로 조기 경보가 불가능하거나 표본이 부족하면 인증하지 않는다.",
        "이 공개 보장은 남은 유한 cohort의 무작위 분할에 대한 것이며 미래 엔진 모집단에 대한 보장이 아니다.",
        "합성은 독립 엔진의 이항 tolerance 보정이다. 동일한 risk/confidence 의미로 baseline도 다시 보정했다.", "",
        "3. 비용 학습과 공정성",
        "prefix shape는 endpoint 자료의 ridge residual을 기본 함수로 사용한다.",
        "head 학습 엔진만 두 fold로 나누어 한 fold의 최대 필요 margin으로 임시 보정하고 다른 fold의 실제 단절 비용을 평가했다.",
        "목적은 waste+2×평균 단절 실패율이며, 이는 학습용으로 사전 고정한 비용비다. 최종 결과에는 0,1,2,5,10 비용비를 모두 남겼다.",
        "19개 고정 shape 후보 중 training 목적이 가장 낮은 것을 선택했다. 내부 보정은 통계적 인증이 아니다.",
        "모든 방법은 같은 엔진 정보 블록을 사용할 수 있지만 학습 계산량은 다르다. 모델별 fit/평가 횟수는 결과 JSON에 있다.",
        "실제 비용은 모든 단절 시작 위치의 평균이다. 위험은 한 위치라도 deadline을 놓치는 엔진 사건이다.",
        "비용 상한은 test 평균에 대한 기술통계만 계산했다. 비용에 대한 통계적 보장이나 배포 승인은 아니다.", "",
        "4. 결과", "dataset | method | certificates | risk | waste | mean_blackout_failure"]
    for r in summary["summary"]:
        lines.append(f"{r['dataset']} | {r['method']} | {r['certificates']}/{r['seeds']} | {r['risk']:.6f} | {r['waste']:.6f} | {r['mean_blackout_failure']:.6f}")
    lines += ["", "5. 대응 차이와 불확실성",json.dumps(summary["paired_seed_comparisons"],ensure_ascii=False,indent=2),
        "", "6. 해석의 한계",
        "보정 실패 방법의 lambda=0 또는 s=0 결과는 진단용이며 인증된 개선으로 세지 않는다.",
        "안전 margin 확장이 인증을 가능하게 해도 조기 정비가 지나치면 유용한 개선이 아니다. 위험과 waste/실패 비용을 함께 판단해야 한다.",
        "공개 CMAPSS 엔진은 이전 버전에서도 접근한 자료다. 새 seed 재분할은 개발 검증이며 새로운 외부 cohort 검증이 아니다.",
        "공개 seed 간 동일 엔진 중복이 있으므로 전체 출현 수를 독립 엔진 수로 해석하지 않는다.",
        "학습된 모델마다 확인한 calibration family의 95% 보장을 모든 seed/연구 방향의 95% 보장으로 확대하지 않는다.",
        "수치 구간은 탐색적이며 여러 성능 비교에 대한 동시 신뢰구간이 아니다.",
        "한 번의 고정 길이 blackout만 평가했다. 여러 단절, 센서 변조, 실제 정비비와 원본 LSTM 외삽은 수행하지 않았다.", "",
        "7. 근거", "원시 기록: results/pht_v3_roots.csv.gz", "동결 선택/보정/모델: results/pht_v3_selection_*.json, results/pht_v3_calibration_*.json, models/pht_v3_*.pkl",
        "https://arxiv.org/abs/2110.01052",
        "https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html",
        "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"]
    (root/"reports"/"pht_v3_analysis_ko.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(root=None,seeds=None,quick=False,include_cmapss=True):
    root=Path(root) if root else Path(__file__).resolve().parents[1]
    for name in ("protocols","results","reports","models"):(root/name).mkdir(parents=True,exist_ok=True)
    seeds=SEEDS if seeds is None else list(seeds)
    sizes=(dict(base=45,margin=30,endpoint=20,head=12,cal=150,test=100) if quick else v2.SIZES.copy())
    protocol=dict(version="3.0",experiment="pht_v3",seeds=seeds,methods=list(METHODS),
        synthetic_sizes=sizes,public_datasets=["FD002","FD004"] if include_cmapss else [],
        public_sizes="base=n_engines-200, margin30,endpoint30,head20,cal80,test40",
        synthetic_risk=.05,public_finite_risk=.10,family_error=.05,
        family_size_synthetic=len(METHODS),family_size_public=2*len(METHODS),
        prefix_betas=BETAS,prefix_gammas=GAMMAS,
        shape_candidates=candidate_shapes(),ridge_alpha=20.,
        shape_training="two-fold max-shift inner calibration; exact blackout waste+2*mean_blackout_failure",
        shape_training_is_certificate=False,baseline_pair_steps=12 if quick else 65,
        cost_caps=COST_CAPS,cost_caps_are_descriptive=True,failure_cost_sensitivity=FAILURE_COSTS,
        public_is_external_validation=False,original_pht_lstm_reproduction=False,
        source_sha256=sha(__file__),baseline_v1_source_sha256=sha(v1.__file__),
        baseline_v2_source_sha256=sha(v2.__file__),
        data_source_sha256={fd:sha(root/"baseline_v2"/"data"/f"train_{fd}.txt")
                           for fd in ("FD002","FD004")} if include_cmapss else {})
    protocol_path=root/"protocols"/"pht_v3_protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Protocol already exists; use a new output root rather than overwriting an evaluated run")
    json_write(protocol_path,protocol)
    digest=sha(protocol_path)
    details,rows=[],[]
    with threadpool_limits(limits=1):
        for seed in seeds:
            for dataset in ["synthetic"]+(["FD002","FD004"] if include_cmapss else []):
                groups=(v1.synthetic_fleet(seed,sizes) if dataset=="synthetic"
                        else v2.public_fleet(root/"baseline_v2"/"data",dataset,seed))
                detail,records=run_one(groups,seed,dataset,root,digest,quick)
                details.append(detail);rows.extend(records)
                print(json.dumps(dict(experiment="pht_v3",seed=seed,dataset=dataset,
                    seconds=round(detail["elapsed_seconds"],2),
                    certified=[r["method"] for r in detail["results"] if r["calibration"]["certified"]]),ensure_ascii=False),flush=True)
    with gzip.open(root/"results"/"pht_v3_roots.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    aggregated,paired=aggregate(details)
    unique={name:len({r["root_id"] for r in rows if r["dataset"]==name})
            for name in {r["dataset"] for r in rows}}
    summary=dict(experiment="pht_v3",version="3.0",seeds=seeds,
        protocol_sha256=digest,summary=aggregated,paired_seed_comparisons=paired,
        independent_test_units=unique,
        rows=len(rows),public_scope="reused public engines, development validation only",
        test_used_to_tune=False,all_policy_calibration_frozen_before_test=True,
        source_sha256=sha(__file__),
        limitations=["Not original PHT LSTM", "Public finite-cohort guarantee is not future-population certification",
                     "Cost-cap counts are descriptive, not cost certificates", "Repeated public splits share engines",
                     "Finite shape-bank selection, not general neural optimization"])
    json_write(root/"results"/"pht_v3_summary.json",summary)
    write_report(root,summary,details)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default=None)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--no-cmapss",action="store_true")
    args=parser.parse_args()
    run(args.root,args.seeds,args.quick,not args.no_cmapss)
