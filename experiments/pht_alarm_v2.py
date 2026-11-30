"""V2: engine-level robust margin and valid finite-cohort calibration.

The v1 alarm semantics, exact separated-pair operator and learned heads remain
unchanged. Only the baseline margin and public-data calibration are repaired.
The original three-stage PHT LSTM is not reproduced by this baseline experiment.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
from scipy.stats import hypergeom
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from experiments import pht_alarm as v1

SEEDS = [131, 157, 181, 211, 241]
METHODS = ("legacy_point_uniform", "engine_uniform", "engine_hard",
           "engine_pair", "engine_window_lse")
SIZES = dict(base=150, margin=120, endpoint=70, head=75, cal=400, test=1000)


def required_margin(prediction, h, delay, blackout):
    """Minimal real margin, with an upward guard only at an unsafe float boundary.

    q0=max(0,f-m) and h>=0 imply q0<=h iff f-m<=h. Thus m_req=max(0,-Z(h-f)).
    Recheck the actually computed q0 before returning: subtraction can round a
    mathematical equality above h. Leave an already safe margin unchanged.
    Failure/deadline labels are used on margin-training engines only.
    """
    if h < 0:
        raise ValueError("A nonnegative alarm threshold is required")
    deadline = len(prediction)-delay
    if not 1 <= blackout < deadline:
        raise ValueError("Invalid delay or blackout for engine")
    prefix = np.asarray(prediction[:deadline], dtype=float)
    score, _ = v1.pair_value_gradient(h-prefix, blackout)
    margin = max(0.0, -score)

    def executed_margin(value):
        q0 = np.maximum(0.0, prefix-value)
        return v1.pair_value_gradient(h-q0, blackout)[0]

    if executed_margin(margin) >= 0:
        return margin
    # The next representable value is the smallest upward guard. A scale-aware
    # fallback covers additional arithmetic rounding without a fixed epsilon.
    guarded = float(np.nextafter(margin, np.inf))
    remaining = executed_margin(guarded)
    if remaining < 0:
        scale = max(1.0, abs(h), abs(guarded), float(np.max(np.abs(prefix))))
        step = max(-remaining, float(np.spacing(scale)))
        guarded = float(np.nextafter(guarded+step, np.inf))
    if not np.isfinite(guarded) or not executed_margin(guarded) >= 0:
        raise FloatingPointError("Unable to produce a finite safe margin")
    return guarded


def finite_order(n_cal, n_test, epsilon, delta):
    """A random calibration subset controls errors in its fixed complement.

    Let L=floor(epsilon*n_test), and R be the full-pool rank of the kth
    calibration score, with independent deterministic tie ordering. More than
    L test scores strictly below B_(k) implies R>k+L. The probability of that
    event is bounded by P[Hypergeom(N,k+L,n_cal)<=k-1]. Ties only reduce strict
    failures. Choose k without inspecting either calibration values or test.

    This is a finite-remainder guarantee, not an IID future-population claim.
    """
    if n_cal < 1 or n_test < 1 or not 0 < epsilon < 1 or not 0 < delta < 1:
        raise ValueError("Invalid finite calibration inputs")
    allowed = int(np.floor(epsilon*n_test+1e-12))
    pool = n_cal+n_test
    valid = [k for k in range(1, n_cal+1)
             if hypergeom.cdf(k-1, pool, k+allowed, n_cal) <= delta]
    if not valid:
        return None, allowed, None
    k = max(valid)
    tail = float(hypergeom.cdf(k-1, pool, k+allowed, n_cal))
    return k, allowed, tail


def finite_calibrate(scores, n_test, epsilon, delta):
    scores = np.asarray(scores, dtype=float)
    k, allowed, tail = finite_order(len(scores), n_test, epsilon, delta)
    common = dict(scope="finite_random_split_remainder", n=len(scores),
                  n_test=n_test, epsilon=epsilon, delta=delta,
                  allowed_test_failures=allowed, order_k=k, exact_rank_tail=tail,
                  future_population_certificate=False)
    if k is None:
        return dict(common, certified=False, **{"lambda": 0.0}, reason="sample_count")
    boundary = float(np.sort(scores)[k-1])
    feasible = bool(np.isfinite(boundary) and boundary >= 0)
    # One ULP inside the selected bound prevents floating-point threshold flips.
    lam = max(0., float(np.nextafter(min(boundary, 1.), -np.inf))) if feasible else 0.
    return dict(common, certified=feasible, **{"lambda": lam},
                reason="finite_cohort_certified" if feasible else "lower_endpoint_infeasible",
                calibration_failures=int(np.sum(scores < lam)))


def public_fleet(data_dir, fd, seed):
    """All learning precedes a simple random split of the remaining 120 engines."""
    values = np.loadtxt(Path(data_dir)/f"train_{fd}.txt")
    unit_ids = np.unique(values[:, 0]).astype(int)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(fd[-1]), 2026]))
    unit_ids = rng.permutation(unit_ids)
    base_n = len(unit_ids)-200
    if base_n < 30:
        raise ValueError("Insufficient public engine count")
    sizes = dict(base=base_n, margin=30, endpoint=30, head=20, cal=80, test=40)
    groups, cursor = {}, 0
    for split, n in sizes.items():
        engines = []
        for unit in unit_ids[cursor:cursor+n]:
            rows = values[values[:, 0] == unit]
            elapsed = rows[:, 1].astype(int)
            if not np.array_equal(elapsed, np.arange(1, len(rows)+1)):
                raise ValueError("Missing cycles")
            # FD002/FD004 have varying operational conditions. All 3 settings
            # and 21 sensors are observable and retained in the base predictor.
            features = v1.causal_features(rows[:, 2:])
            engines.append(v1.Engine(f"{fd}:{unit}", features,
                                     (elapsed[-1]-elapsed).astype(float),
                                     int(elapsed[-1]), fd))
        groups[split] = engines
        cursor += n
    assert cursor == len(unit_ids)
    return groups


def fit_endpoints(groups, seed, h, delay, blackout):
    """Same base predictor, label access and model capacity for both margins."""
    x = np.concatenate([e.x[::3] for e in groups["base"]])
    y = np.concatenate([e.y[::3] for e in groups["base"]])
    base = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=15,
                                        learning_rate=.08, l2_regularization=1.,
                                        random_state=seed).fit(x, y)
    margins_pred = [base.predict(e.x) for e in groups["margin"]]
    point_error = np.concatenate([fp-e.y for fp, e in zip(margins_pred, groups["margin"])])
    requirements = np.array([required_margin(fp, h, delay, blackout) for fp in margins_pred])
    margin_values = {"point": max(0., float(np.quantile(point_error, .9))),
                     "engine": float(requirements.max())}
    endpoint_x = np.concatenate([e.x[::3] for e in groups["endpoint"]])
    endpoint_y = np.concatenate([e.y[::3] for e in groups["endpoint"]])
    predictions = {split: [base.predict(e.x) for e in engines]
                   for split, engines in groups.items()}
    frozen, models, training = {}, {}, {}
    for name, margin in margin_values.items():
        eq0 = np.maximum(0., base.predict(endpoint_x)-margin)
        targets = endpoint_y-eq0
        residual = HistGradientBoostingRegressor(max_iter=45, max_leaf_nodes=9,
                    learning_rate=.08, l2_regularization=2., random_state=seed+1).fit(endpoint_x, targets)
        temporary = {}
        for split, engines in groups.items():
            temporary[split] = []
            for e, fp in zip(engines, predictions[split]):
                q0 = np.maximum(0., fp-margin)
                rp = np.maximum(0., residual.predict(e.x))
                dim = (e.x.shape[1]-1)//3
                observed = np.column_stack((e.x[:, :min(dim, 5)],
                           e.x[:, dim:dim+min(dim, 5)], fp, rp))
                temporary[split].append((e, observed, q0, rp))
        scaler = StandardScaler().fit(np.concatenate([row[1] for row in temporary["head"]]))
        frozen[name] = {
            split: [v1.FrozenEngine(e.root,
                       np.column_stack((np.ones(len(e.y)), np.clip(scaler.transform(obs), -6, 6))),
                       q0, rp, e.failure, e.domain)
                    for e, obs, q0, rp in rows]
            for split, rows in temporary.items()}
        models[name] = dict(residual=residual, scaler=scaler, margin=margin)
        training[name] = dict(margin=margin, signed_negative_fraction=float(np.mean(targets < 0)))
    training["engine_requirement"] = dict(n=len(requirements), minimum=float(requirements.min()),
           median=float(np.median(requirements)), maximum=float(requirements.max()),
           q90=float(np.quantile(requirements, .9)), selection="maximum on margin training engines",
           is_statistical_certificate=False)
    return frozen, dict(base=base, endpoint_models=models), training


def run_one(groups, seed, dataset, output_dir, quick=False):
    started = time.perf_counter()
    synthetic = dataset == "synthetic"
    h, delay, blackout = (9. if synthetic else 20.), 5, 4
    epsilon = .05 if synthetic else .10
    alpha = .05/5 if synthetic else .05/10
    frozen, models, training = fit_endpoints(groups, seed, h, delay, blackout)
    dimension = frozen["engine"]["head"][0].features.shape[1]
    heads = {"legacy_point_uniform": np.zeros(dimension), "engine_uniform": np.zeros(dimension)}
    histories = {}
    mapping = {"engine_hard": "hard_margin", "engine_pair": "pair_softmin",
               "engine_window_lse": "window_lse"}
    for method, trainer in mapping.items():
        theta, history = v1.train_head(frozen["engine"]["head"], trainer,
                                      h, delay, blackout, 12 if quick else 65)
        heads[method], histories[method] = theta, history

    calibrations = {}
    cal_scores = {}
    # All heads and all calibration thresholds are frozen before test scoring.
    for method in METHODS:
        family = "point" if method == "legacy_point_uniform" else "engine"
        scores = np.array([v1.critical_lambda(e, heads[method], h, delay, blackout)
                           for e in frozen[family]["cal"]])
        if synthetic:
            calibrated = v1.tolerance_calibrate(scores, epsilon, alpha)
            calibrated["scope"] = "iid_synthetic_engine_population"
            calibrated["future_population_certificate"] = bool(calibrated["certified"])
            if calibrated["certified"]:
                calibrated["lambda"] = max(0., float(np.nextafter(calibrated["lambda"], -np.inf)))
        else:
            calibrated = finite_calibrate(scores, len(groups["test"]), epsilon, alpha)
        calibrated["deployment_status"] = "eligible_in_stated_scope" if calibrated["certified"] else "diagnostic_only_no_deployment"
        calibrations[method] = calibrated
        cal_scores[method] = [float(v) if np.isfinite(v) else None for v in scores]

    outcomes, rows, results = {}, [], []
    for method in METHODS:
        family = "point" if method == "legacy_point_uniform" else "engine"
        theta, calibrated = heads[method], calibrations[method]
        lam = calibrated["lambda"]
        records = [v1.actual_alarm_outcome(v1.predict(e, theta, lam), e.failure,
                                         h, delay, blackout) for e in frozen[family]["test"]]
        outcomes[method] = records
        harms = np.array([r["unsafe"] for r in records])
        costs = np.array([r["waste"] for r in records])
        for e, r in zip(frozen[family]["test"], records):
            rows.append(dict(seed=seed, dataset=dataset, root_id=e.root, method=method,
                             margin_family=family, lambda_value=lam,
                             certified=calibrated["certified"], certificate_scope=calibrated["scope"], **r))
        results.append(dict(method=method, calibration=calibrated, test_n=len(records),
                            test_failures=int(harms.sum()), risk=float(harms.mean()),
                            risk_upper95=v1.cp_upper(int(harms.sum()), len(harms)) if synthetic else None,
                            waste=float(costs.mean()), theta=theta.tolist()))

    comparisons = []
    for left, right in (("engine_uniform", "legacy_point_uniform"),
                        ("engine_pair", "engine_uniform"),
                        ("engine_pair", "engine_hard"),
                        ("engine_pair", "engine_window_lse")):
        for metric in ("unsafe", "waste"):
            difference = np.array([a[metric]-b[metric] for a,b in zip(outcomes[left], outcomes[right])])
            comparisons.append(dict(left=left, right=right, metric=metric,
                                    difference=float(difference.mean()),
                                    conditional_root_bootstrap95=v1.paired_bootstrap(difference, seed+313),
                                    scope="fixed fitted policy, fixed finite dataset" if not synthetic else "fixed fitted policy"))
    q0_diagnostics = {}
    for name in ("point", "engine"):
        for split in ("margin", "cal", "test"):
            es = frozen[name][split]
            fails = [v1.actual_alarm_outcome(e.q0,e.failure,h,delay,blackout)["unsafe"] for e in es]
            q0_diagnostics[f"{name}_{split}"] = dict(n=len(es), failures=int(sum(fails)), risk=float(np.mean(fails)))
    roots = {key:[e.root for e in val] for key,val in groups.items()}
    identifiers = sum(roots.values(), [])
    assert len(set(identifiers)) == len(identifiers), "Split leakage"
    detail = dict(seed=seed, dataset=dataset, training=training, split_ids=roots,
                  results=results, comparisons=comparisons, calibration_scores=cal_scores,
                  q0_diagnostics=q0_diagnostics, histories=histories,
                  parameters=dict(h=h, delay=delay, blackout=blackout, epsilon=epsilon,
                                  delta_per_method=alpha),
                  elapsed_seconds=time.perf_counter()-started,
                  test_used_to_select_model=False,
                  public_scope="finite randomly held-out cohort only" if not synthetic else None)
    (output_dir/f"pht_alarm_v2_{dataset}_seed{seed}.json").write_text(json.dumps(detail, indent=2, allow_nan=False))
    model_dir = output_dir.parent/"models"; model_dir.mkdir(exist_ok=True)
    with (model_dir/f"pht_alarm_v2_{dataset}_seed{seed}.pkl").open("wb") as file:
        pickle.dump(dict(**models, heads=heads, calibration=calibrations, parameters=detail["parameters"]),file)
    return detail, rows


def run(output_dir, seeds=None, quick=False, include_cmapss=True):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    seeds = SEEDS if seeds is None else list(seeds)
    sizes = dict(base=45,margin=30,endpoint=20,head=12,cal=150,test=100) if quick else SIZES
    protocol = dict(version="2.0", experiment="pht_alarm_v2", seeds=seeds, synthetic_sizes=sizes,
                    methods=METHODS, head_steps=12 if quick else 65,
                    changes=["engine-level required margin on independent training engines",
                             "finite random remainder calibration for public fleets"],
                    preserved=["v1 causal features, predictor family, residual endpoint fitting",
                               "v1 head objectives and temperatures, blackout semantics and exact evaluation"],
                    public_datasets=["FD002","FD004"] if include_cmapss else [],
                    public_test_count=40,public_calibration_count=80,
                    synthetic_risk=.05,public_finite_risk=.10,
                    confidence_scope="per seed: 5 synthetic methods; separately 10 public method/dataset pairs",
                    public_calibration="Hypergeometric finite order bound; no IID future population claim",
                    sources=["https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
                             "https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm"],
                    selection_rule="maximum training-engine required margin; no test tuning",
                    original_pht_lstm_reproduction=False)
    raw=(json.dumps(protocol,sort_keys=True,indent=2)+"\n").encode()
    (output_dir/"pht_alarm_v2_protocol.json").write_bytes(raw)
    digest=hashlib.sha256(raw).hexdigest()
    details, records = [], []
    data_dir=Path(__file__).resolve().parents[1]/"data"
    for seed in seeds:
        names=["synthetic"]+(["FD002","FD004"] if include_cmapss else [])
        for name in names:
            groups=v1.synthetic_fleet(seed,sizes) if name=="synthetic" else public_fleet(data_dir,name,seed)
            detail, rows=run_one(groups,seed,name,output_dir,quick)
            details.append(detail);records.extend(rows)
            print(json.dumps(dict(experiment="pht_alarm_v2",seed=seed,dataset=name,
                 seconds=round(detail["elapsed_seconds"],2),
                 certified=[r["method"] for r in detail["results"] if r["calibration"]["certified"]])),flush=True)
    with gzip.open(output_dir/"pht_alarm_v2_roots.csv.gz","wt",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    aggregate=[]
    for name in sorted(set(d["dataset"] for d in details)):
        for method in METHODS:
            rs=[r for d in details if d["dataset"]==name for r in d["results"] if r["method"]==method]
            aggregate.append(dict(dataset=name,method=method,seeds=len(rs),
                  certificates=sum(r["calibration"]["certified"] for r in rs),
                  risk=float(np.mean([r["risk"] for r in rs])),
                  waste=float(np.mean([r["waste"] for r in rs])),
                  risk_seed_sd=float(np.std([r["risk"] for r in rs],ddof=1)) if len(rs)>1 else 0.,
                  waste_seed_sd=float(np.std([r["waste"] for r in rs],ddof=1)) if len(rs)>1 else 0.,
                  test_n_per_seed=rs[0]["test_n"]))
    summary=dict(experiment="pht_alarm_v2",version="2.0",protocol_sha256=digest,
          seeds=seeds,summary=aggregate,
          preserved_baseline="V1 algorithm rerun on same fresh v2 engines; historic v1 files unchanged",
          limitations=["Separate baseline predictor, not original PHT LSTM",
                       "Public guarantee covers randomly held-out finite engines only",
                       "Public repeated splits reuse engines; no pooling as independent new engines",
                       "Training first-alarm utility remains a no-blackout smooth surrogate",
                       "An uncertified lambda-zero evaluation is diagnostic only"],
          artifacts=["pht_alarm_v2_protocol.json","pht_alarm_v2_roots.csv.gz"])
    (output_dir/"pht_alarm_v2_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    report_dir=output_dir.parent/"reports";report_dir.mkdir(exist_ok=True)
    text=["PHT v2: 설계와 재검증", "기존 결과와 모델은 보존하고 새 seed에서 같은 기준 예측기로 비교했다.",
          "기본 margin을 시점 오차 90% 분위수에서 엔진별 필요 margin의 training 최대값으로 바꿨다.",
          "필요 margin=max(0,-Z(h-f)); 고장시점은 margin 학습/보정/평가 라벨로만 사용한다.",
          "나머지 head 손실과 기본 예측기 용량은 유지해 margin 변경의 영향을 분리했다.",
          "합성은 독립 엔진 모집단의 이항 순서통계 보정이다.",
          "공개 자료는 v1에서 사용하지 않은 FD002/FD004의 완전 training 궤적이다.",
          "공개 자료의 보장은 calibration 80과 test 40의 무작위 분할로 남은 유한 cohort에만 적용한다.",
          "이 보장은 미래 엔진 모집단이나 현장 안전성 인증이 아니다.",
          "5개 방법과 두 공개 하위 자료의 family에 Bonferroni를 적용한다.",
          "최종 test를 보고 margin, seed, penalty를 다시 정하지 않았다.",
          json.dumps(aggregate,ensure_ascii=False,indent=2),
          "정확한 위험·비용과 실패한 인증도 모두 보존했다. 원본 PHT 성능 재현으로 해석하지 않는다.",
          "출처: data/source_manifest_v2.json 및 results/pht_alarm_v2_*.json"]
    (report_dir/"pht_alarm_v2_notes.txt").write_text("\n".join(text),encoding="utf-8")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output-dir",default="results")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--quick",action="store_true");parser.add_argument("--no-cmapss",action="store_true")
    args=parser.parse_args();run(args.output_dir,args.seeds,args.quick,not args.no_cmapss)
