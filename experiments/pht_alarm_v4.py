"""PHT v4: centered bounded heads under the unchanged v3 alarm protocol.

The main experiment uses repeated threshold-triggered transmission, not a
latched alarm. Consequently its exact score is the existing separated-pair
score. A prefix score is implemented only for an explicitly latched protocol.
This remains an HGBR postprediction pilot, not the original PHT LSTM.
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
from scipy.optimize import minimize
from scipy.stats import binom, hypergeom, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments import pht_alarm as v1
from experiments import pht_alarm_v2 as v2
from experiments import pht_alarm_v3 as v3

SEEDS = [701, 709, 719, 727, 733]
METHODS = ("constant", "v3_cost_prefix", "centered_mse", "centered_cost")
MAIN_PROTOCOL = "repeated_threshold"
PAIR_COMPARISONS = (("centered_mse", "constant"),
                    ("centered_cost", "centered_mse"),
                    ("centered_cost", "v3_cost_prefix"),
                    ("centered_cost", "constant"),
                    ("v3_cost_prefix", "constant"))


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_tail(n_cal, n_test, allowed_test, allowed_cal):
    """Strict exceedance rank tail; allowed_cal=j corresponds to k=j+1."""
    if min(n_cal, n_test) < 1 or min(allowed_test, allowed_cal) < 0:
        raise ValueError("Invalid counts")
    if allowed_test >= n_test or allowed_cal >= n_cal:
        raise ValueError("Allowed failures must be below sample sizes")
    return float(hypergeom.cdf(allowed_cal, n_cal+n_test,
                              allowed_cal+allowed_test+1, n_cal))


def explicit_finite_tail(n_cal, n_test, allowed_test, allowed_cal):
    total = allowed_cal+allowed_test+1
    denominator = math.comb(n_cal+n_test, total)
    numerator = sum(math.comb(n_cal, k)*math.comb(n_test, total-k)
                    for k in range(allowed_cal+1)
                    if 0 <= total-k <= n_test and k <= n_cal)
    return numerator/denominator


def latched_ack_table(failure, blackout):
    if not 1 <= blackout < failure:
        raise ValueError("Invalid blackout")
    starts = np.arange(1, failure-blackout+2)[:, None]
    times = np.arange(1, failure+1)[None, :]
    return np.where((starts <= times) & (times < starts+blackout),
                    starts+blackout, times).astype(float)


def prefix_required_shift(prediction, shape, h, deadline, ack_table,
                          protocol="latched", e_ack=0., e_deadline=0.,
                          nonnegative=False):
    """Exact real-arithmetic prefix score for a latched, exogenous ACK map.

    Timing errors must be simultaneous deterministic bounds. A conservative
    infinite result is 'not certifiable under timing bounds', not necessarily
    physical impossibility. This routine rejects the v3 protocol explicitly.
    """
    if protocol != "latched":
        raise ValueError("Prefix compression requires a latched alarm")
    f, g, ack = map(lambda x: np.asarray(x, dtype=float),
                    (prediction, shape, ack_table))
    if (f.ndim != 1 or f.shape != g.shape or ack.ndim != 2 or
            ack.shape[1] != len(f) or h < 0 or min(e_ack, e_deadline) < 0):
        raise ValueError("Invalid prefix inputs")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(g))
            and np.all(np.isfinite(ack))):
        raise ValueError("Nonfinite inputs")
    if np.any(np.diff(ack, axis=1) < 0):
        raise ValueError("ACK map must be nondecreasing in alarm start")
    safe = ack+e_ack <= deadline-e_deadline
    if np.any(~np.any(safe, axis=1)):
        reason = "not_certifiable_under_timing_bounds" if e_ack+e_deadline else "no_safe_alarm_start"
        return dict(score=float("inf"), last_safe_index=0, reason=reason)
    latest = np.max(np.where(safe, np.arange(1, len(f)+1)[None, :], 0), axis=1)
    last = int(np.min(latest))
    score = float(np.min((f-g-h)[:last]))
    if nonnegative:
        score = max(0., score)
    # Match deployed subtraction order at floating-point ties.
    def safe(value):
        return bool(np.any(v3.alarm_prediction(f, g, value)[:last] <= h))
    if not safe(score):
        score = float(np.nextafter(score, np.inf))
    if not safe(score):
        scale = max(1., abs(h), abs(score), float(np.max(np.abs(f-g))))
        score = float(np.nextafter(score+4*np.spacing(scale), np.inf))
    if not safe(score):
        raise FloatingPointError("Cannot construct a representable-safe prefix score")
    return dict(score=score, last_safe_index=last, reason="finite")


def latched_outcome(q, failure, h, delay, blackout):
    q = np.asarray(q, dtype=float)
    if len(q) != failure:
        raise ValueError("Trajectory length mismatch")
    alarms = np.flatnonzero(q <= h)
    table = latched_ack_table(failure, blackout)
    first = table[:, alarms[0]] if len(alarms) else np.full(len(table), failure+1.)
    return dict(unsafe=int(np.any(first > failure-delay)),
                waste=float(np.mean(np.maximum(0., failure-(first+delay))/failure)),
                mean_ack=float(np.mean(first)),
                mean_blackout_failure=float(np.mean(first > failure-delay)))


def engine_mean(arrays):
    return np.mean([np.mean(a, axis=0) for a in arrays], axis=0)


def basis_features(engine, prediction, components, h, age_mean, age_scale):
    """Three past-only basis signals; no PHT LSTM output is available here."""
    f = np.asarray(prediction)
    lag = np.maximum(np.arange(len(f))-5, 0)
    return np.column_stack((components["prefix"]/h,
                            (f-f[lag])/h,
                            (engine.x[:, -1]-age_mean)/age_scale))


def centered_values(bases, theta, bound, center_bases):
    center = float(engine_mean([np.tanh(x@theta) for x in center_bases]))
    return [bound/2*(np.tanh(x@theta)-center) for x in bases], center


def fit_centered_mse(bases, engines, predictions, bound):
    residuals = [f-e.y for e, f in zip(engines, predictions)]
    residual_mean = float(engine_mean(residuals))
    targets = [r-residual_mean for r in residuals]

    def objective(theta):
        values, _ = centered_values(bases, theta, bound, bases)
        loss = np.mean([np.mean((g-y)**2) for g, y in zip(values, targets)])
        return float(loss/(bound*bound)+1e-4*np.dot(theta, theta))

    fitted = minimize(objective, np.array([1., 0., 0.]), method="L-BFGS-B",
                      bounds=[(-4., 4.)]*3,
                      options=dict(maxiter=40, ftol=1e-10, maxls=20))
    return fitted.x, dict(success=bool(fitted.success), message=str(fitted.message),
                         nfev=int(fitted.nfev), objective=float(fitted.fun),
                         residual_center=residual_mean)


def shape_objective(shapes, engines, predictions, h, delay, blackout):
    """Two train-only folds, exact scores and executed alarm cost.

    The inner maximum is a training heuristic, not a calibration certificate.
    All 19 learned-head candidates use this same frozen objective definition.
    """
    if len(engines) < 4:
        raise ValueError("Too few shape-training engines")
    folds = (np.arange(0, len(engines), 2), np.arange(1, len(engines), 2))
    scores = np.array([v3.required_shift(f, g, h, delay, blackout)
                       for f, g in zip(predictions, shapes)])
    outcomes, details = [], []
    for inner, validation in (folds, folds[::-1]):
        shift = float(np.nextafter(np.max(scores[inner]), np.inf))
        if not np.isfinite(shift):
            return dict(objective=1e6, waste=1., risk=1., mean_blackout_failure=1.,
                        folds=[], reason="training_endpoint_infeasible")
        out = [v3.exact_outcome(v3.alarm_prediction(predictions[j], shapes[j], shift),
                               engines[j].failure, h, delay, blackout) for j in validation]
        outcomes.extend(out)
        details.append(dict(inner_ids=[engines[j].root for j in inner],
                            validation_ids=[engines[j].root for j in validation],
                            temporary_shift=shift))
    waste = float(np.mean([o["waste"] for o in outcomes]))
    failure = float(np.mean([o["mean_blackout_failure"] for o in outcomes]))
    return dict(objective=waste+2*failure, waste=waste,
                risk=float(np.mean([o["unsafe"] for o in outcomes])),
                mean_blackout_failure=failure, folds=details, reason="evaluated")


def optimize_centered(theta0, basis_head, basis_center, engines, predictions,
                      bound, margin, h, delay, blackout, seed):
    """Nineteen exact candidate evaluations, matching the v3 bank size.

    Two coordinate rounds use six signed moves each; five prespecified random
    proposals complete the budget. Selection is entirely within training data.
    """
    audit = []

    def evaluate(theta, label):
        theta = np.clip(np.asarray(theta, dtype=float), -4., 4.)
        residuals, center = centered_values(basis_head, theta, bound, basis_center)
        rec = shape_objective([margin+r for r in residuals], engines, predictions,
                              h, delay, blackout)
        rec.update(index=len(audit), theta=theta.tolist(), center=center, label=label)
        audit.append(rec)
        return rec

    evaluate(theta0, "mse_anchor")
    evaluate(np.zeros(3), "constant")
    for step in (.6, .25):
        anchor = np.array(min(audit, key=lambda r:(r["objective"], r["index"]))["theta"])
        for axis in range(3):
            for sign in (-1, 1):
                move = np.zeros(3); move[axis] = sign*step
                evaluate(anchor+move, f"coordinate_{step}_{axis}_{sign}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 404]))
    anchor = np.array(min(audit, key=lambda r:(r["objective"], r["index"]))["theta"])
    for i in range(5):
        evaluate(anchor+.4*rng.normal(size=3), f"fixed_random_{i}")
    best = min(audit, key=lambda r:(r["objective"], r["index"]))
    assert len(audit) == 19
    return np.array(best["theta"]), audit


def cost_upper_bound(differences, delta, public, n_test):
    """Hoeffding upper bound for [-1,1] paired waste differences.

    IID scope: population expected difference. Public scope: finite held-out
    test mean, from a simple-random cost sample of the remaining cost+test pool,
    conditional on the trained and calibrated policies. No population claim.
    """
    x = np.asarray(differences, dtype=float)
    if not len(x) or np.any(np.abs(x) > 1+1e-12) or not 0 < delta < 1:
        raise ValueError("Invalid bounded sample")
    factor = (len(x)+n_test)/n_test if public else 1.
    radius = factor*np.sqrt(2*np.log(1/delta)/len(x))
    return dict(n=len(x), mean=float(np.mean(x)), upper=float(min(1., np.mean(x)+radius)),
                radius=float(radius), delta=delta,
                scope="finite_cost_plus_test_remainder_mean" if public else "iid_population_expected_waste",
                cost_and_risk_joint_confidence_at_least=.90)


def public_groups(data_dir, fd, seed):
    """v3 sizes plus 20 untouched cost engines; base training loses 20 units."""
    values = np.loadtxt(Path(data_dir)/f"train_{fd}.txt")
    ids = np.unique(values[:, 0]).astype(int)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(fd[-1]), 2026]))
    ids = rng.permutation(ids)
    sizes = dict(base=len(ids)-220, margin=30, endpoint=30, head=20,
                 cal=80, cost=20, test=40)
    if sizes["base"] < 20:
        raise ValueError("Insufficient engines")
    groups, cursor = {}, 0
    for split, n in sizes.items():
        engines = []
        for unit in ids[cursor:cursor+n]:
            rows = values[values[:, 0] == unit]
            elapsed = rows[:, 1].astype(int)
            if not np.array_equal(elapsed, np.arange(1, len(rows)+1)):
                raise ValueError("Missing cycles")
            engines.append(v1.Engine(f"{fd}:{unit}", v1.causal_features(rows[:, 2:]),
                                     (elapsed[-1]-elapsed).astype(float), int(elapsed[-1]), fd))
        groups[split] = engines; cursor += n
    assert cursor == len(ids)
    return groups


def run_one(groups, seed, dataset, output, protocol_sha):
    started = time.perf_counter()
    public = dataset != "synthetic"
    h, delay, blackout = (20. if public else 9.), 5, 4
    epsilon = .1 if public else .05
    risk_delta = .05/(len(METHODS)*(2 if public else 1))
    cost_delta = .05/(2 if public else 1)
    ids = {split:[e.root for e in es] for split, es in groups.items()}
    all_ids = sum(ids.values(), [])
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Engine split overlap")
    x = np.concatenate([e.x[::3] for e in groups["base"]])
    y = np.concatenate([e.y[::3] for e in groups["base"]])
    base = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=15,
                learning_rate=.08, l2_regularization=1., random_state=seed).fit(x, y)
    # Prediction does not inspect held-out labels. Shapes, thresholds, and model
    # choices are frozen at the documented boundaries below.
    predictions = {split:[base.predict(e.x) for e in es] for split, es in groups.items()}
    margin = max(v2.required_margin(f, h, delay, blackout) for f in predictions["margin"])
    shape_models = v3.fit_shapes(groups, predictions, margin)
    components = {split:[v3.shape_components(e, f, shape_models, h)
                          for e, f in zip(es, predictions[split])] for split, es in groups.items()}
    old_choice, old_search = v3.select_cost_shape(groups["head"], predictions["head"],
                             components["head"], h, delay, blackout)
    ages = [e.x[:, -1] for e in groups["endpoint"]]
    age_mean = float(engine_mean(ages))
    age_scale = max(float(np.sqrt(engine_mean([(a-age_mean)**2 for a in ages]))), 1e-8)
    bases = {split:[basis_features(e, f, c, h, age_mean, age_scale)
                    for e, f, c in zip(es, predictions[split], components[split])]
             for split, es in groups.items()}
    bound = 2*h
    theta_mse, mse_fit = fit_centered_mse(bases["endpoint"], groups["endpoint"],
                                        predictions["endpoint"], bound)
    theta_cost, search = optimize_centered(theta_mse, bases["head"], bases["endpoint"],
                            groups["head"], predictions["head"], bound, margin,
                            h, delay, blackout, seed)
    shape_by_method = {method:{} for method in METHODS}
    centers = {}
    for split, es in groups.items():
        shape_by_method["constant"][split] = [np.full(len(f), margin) for f in predictions[split]]
        shape_by_method["v3_cost_prefix"][split] = [v3.make_shape(c, old_choice) for c in components[split]]
        for method, theta in (("centered_mse", theta_mse), ("centered_cost", theta_cost)):
            values, center = centered_values(bases[split], theta, bound, bases["endpoint"])
            shape_by_method[method][split] = [margin+r for r in values]
            centers[method] = center
    parameters = dict(h=h, delay=delay, blackout=blackout, epsilon=epsilon,
                      bound=bound, margin=margin, age_mean=age_mean, age_scale=age_scale,
                      risk_delta_per_path=risk_delta, cost_delta_per_comparison=cost_delta,
                      theta_mse=theta_mse.tolist(), theta_cost=theta_cost.tolist(),
                      center=centers, alarm_protocol=MAIN_PROTOCOL,
                      signed_final_shift=True, cost_switch_margin=.005)
    selection = dict(seed=seed, dataset=dataset, protocol_sha256=protocol_sha,
         parameters=parameters, split_ids=ids, old_choice=old_choice,
         old_shape_search=old_search, centered_cost_search=search, mse_fit=mse_fit,
         shape_models=v3.describe_shape_models(shape_models),
         final_calibration_used_for_training=False, cost_used_for_training=False,
         test_used_for_selection=False, frozen_before_calibration=True)
    selection_path = output/"results"/f"selection_{dataset}_{seed}.json"
    json_write(selection_path, selection)
    calibrations, scores = {}, {}
    for method in METHODS:
        sc = np.array([v3.required_shift(f, g, h, delay, blackout)
               for f, g in zip(predictions["cal"], shape_by_method[method]["cal"])])
        cal = v3.calibrate_shift(sc, len(groups["test"]), epsilon, risk_delta, public)
        calibrations[method] = cal
        scores[method] = [float(s) if np.isfinite(s) else None for s in sc]
    calibration_path = output/"results"/f"calibration_{dataset}_{seed}.json"
    json_write(calibration_path, dict(calibrations=calibrations, scores=scores,
                  protocol_sha256=protocol_sha, selection_sha256=sha(selection_path),
                  score_protocol="exact_separated_pair_repeated_threshold"))
    records, rows = {}, []
    # Independent cost sample selects only between the already calibrated
    # centered-cost head and constant. No refit follows this block.
    for split in ("cost", "test"):
        if split == "test":
            cost_a = records[("cost", "centered_cost")]
            cost_b = records[("cost", "constant")]
            gate = cost_upper_bound([a["waste"]-b["waste"] for a,b in zip(cost_a,cost_b)],
                                    cost_delta, public, len(groups["test"]))
            gate["passes"] = bool(gate["upper"] <= -.005 and
                                  calibrations["centered_cost"]["certified"] and
                                  calibrations["constant"]["certified"])
            selected = "centered_cost" if gate["passes"] else (
                "constant" if calibrations["constant"]["certified"] else None)
            gate.update(selected_method=selected, model_refit_after_calibration=False)
            json_write(output/"results"/f"cost_selection_{dataset}_{seed}.json", dict(
                gate=gate, selection_sha256=sha(selection_path),
                calibration_sha256=sha(calibration_path), frozen_before_test=True))
        for method in METHODS:
            cal = calibrations[method]
            out = []
            for e, f, g in zip(groups[split], predictions[split], shape_by_method[method][split]):
                q = v3.alarm_prediction(f, g, cal["safety_margin"])
                obs = v3.exact_outcome(q, e.failure, h, delay, blackout)
                out.append(obs)
                rows.append(dict(seed=seed, dataset=dataset, split=split, root_id=e.root,
                         method=method, certified=cal["certified"],
                         safety_margin=cal["safety_margin"], **obs))
            records[(split, method)] = out
    results = []
    for method in METHODS:
        out = records[("test", method)]
        row = dict(method=method, test_n=len(out),
                   test_failures=sum(o["unsafe"] for o in out), calibration=calibrations[method])
        row.update({name:float(np.mean([o[key] for o in out])) for name,key in
                    (("risk","unsafe"), ("waste","waste"),
                     ("mean_blackout_failure","mean_blackout_failure"), ("mean_ack","mean_ack"))})
        results.append(row)
    comparisons = []
    for left, right in PAIR_COMPARISONS:
        for metric in ("unsafe", "waste", "mean_blackout_failure"):
            diff = [a[metric]-b[metric] for a,b in zip(records[("test",left)], records[("test",right)])]
            comparisons.append(dict(left=left, right=right, metric=metric,
                                    difference=float(np.mean(diff))))
    centering_error = {method:float(engine_mean([g-margin for g in shape_by_method[method]["endpoint"]]))
                       for method in ("centered_mse", "centered_cost")}
    diagnostic = dict(centering_error=centering_error,
        max_abs_residual={method:max(float(np.max(np.abs(g-margin)))
            for gs in shape_by_method[method].values() for g in gs)
            for method in ("centered_mse", "centered_cost")},
        prefix_score_applied_to_main_protocol=False,
        latched_protocol_is_separate_validation_only=True)
    detail = dict(seed=seed, dataset=dataset, results=results, comparisons=comparisons,
        parameters=parameters, sizes={k:len(v) for k,v in groups.items()},
        cost_gate=gate, diagnostics=diagnostic, protocol_sha256=protocol_sha,
        selection_sha256=sha(selection_path), calibration_sha256=sha(calibration_path),
        compute=dict(base_hgbr_fits=1, residual_ridge_fits=2,
            centered_mse_objective_calls=mse_fit["nfev"],
            old_shape_candidates=len(old_search), centered_cost_candidates=len(search),
            old_shape_engine_score_and_outcome_evaluations=2*len(old_search)*len(groups["head"]),
            centered_shape_engine_score_and_outcome_evaluations=2*len(search)*len(groups["head"]),
            calibration_policy_engine_evaluations=len(METHODS)*len(groups["cal"]),
            cost_and_test_policy_engine_evaluations=len(rows)),
        elapsed_seconds=time.perf_counter()-started)
    json_write(output/"results"/f"run_{dataset}_{seed}.json", detail)
    (output/"models").mkdir(parents=True, exist_ok=True)
    with (output/"models"/f"model_{dataset}_{seed}.pkl").open("wb") as f:
        pickle.dump(dict(base=base, shape_models=shape_models, old_choice=old_choice,
                         parameters=parameters, calibrations=calibrations, gate=gate), f)
    return detail, rows


def summarize(details, rows, protocol_sha):
    summary, paired = [], []
    for dataset in sorted({d["dataset"] for d in details}):
        ds = [d for d in details if d["dataset"] == dataset]
        for method in METHODS:
            entries = [next(r for r in d["results"] if r["method"] == method) for d in ds]
            summary.append(dict(dataset=dataset, method=method, seeds=len(entries),
                certificates=sum(r["calibration"]["certified"] for r in entries),
                test_appearances=sum(r["test_n"] for r in entries),
                test_failures=sum(r["test_failures"] for r in entries),
                **{m:float(np.mean([r[m] for r in entries])) for m in
                   ("risk", "waste", "mean_blackout_failure")}))
        for left, right in PAIR_COMPARISONS:
            for metric in ("unsafe", "waste", "mean_blackout_failure"):
                val = np.array([next(c["difference"] for c in d["comparisons"]
                     if (c["left"], c["right"], c["metric"]) == (left,right,metric)) for d in ds])
                half = float(student_t.ppf(.975,len(val)-1)*val.std(ddof=1)/np.sqrt(len(val))) if len(val)>1 else None
                paired.append(dict(dataset=dataset,left=left,right=right,metric=metric,
                    mean_difference=float(val.mean()),
                    seed_t_ci95=[float(val.mean()-half), float(val.mean()+half)] if half is not None else None,
                    scope="exploratory seed variation; public engine overlap; no multiplicity adjustment"))
    unique = {dataset:len({r["root_id"] for r in rows if r["dataset"]==dataset and r["split"]=="test"})
              for dataset in {r["dataset"] for r in rows}}
    return dict(experiment="pht_v4", protocol_sha256=protocol_sha,
        summary=summary, paired_seed_comparisons=paired,
        independent_or_unique_test_units=unique,
        cost_gate_switches=sum(d["cost_gate"]["passes"] for d in details),
        cost_gate_total=len(details),
        limitations=["HGBR pilot, not original PHT LSTM; PHT incremental-information experiment not implemented",
          "Public engines reused; fresh seed splits are development evidence, not external validation",
          "Public base-training cohort is 20 engines smaller than v3; compare v4 methods on their shared split",
          "Public risk certificate concerns finite random cal/test split, not future fleet population",
          "Risk family error .05 and cost family error .05 are separate; joint confidence at least .90",
          "Equal candidate engine-evaluation budgets do not equal all training compute; MSE optimization has extra cost",
          "Prefix score valid only for explicit latched ACK mode; main protocol remains repeated threshold",
          "Seed t intervals on reused public cohorts are descriptive and not independent-fleet confidence intervals"],
        test_used_for_tuning=False, source_sha256=sha(__file__))


def run(project_root, output, seeds=SEEDS, datasets=("synthetic","FD002","FD004")):
    project_root, output = Path(project_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output/"protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Do not overwrite an evaluated protocol; use a fresh output directory")
    sizes = dict(base=150, margin=120, endpoint=70, head=75, cal=400, cost=400, test=1000)
    protocol = dict(version="4.0", seeds=list(seeds), datasets=list(datasets), methods=list(METHODS),
        synthetic_sizes=sizes,
        public_sizes="base=n-220,margin30,endpoint30,head20,cal80,cost20,test40",
        head="three past-only basis signals; bounded tanh centered with equal endpoint-engine mass",
        basis=["trained prefix residual / h","five-cycle RUL-prediction slope / h","standardized elapsed age"],
        original_pht_lstm_reproduction=False, pht_information_increment_tested=False,
        main_protocol=MAIN_PROTOCOL, main_score="exact separated-pair",
        latched_prefix_score_is_separate_validation=True, signed_shift=True,
        shape_objective="two-fold training-only max-shift then exact waste + 2*mean_blackout_failure",
        methods_share_data=True, final_calibration_used_for_training=False,
        candidate_count_old=19,candidate_count_new=19,
        centered_mse_optimizer=dict(method="L-BFGS-B",maxiter=40,bounds=[-4.,4.],ridge=1e-4),
        synthetic_risk=.05, public_finite_risk=.1, risk_family_error=.05,
        risk_family_synthetic=4,risk_family_public=8,
        cost_family_error=.05, cost_family_synthetic=1,cost_family_public=2,
        cost_gate_margin=.005, cost_and_risk_joint_confidence_at_least=.90,
        source_sha256=sha(__file__), v3_source_sha256=sha(v3.__file__),
        v2_source_sha256=sha(v2.__file__), v1_source_sha256=sha(v1.__file__),
        data_sha256={fd:sha(project_root/"baseline_v2"/"data"/f"train_{fd}.txt")
                     for fd in datasets if fd != "synthetic"},
        public_external_validation=False,
        statistical_scope="per-seed family; no simultaneous guarantee across all seeds or directions")
    json_write(protocol_path, protocol)
    digest = sha(protocol_path)
    details, rows = [], []
    with threadpool_limits(limits=1):
        for seed in seeds:
            for dataset in datasets:
                groups = (v1.synthetic_fleet(seed, sizes) if dataset == "synthetic" else
                          public_groups(project_root/"baseline_v2"/"data", dataset, seed))
                detail, records = run_one(groups, seed, dataset, output, digest)
                details.append(detail); rows.extend(records)
                print(json.dumps(dict(seed=seed,dataset=dataset,
                    elapsed=round(detail["elapsed_seconds"],2),
                    certificates=sum(r["calibration"]["certified"] for r in detail["results"]),
                    cost_gate=detail["cost_gate"]["passes"])), flush=True)
    with gzip.open(output/"roots.csv.gz", "wt", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result = summarize(details, rows, digest)
    json_write(output/"summary.json", result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--datasets", nargs="+", default=["synthetic","FD002","FD004"])
    a=p.parse_args()
    run(a.project_root,a.output,a.seeds,a.datasets)
