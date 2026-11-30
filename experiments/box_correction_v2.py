"""ABC revision: objective-checked teacher targets and exact endpoint labels.

The original geometry and linear projected head are retained. This is a
concentric three-object simulation, not detector or asymmetric-edge replication.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import box_correction as v1

DEFAULT_SEEDS = [131, 157, 181, 211, 241]
LAMBDA_GRID = (0.0, .30, .40, .45, .50, .525, .55, .575,
               .60, .6125, .625, .6375, .65, .675, .70)
COARSE_GRID = (0.0, .30, .40, .50, .60, .70)
FIXED_LAMBDA = .60
METHODS = ("uniform", "legacy_mean", "legacy_set", "checked_mean",
           "enriched_set", "direct_checked")
UNIQUE_METHODS = METHODS[:-1]
LEARNED = ("legacy_mean", "legacy_set", "checked_mean", "enriched_set")
METRICS = ("risk", "undercoverage", "recall", "precision", "f1", "excess_area")
TOLERANCE = .025


def endpoint_infeasible(outer, gt):
    """Exact binary event at the largest attainable boxes, not an injection tag."""
    return np.min(v1.rectangle_metrics(outer, gt)["recall"], axis=-1) < v1.RECALL_THRESHOLD


def generate_images(n, seed, split):
    data = v1.generate_images(n, seed, split)
    data["injected_large_object"] = data.pop("unreachable")
    data["endpoint_infeasible"] = endpoint_infeasible(data["outer"], data["gt"])
    return data


def objective(metrics):
    return (6.0*np.maximum(.94-np.min(metrics["recall"], axis=-1), 0.0)
            +2.0*np.mean(metrics["undercoverage"], axis=-1)
            +.12*np.mean(metrics["excess"], axis=-1))


def evaluate_target_loss(data, lam, target):
    return objective(v1.rectangle_metrics(
        v1.boxes_at(data["outer"], data["inner"], lam, target), data["gt"]))


def build_teacher_cache(data, lam):
    """Shared 26 geometry queries: 25 old candidates and their good-set mean.

    Every learned method receives the same complete cache. Legacy methods
    deliberately retain their target rule as an ablation of target selection.
    There are no test labels in the cache and no per-epoch teacher queries.
    """
    bank = v1.teacher_candidates(data["c"])
    losses = objective(v1.rectangle_metrics(
        v1.boxes_at(data["outer"][:, None], data["inner"][:, None], lam, bank),
        data["gt"][:, None]))
    good = losses <= losses.min(axis=1, keepdims=True)+TOLERANCE
    mean = np.sum(bank*good[..., None], axis=1)/good.sum(axis=1)[:, None]
    mean_loss = evaluate_target_loss(data, lam, mean)
    enriched_bank = np.concatenate((bank, mean[:, None]), axis=1)
    enriched_loss = np.column_stack((losses, mean_loss))
    enriched_good = enriched_loss <= enriched_loss.min(axis=1, keepdims=True)+TOLERANCE
    best_index = np.argmin(losses, axis=1)
    best_loss = losses[np.arange(len(bank)), best_index]
    # Favor the mean on exact ties. The rule is fixed before evaluation.
    use_mean = mean_loss <= best_loss+1e-12
    checked = np.where(use_mean[:, None], mean,
                       bank[np.arange(len(bank)), best_index])
    diagnostics = {
        "geometry_queries_per_image": 26,
        "multiple_good_fraction": float(np.mean(good.sum(axis=1) > 1)),
        "mean_outside_original_good_tolerance_fraction": float(np.mean(mean_loss > best_loss+TOLERANCE+1e-12)),
        "mean_strictly_better_than_original_bank_fraction": float(np.mean(mean_loss < best_loss-1e-12)),
        "checked_uses_mean_fraction": float(use_mean.mean()),
        "uniform_is_original_good_fraction": float(good[:, 0].mean()),
        "mean_target_objective": float(mean_loss.mean()),
        "best_original_target_objective": float(best_loss.mean()),
        "checked_target_objective": float(np.minimum(mean_loss, best_loss).mean()),
        "max_target_coordinate_budget_error": float(np.max(np.abs(np.sum(data["c"]*checked, axis=-1)))),
    }
    return dict(bank=bank, good=good, losses=losses, mean=mean, checked=checked,
                enriched_bank=enriched_bank, enriched_good=enriched_good,
                enriched_loss=enriched_loss, diagnostics=diagnostics)


def predict_allocations(x, c, theta):
    if theta is None:
        return np.zeros_like(c)
    return v1.project(np.einsum("nkp,p->nk", x, theta), c)


def fit_head(data, strategy, cache, epochs=100):
    """Same head, initialization, optimizer and updates for every target rule."""
    x, c = data["x"], data["c"]
    theta = np.zeros(x.shape[-1])
    moment = np.zeros_like(theta)
    variance = np.zeros_like(theta)
    scale = np.maximum(c.sum(axis=1), 1e-30)
    for epoch in range(1, epochs+1):
        d = predict_allocations(x, c, theta)
        if strategy == "legacy_mean":
            target = cache["mean"]
        elif strategy == "checked_mean":
            target = cache["checked"]
        else:
            if strategy == "legacy_set":
                bank, good = cache["bank"], cache["good"]
            elif strategy == "enriched_set":
                bank, good = cache["enriched_bank"], cache["enriched_good"]
            else:
                raise ValueError(strategy)
            distance = np.sum(c[:, None]*(d[:, None]-bank)**2, axis=-1)
            selected = np.argmin(np.where(good, distance, np.inf), axis=1)
            target = bank[np.arange(len(c)), selected]
        gradient_d = 2*c*(d-target)/scale[:, None]/len(c)
        gradient_z = v1.projection_vjp(d, c, gradient_d)
        gradient = np.einsum("nkp,nk->p", x, gradient_z)+2e-4*theta
        moment = .9*moment+.1*gradient
        variance = .999*variance+.001*gradient**2
        theta -= .035*(moment/(1-.9**epoch))/(np.sqrt(variance/(1-.999**epoch))+1e-8)
    return theta


def evaluate(data, lam, theta):
    return v1.evaluate(data, lam, theta)


def unique_candidate_count(grid=LAMBDA_GRID):
    # All methods at lambda=0 are the same output; direct_checked is a copy.
    return 1+(len(grid)-1)*len(UNIQUE_METHODS)


def select_candidate(candidates, allowed_grid=None):
    eligible = [r for r in candidates if r["certified"]
                and (allowed_grid is None or r["lambda_value"] in allowed_grid)]
    if eligible:
        chosen = min(eligible, key=lambda r:(r["development_excess_area"], r["lambda_value"]))
        return dict(chosen, deployment_status="synthetic_calibration_pass")
    lower = next(r for r in candidates if r["lambda_value"] == 0.0)
    return dict(lower, deployment_status="uncertified_diagnostic_only")


def summarize_test(result, data):
    output = {metric: float(result[metric].mean()) for metric in result}
    mask = ~data["endpoint_infeasible"]
    output.update(test_n=len(mask), test_failures=int(result["risk"].sum()),
                  test_risk_cp_upper95=v1.cp_upper(int(result["risk"].sum()), len(mask)),
                  injected_large_object_count=int(data["injected_large_object"].sum()),
                  endpoint_infeasible_count=int((~mask).sum()),
                  injected_but_endpoint_feasible_count=int(np.sum(data["injected_large_object"] & mask)),
                  endpoint_feasible_n=int(mask.sum()),
                  endpoint_feasible_failures=int(result["risk"][mask].sum()),
                  endpoint_feasible_risk=float(result["risk"][mask].mean()) if mask.any() else None)
    return output


def run(output_dir, seeds=None, quick=False):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    counts = dict(train=180 if quick else 700, dev=150 if quick else 400,
                  calibration=400 if quick else 3000, test=300 if quick else 2000)
    epochs = 20 if quick else 100
    family_n = unique_candidate_count()
    per_candidate_delta = .05/family_n
    protocol = dict(
        experiment="ABC_v2_objective_checked_teacher", version="2.0", seeds=seeds,
        counts=counts, lambda_grid=LAMBDA_GRID, coarse_grid=COARSE_GRID,
        fixed_lambda_diagnostic=FIXED_LAMBDA, methods=METHODS,
        unique_candidates=family_n, family_alpha=.05,
        per_candidate_alpha=per_candidate_delta,
        family_scope="all unique candidate policies within one seed; includes both coarse and fine selection",
        risk_limit=.10, risk_event="any of three fixed matched objects has region recall below .90",
        geometry="concentric outer/inner endpoint boxes; one allocation scalar per object",
        teacher_objective="6 max(0,.94-min recall)+2 mean undercoverage+.12 mean excess area",
        teacher_tolerance=TOLERANCE, geometry_queries_per_training_image_lambda=26,
        target_rules={"legacy_mean":"mean of epsilon-good original bank",
                      "legacy_set":"nearest epsilon-good original bank target",
                      "checked_mean":"actual-objective best of good-set mean and best original bank target",
                      "enriched_set":"nearest epsilon-good target after adding actual evaluated mean",
                      "direct_checked":"exact copied-parameter reparameterization negative control"},
        candidate_cache_shared=True, optimizer_epochs=epochs,
        same_fitted_head_size=5, projection_bound=.45,
        stop_rule="one prespecified full run; no test-dependent retuning",
        scope="synthetic geometry; no original detector, checkpoint, NMS or asymmetric-edge replication",
        original_measurement_correction="large-object injection marker is separated from true outer-endpoint infeasibility")
    encoded = json.dumps(protocol, sort_keys=True, indent=2).encode()+b"\n"
    protocol_hash = hashlib.sha256(encoded).hexdigest()
    (out/"box_correction_v2_protocol.json").write_bytes(encoded)
    start = time.perf_counter()
    results, records, frontier = [], [], []
    policies = ("fine", "coarse", "fixed_0.6")
    arrays = {scope:{method:{metric:[] for metric in METRICS} for method in METHODS}
              for scope in policies}
    for seed in seeds:
        # Test inputs are not generated until all fitted policies and calibration
        # decisions have been fixed for this seed.
        data = {split:generate_images(n, seed*100+j, f"s{seed}:{split}")
                for j,(split,n) in enumerate(counts.items()) if split != "test"}
        candidates = {m:[] for m in METHODS}
        teacher_diagnostics = []
        head_diagnostics = []
        for lam in LAMBDA_GRID:
            thetas = {"uniform": None}
            if lam:
                cache = build_teacher_cache(data["train"], lam)
                teacher_diagnostics.append(dict(lambda_value=lam, **cache["diagnostics"]))
                for method in LEARNED:
                    thetas[method] = fit_head(data["train"], method, cache, epochs)
                    d = predict_allocations(data["train"]["x"], data["train"]["c"], thetas[method])
                    head_diagnostics.append(dict(lambda_value=lam, method=method,
                        mean_absolute_d=float(np.mean(np.abs(d))),
                        train_actual_objective=float(evaluate_target_loss(data["train"],lam,d).mean())))
                thetas["direct_checked"] = thetas["checked_mean"].copy()
            else:
                thetas.update({m:np.zeros(data["train"]["x"].shape[-1]) for m in METHODS[1:]})
            for method in METHODS:
                dev = evaluate(data["dev"], lam, thetas[method])
                cal = evaluate(data["calibration"], lam, thetas[method])
                failure = int(cal["risk"].sum())
                upper = v1.cp_upper(failure, counts["calibration"], per_candidate_delta)
                candidate = dict(lambda_value=lam,
                    theta=None if thetas[method] is None else thetas[method].tolist(),
                    calibration_failures=failure, calibration_n=counts["calibration"],
                    simultaneous_risk_upper=upper, certified=bool(upper <= .10),
                    development_excess_area=float(dev["excess_area"].mean()),
                    development_risk=float(dev["risk"].mean()),
                    development_f1=float(dev["f1"].mean()))
                candidates[method].append(candidate)
                frontier.append(dict(seed=seed, method=method, **{k:v for k,v in candidate.items() if k != "theta"}))
        selected = {}
        for method in METHODS:
            selected[method] = {
                "fine":select_candidate(candidates[method]),
                "coarse":select_candidate(candidates[method], COARSE_GRID),
                "fixed_0.6":dict(next(r for r in candidates[method] if r["lambda_value"] == FIXED_LAMBDA),
                                  deployment_status="prespecified_fixed_lambda_diagnostic")}
        selection_hash = hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()
        (out/f"box_correction_v2_frozen_selection_seed{seed}.json").write_text(json.dumps(
            {"seed":seed,"protocol_sha256":protocol_hash,"selected":selected,
             "selection_sha256":selection_hash},indent=2))
        data["test"] = generate_images(counts["test"], seed*100+3, f"s{seed}:test")
        per_seed = dict(seed=seed, teachers=teacher_diagnostics, head_diagnostics=head_diagnostics,
                        selection_sha256=selection_hash, methods={}, counts=counts,
                        test_geometry_labels={"injected":int(data["test"]["injected_large_object"].sum()),
                                              "endpoint_infeasible":int(data["test"]["endpoint_infeasible"].sum())})
        for method in METHODS:
            per_seed["methods"][method] = dict(candidates=candidates[method], evaluations={})
            for scope in policies:
                choice = selected[method][scope]
                theta = None if choice["theta"] is None else np.asarray(choice["theta"])
                test = evaluate(data["test"], choice["lambda_value"], theta)
                report = summarize_test(test, data["test"])
                per_seed["methods"][method]["evaluations"][scope] = dict(selected=choice, test=report)
                for metric in METRICS:
                    arrays[scope][method][metric].append(test[metric])
                for i,root in enumerate(data["test"]["root_id"]):
                    records.append(dict(seed=seed,root_id=root,method=method,evaluation=scope,
                        lambda_value=choice["lambda_value"],certified=choice["certified"],
                        injected_large_object=int(data["test"]["injected_large_object"][i]),
                        endpoint_infeasible=int(data["test"]["endpoint_infeasible"][i]),
                        **{k:float(v[i]) for k,v in test.items()}))
        results.append(per_seed)
        print(json.dumps({"experiment":"box_correction_v2","seed":seed,"seconds":round(time.perf_counter()-start,2),
                          "selected_fine":{m:selected[m]["fine"]["lambda_value"] for m in METHODS}}),flush=True)
    aggregate = {scope:{method:{metric:dict(mean=float(np.mean([a.mean() for a in values])),
        seed_std=float(np.std([a.mean() for a in values],ddof=1)) if len(values)>1 else None)
        for metric,values in metrics.items()} for method,metrics in models.items()}
        for scope,models in arrays.items()}
    rng=np.random.default_rng(20261124)
    comparisons={}
    for scope in policies:
        comparisons[scope]={}
        for left,right in [("checked_mean","legacy_mean"),("enriched_set","legacy_set"),
                           ("enriched_set","legacy_mean"),("checked_mean","direct_checked")]:
            comparisons[scope][f"{left}_minus_{right}"]={metric:v1.bootstrap_difference(
                arrays[scope][left][metric],arrays[scope][right][metric],rng)
                for metric in ("risk","f1","excess_area")}
    grid_effect={method:{metric:v1.bootstrap_difference(arrays["fine"][method][metric],
        arrays["coarse"][method][metric],rng) for metric in ("risk","f1","excess_area")}
        for method in METHODS}
    payload=dict(experiment="box_correction_v2",version="2.0",scope=protocol["scope"],
        seeds=seeds,quick=quick,protocol_sha256=protocol_hash,protocol=protocol,
        summary=aggregate,comparisons=comparisons,fine_minus_coarse=grid_effect,
        seed_results=results,
        compute=dict(teacher_geometry_evaluations_per_seed=counts["train"]*26*(len(LAMBDA_GRID)-1),
            head_fits_per_seed=len(LEARNED)*(len(LAMBDA_GRID)-1),optimizer_epochs_per_head=epochs,
            cache_shared_by_all_methods=True,direct_copy_additional_fits=0,
            independent_test_roots=counts["test"]*len(seeds),method_scope_rows=len(records),
            elapsed_seconds=time.perf_counter()-start),
        corrections=[{"original":"unreachable meant size expansion injection",
                      "revised":"injected_large_object is a tag; endpoint_infeasible is exact maximal-box recall event"},
                     {"original":"multiple epsilon-good candidates suggested multimodality",
                      "revised":"actual mean-target objective violations are measured separately"}],
        limitations=["Same synthetic concentric box generator; no original ABC checkpoint, detector, NMS or independent-edge adaptation.",
                     "Risk is a binary image event; continuous undercoverage is reported separately.",
                     "All lambda-specific heads are separately fitted; grid is a finite family, not one shared continuous head.",
                     "Teacher improvement in the actual training objective does not guarantee distilled-head test improvement.",
                     "Legacy methods have access to all 26 cached queries but retain the original target rule as ablations.",
                     "Direct checked is a copied-parameter invariance control, not independently optimized competition.",
                     "Bootstrap intervals condition on the fitted policies; seed variability is reported separately.",
                     "Fine/coarse selection and fixed-lambda diagnostics were prespecified; no test-dependent selection is performed."])
    (out/"box_correction_v2_summary.json").write_text(json.dumps(payload,indent=2))
    with gzip.open(out/"box_correction_v2_test_roots.csv.gz","wt",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    with (out/"box_correction_v2_candidate_frontier.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(frontier[0]));writer.writeheader();writer.writerows(frontier)
    return payload


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",default="results")
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    result=run(args.output_dir,args.seeds,args.quick)
    print(json.dumps({"summary":result["summary"],"compute":result["compute"]},indent=2))
