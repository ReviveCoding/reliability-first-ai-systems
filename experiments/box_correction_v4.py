"""ABC v4: compute-accounted calibration-aware projected-head pilot.

This extension imports the unchanged v3 geometry and direct objective.  It is
still a synthetic, fixed-correspondence three-object experiment, not a detector
replication.  All four continuous paths are frozen before final calibration.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
from scipy.stats import binom

from . import box_correction as old
from . import box_correction_v2 as v2
from . import box_correction_v3 as v3

SEEDS = (701, 709, 719, 727, 733)
COUNTS = dict(train=700, dev=400, calibration=3000, efficiency=5000, test=2000)
METHODS = ("v3_direct", "continued_direct", "dense_imitation", "calibration_aware")
METRICS = v3.METRICS
TRAIN_Q = .08
RISK_LIMIT = .10
RISK_DELTA = .025
EFFICIENCY_DELTA = .025
EXCESS_BOUND = (.29 / .115) ** 2


def subset(data, ids):
    return {key: value[ids] for key, value in data.items()}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


class Ledger:
    """An image geometry evaluation contains all three fixed objects."""
    def __init__(self):
        self.counts = defaultdict(lambda: defaultdict(int))

    def add(self, stage, kind, n):
        self.counts[stage][kind] += int(n)

    def export(self):
        return {stage: dict(counts) for stage, counts in sorted(self.counts.items())}


def generate_images(n, seed, split, ledger):
    data = v2.generate_images(n, seed, split)
    # v2 computes the actual outer-endpoint label using one rectangle call.
    ledger.add("dataset_endpoint_labels", "image_geometry_evaluations", n)
    return data


def allocation(data, theta, ledger=None, stage="allocation"):
    if ledger is not None:
        ledger.add(stage, "projected_image_evaluations", len(data["c"]))
    return v3.allocation(data, theta)


def rectangle(boxes, gt, ledger=None, stage="geometry"):
    if ledger is not None:
        ledger.add(stage, "image_geometry_evaluations", math.prod(boxes.shape[:-2]))
    return old.rectangle_metrics(boxes, gt)


def metrics(data, lam, d, ledger=None, stage="geometry"):
    l = np.asarray(lam)
    u = l + 2 * np.minimum(l, 1 - l) * d if l.ndim == 0 else (
        l[:, None] + 2 * np.minimum(l, 1 - l)[:, None] * d)
    m = rectangle(v3.box_at_u(data, u), data["gt"], ledger, stage)
    return dict(risk=(m["recall"].min(axis=1) < .9).astype(float),
                recall=m["recall"].mean(axis=1),
                precision=m["precision"].mean(axis=1),
                f1=m["f1"].mean(axis=1),
                excess_area=m["excess"].mean(axis=1),
                prediction_area=m["area"].sum(axis=1),
                budget_error=np.abs(np.sum(data["c"] * d, axis=1)))


def object_limits(data, ledger=None, stage="thresholds", iterations=55):
    """Same safe lower brackets as v3, with both endpoint calls counted."""
    lo, hi = np.zeros_like(data["c"]), np.ones_like(data["c"])
    outer_ok = rectangle(data["outer"], data["gt"], ledger, stage)["recall"] >= .9
    inner_ok = rectangle(data["inner"], data["gt"], ledger, stage)["recall"] >= .9
    for _ in range(iterations):
        mid = (lo + hi) / 2
        ok = rectangle(v3.box_at_u(data, mid), data["gt"], ledger, stage)["recall"] >= .9
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return np.where(~outer_ok, -np.inf, np.where(inner_ok, 1., lo))


def analytic_critical(limits, d, ledger=None, stage="analytic_thresholds"):
    """Exact inverse of this verified scalar warp, applied to safe u brackets.

    This is used in train/dev only. Final calibration retains actual box
    bisection and replay. Invalid outer endpoints remain negative infinity.
    """
    limits, d = np.asarray(limits), np.asarray(d)
    if limits.shape != d.shape or np.any(np.abs(d) > .45 + 1e-10):
        raise ValueError("Invalid scalar allocation or object-limit shape")
    if ledger is not None:
        ledger.add(stage, "analytic_object_thresholds", d.size)
    finite = np.isfinite(limits)
    r = np.where(finite, limits, 0.)
    a = r / (1 + 2 * d)
    b = (r - 2 * d) / (1 - 2 * d)
    t = np.where(r <= .5 + d, a, b)
    t = np.where(r >= 1, 1., np.clip(t, 0., 1.))
    t = np.where(finite, t, -np.inf)
    return t.min(axis=1)


def empirical_lambda(scores, q=TRAIN_Q):
    order = max(0, int(np.floor(q * len(scores))) - 1)
    boundary = float(np.sort(scores)[order])
    if not np.isfinite(boundary) or boundary < 0:
        return 0., False
    # Conservative numerical margin is larger than the bisection tolerance.
    return max(0., min(1., boundary - 1e-12)), True


def development(data, limits, theta, ledger, stage):
    d = allocation(data, theta, ledger, stage)
    scores = analytic_critical(limits, d, ledger, stage)
    lam, feasible = empirical_lambda(scores)
    m = metrics(data, lam, d, ledger, stage)
    return dict(lambda_value=lam, excess=float(m["excess_area"].mean()),
                risk=float(m["risk"].mean()), feasible=feasible)


def direct_fit(data, limits, initial, beta, epochs, ledger, stage, checkpoint=None):
    """The unchanged v3 direct gradient/Adam rule, with a reusable limit cache."""
    theta = np.array(initial, float)
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    history = []
    for epoch in range(1, epochs + 1):
        d = allocation(data, theta, ledger, stage)
        loss, gradient_d = v3.decision_loss_gradient(data, d, limits, beta)
        ledger.add(stage, "image_geometry_evaluations", len(data["c"]) * len(v3.TRAIN_LAMBDAS))
        grad_z = old.projection_vjp(d, data["c"], gradient_d)
        gradient = np.einsum("nkp,nk->p", data["x"], grad_z) + .0002 * theta
        first = .9 * first + .1 * gradient
        second = .999 * second + .001 * gradient ** 2
        theta -= .006 * (first / (1 - .9 ** epoch)) / (np.sqrt(second / (1 - .999 ** epoch)) + 1e-8)
        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            history.append(dict(epoch=epoch, objective=loss))
        if checkpoint and (epoch % 30 == 0 or epoch == epochs):
            checkpoint(theta, epoch)
    return theta, history


def dense_teacher(data, lam, rng, candidates, ledger, stage):
    """Original 25 candidates plus extra projected candidates and checked mean."""
    if candidates < 26:
        raise ValueError("A dense teacher must retain the original bank")
    original = old.teacher_candidates(data["c"])
    count = candidates - 1 - original.shape[1]
    extras = []
    for j in range(count):
        z = rng.normal(size=3)
        z -= z.mean()
        z *= (.05 + .55 * (j + 1) / max(count, 1)) / max(np.max(np.abs(z)), 1e-12)
        extras.append(old.project(np.broadcast_to(z, data["c"].shape), data["c"]))
        ledger.add(stage, "projected_image_evaluations", len(data["c"]))
    bank = np.concatenate((original, np.stack(extras, axis=1)), axis=1) if extras else original
    boxes = old.boxes_at(data["outer"][:, None], data["inner"][:, None], lam, bank)
    loss = v2.objective(rectangle(boxes, data["gt"][:, None], ledger, stage))
    good = loss <= loss.min(axis=1, keepdims=True) + v2.TOLERANCE
    mean = (bank * good[..., None]).sum(axis=1) / good.sum(axis=1)[:, None]
    mean_loss = v2.objective(rectangle(old.boxes_at(data["outer"], data["inner"], lam, mean),
                                     data["gt"], ledger, stage))
    best = loss.argmin(axis=1)
    checked = np.where((mean_loss <= loss[np.arange(len(bank)), best] + 1e-12)[:, None],
                       mean, bank[np.arange(len(bank)), best])
    return checked, dict(candidates_including_mean=candidates,
                         mean_objective=float(np.minimum(mean_loss, loss.min(axis=1)).mean()))


def imitation_fit(data, target, initial, epochs, ledger, stage, checkpoint=None):
    theta = np.array(initial, float)
    first, second = np.zeros(5), np.zeros(5)
    scale = np.maximum(data["c"].sum(axis=1), 1e-30)
    for epoch in range(1, epochs + 1):
        d = allocation(data, theta, ledger, stage)
        grad_d = 2 * data["c"] * (d - target) / scale[:, None] / len(d)
        grad_z = old.projection_vjp(d, data["c"], grad_d)
        grad = np.einsum("nkp,nk->p", data["x"], grad_z) + 2e-4 * theta
        first, second = .9 * first + .1 * grad, .999 * second + .001 * grad ** 2
        theta -= .035 * (first / (1 - .9 ** epoch)) / (np.sqrt(second / (1 - .999 ** epoch)) + 1e-8)
        if checkpoint and (epoch % 30 == 0 or epoch == epochs):
            checkpoint(theta, epoch)
    return theta


def response_basis(data, theta, ledger=None, stage="response_probe", step=1e-3):
    columns = []
    for k in range(5):
        e = np.zeros(5)
        e[k] = step
        plus = allocation(data, theta + e, ledger, stage)
        minus = allocation(data, theta - e, ledger, stage)
        columns.append(((plus - minus) / (2 * step)).ravel() / np.sqrt(plus.size))
    response = np.stack(columns, axis=1)
    _, singular, right = np.linalg.svd(response, full_matrices=False)
    keep = singular > max(1e-8, singular[0] * 1e-4)
    scale = np.maximum(singular[keep], max(singular[0] * .1, 1e-8))
    basis = right[keep].T / scale
    return basis, dict(rank=int(keep.sum()), singular_values=singular.tolist(),
                       finite_difference_step=step,
                       condition_cap=10., directionally_unresponsive_fraction=float(1 - keep.mean()))


def paired_objective(data, limits, theta, anchor_d, folds, ledger, stage,
                     risk_weight=.5, risk_margin=.02, output_penalty=.25):
    d = allocation(data, theta, ledger, stage)
    scores = analytic_critical(limits, d, ledger, stage)
    loss = 0.
    rows = []
    for qids, vids in (folds, folds[::-1]):
        lam, feasible = empirical_lambda(scores[qids])
        m = metrics(subset(data, vids), lam, d[vids], ledger, stage)
        risk, excess = float(m["risk"].mean()), float(m["excess_area"].mean())
        loss += .5 * (excess + risk_weight * max(0., risk - TRAIN_Q - risk_margin))
        rows.append(dict(lambda_value=lam, risk=risk, excess=excess, inner_feasible=feasible))
    distance = float(np.mean((d - anchor_d) ** 2))
    return loss + output_penalty * distance, dict(folds=rows, output_distance=distance)


def calibration_aware_fit(data, limits, initial, pairs, seed, ledger, checkpoint):
    theta = np.array(initial, float)
    anchor_d = allocation(data, initial, ledger, "new_training")
    rng = np.random.default_rng(seed + 80903)
    probe = subset(data, np.arange(min(128, len(data["c"]))))
    block_size = max(1, pairs // 4)
    history, blocks = [], []
    empty_pairs, restart_count = 0, 0
    for start in range(0, pairs, block_size):
        basis, info = response_basis(probe, theta, ledger, "new_probe")
        if basis.shape[1] == 0 and restart_count == 0:
            theta *= .5
            restart_count += 1
            basis, info = response_basis(probe, theta, ledger, "new_probe")
        if basis.shape[1] == 0:
            raise RuntimeError("No responsive output direction after prespecified single restart")
        ids = rng.permutation(len(data["c"]))
        folds = (ids[:len(ids) // 2], ids[len(ids) // 2:])
        block_anchor = theta.copy()
        z, first, second = (np.zeros(basis.shape[1]) for _ in range(3))
        blocks.append(dict(first_pair=start + 1, **info,
                           basis=basis.tolist(), fold_hash=digest([folds[0].tolist(), folds[1].tolist()])))
        for j in range(min(block_size, pairs - start)):
            direction = rng.normal(size=len(z))
            h = .004
            plus_theta = block_anchor + basis @ (z + h * direction)
            minus_theta = block_anchor + basis @ (z - h * direction)
            plus, pinfo = paired_objective(data, limits, plus_theta, anchor_d, folds,
                                           ledger, "new_training")
            minus, minfo = paired_objective(data, limits, minus_theta, anchor_d, folds,
                                           ledger, "new_training")
            if plus == minus:
                empty_pairs += 1
            gradient = (plus - minus) * direction / (2 * h)
            norm = np.linalg.norm(gradient)
            if norm > 10:
                gradient *= 10 / norm
            first, second = .9 * first + .1 * gradient, .999 * second + .001 * gradient ** 2
            z -= .002 * (first / (1 - .9 ** (j + 1))) / (np.sqrt(second / (1 - .999 ** (j + 1))) + 1e-8)
            theta = block_anchor + basis @ z
            if j == 0 or j + 1 == min(block_size, pairs - start):
                history.append(dict(pair=start + j + 1, plus_objective=plus, minus_objective=minus,
                                    plus=pinfo, minus=minfo))
        checkpoint(theta, start + min(block_size, pairs - start))
    return theta, dict(blocks=blocks, history=history, zero_objective_difference_pairs=empty_pairs,
                       pairs=pairs, interior_restarts=restart_count,
                       interpretation="Gaussian gradient estimate of a fixed-block smoothed objective; no global optimality claim")


def continuous_calibrate(data, theta, ledger, stage, alpha):
    """Final calibration uses actual geometry throughout, as in v3."""
    d = allocation(data, theta, ledger, stage)
    n = len(d)
    k = v3.tolerance_order(n, RISK_LIMIT, alpha)
    if k == 0:
        return dict(certified=False, lambda_value=0., reason="insufficient_samples", k=0, alpha=alpha)
    lo, hi = np.zeros(n), np.ones(n)
    outer_ok = metrics(data, 0., d, ledger, stage)["risk"] == 0
    inner_ok = metrics(data, 1., d, ledger, stage)["risk"] == 0
    for _ in range(55):
        mid = (lo + hi) / 2
        ok = metrics(data, mid, d, ledger, stage)["risk"] == 0
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    scores = np.where(~outer_ok, -np.inf, np.where(inner_ok, 1., lo))
    boundary = float(np.sort(scores)[k - 1])
    if not np.isfinite(boundary) or boundary < 0:
        return dict(certified=False, lambda_value=0., reason="outer_endpoint_infeasible", k=k, alpha=alpha)
    lam = max(0., min(1., float(np.nextafter(boundary, -np.inf))))
    failures = int(metrics(data, lam, d, ledger, stage)["risk"].sum())
    guard = 0
    while failures >= k and lam > 0 and guard < 128:
        lam = float(np.nextafter(lam, -np.inf))
        guard += 1
        failures = int(metrics(data, lam, d, ledger, stage)["risk"].sum())
    return dict(certified=bool(failures < k), lambda_value=lam,
                reason="iid_high_probability_tolerance" if failures < k else "float_guard_failed",
                k=k, alpha=alpha, calibration_n=n, calibration_failures=failures,
                order_boundary=boundary, float_guard_steps=guard,
                binomial_tail=float(binom.cdf(k - 1, n, RISK_LIMIT)))


def empirical_bernstein_upper(values, low, high, alpha):
    values = np.asarray(values, float)
    if len(values) < 2 or np.any(values < low - 1e-10) or np.any(values > high + 1e-10):
        raise ValueError("Bounded independent observations and n>=2 required")
    log = np.log(2 / alpha)
    radius = np.sqrt(2 * np.var(values, ddof=1) * log / len(values))
    radius += 7 * (high - low) * log / (3 * (len(values) - 1))
    return float(values.mean() + radius)


def cost_select(data, parameters, choices, ledger, minimum_improvement=0.):
    base, candidate = "v3_direct", "calibration_aware"
    if not choices[base]["certified"]:
        return dict(method=None, reason="reference_risk_certificate_failed", efficiency_certified=False)
    if not choices[candidate]["certified"]:
        return dict(method=base, reason="new_risk_certificate_failed", efficiency_certified=False)
    pair = {}
    for method in (base, candidate):
        d = allocation(data, parameters[method], ledger, "efficiency_selection")
        pair[method] = metrics(data, choices[method]["lambda_value"], d, ledger,
                               "efficiency_selection")["excess_area"]
    difference = pair[candidate] - pair[base]
    upper = empirical_bernstein_upper(difference, -EXCESS_BOUND, EXCESS_BOUND, EFFICIENCY_DELTA)
    accept = upper <= -minimum_improvement
    return dict(method=candidate if accept else base,
                reason="bounded_paired_efficiency_pass" if accept else "efficiency_evidence_insufficient",
                efficiency_certified=bool(accept), paired_excess_difference=float(difference.mean()),
                paired_excess_upper=upper, sample_n=len(difference), alpha=EFFICIENCY_DELTA,
                difference_support=[-EXCESS_BOUND, EXCESS_BOUND], minimum_improvement=minimum_improvement)


def audit_geometry(data, theta, ledger):
    d = allocation(data, theta, ledger, "audit")
    limits = object_limits(data, ledger, "audit")
    analytic = analytic_critical(limits, d, ledger, "audit")
    exact = v3.critical_lambdas(data, d)
    ledger.add("audit", "image_geometry_evaluations", 57 * len(d))
    finite = np.isfinite(analytic) & np.isfinite(exact)
    max_error = float(np.max(np.abs(analytic[finite] - exact[finite]), initial=0.))
    label_changes = {key: value.copy() for key, value in data.items()}
    label_changes["gt"] *= 2
    ignored_labels = np.array_equal(allocation(label_changes, theta, ledger, "audit"), d)
    previous_u = np.full_like(d, -np.inf)
    previous_risk = np.zeros(len(d))
    nested = True
    for lam in np.linspace(0, 1, 31):
        u = old.warp(lam, d)
        risk = metrics(data, lam, d, ledger, "audit")["risk"]
        nested &= bool(np.all(u >= previous_u) and np.all(risk >= previous_risk))
        previous_u, previous_risk = u, risk
    return dict(critical_lambda_max_absolute_difference=max_error,
                endpoint_infeasible_flags_equal=bool(np.array_equal(np.isfinite(analytic), np.isfinite(exact))),
                inference_ignores_ground_truth=ignored_labels,
                path_nested=nested,
                allocation_bound_max=float(np.abs(d).max()),
                coordinate_budget_max=float(np.abs((data["c"] * d).sum(axis=1)).max()))


def protocol(seeds, quick):
    counts = dict(train=120, dev=100, calibration=500, efficiency=300, test=200) if quick else COUNTS.copy()
    direct_epochs = 30 if quick else 120
    pairs = 2 * direct_epochs
    return dict(experiment="ABC_v4", version="4.0", seeds=list(seeds), quick=quick,
        counts=counts, methods=METHODS, warmstart="v3 shared checked head then v3 beta-selected direct head",
        warmstart_imitation_epochs=20 if quick else 100,
        warmstart_direct_epochs=20 if quick else 120,
        continuation_epochs=direct_epochs, gaussian_pairs=pairs,
        dense_teacher_candidates=direct_epochs, geometry_budget_per_additional_arm=counts["train"] * 4 * direct_epochs,
        train_lambdas=v3.TRAIN_LAMBDAS, fixed_test_lambdas=(.60, .625),
        train_q=TRAIN_Q, risk_limit=RISK_LIMIT, risk_delta=RISK_DELTA,
        efficiency_delta=EFFICIENCY_DELTA, risk_family_size=len(METHODS),
        family_scope="all four final continuous paths within one seed; no across-seed simultaneous claim",
        additional_query_unit="one image, all three object rectangles; analytic threshold and projection counts separately",
        compute_scope="equal additional training geometry, not equal FLOPs, projection count, or wall time",
        response_probe="128 training roots, 5 centered finite differences, step .001, inverse singular floor .1*smax",
        objective="two train-fold directions: mean excess plus .5*max(0,validation risk-.10), plus .25 mean output distance from direct anchor",
        optimizer="4 fixed-basis blocks, Gaussian h=.004, Adam lr=.002, gradient norm cap10; one interior restart only on rank0",
        checkpoint_selection="minimum dev excess at empirical8percent risk; initial direct included; no finalcal or test selection",
        efficiency_selection="new vs original direct only, independent C_E, one-sided bounded empirical Bernstein, kappa0",
        cost_difference_support=[-EXCESS_BOUND, EXCESS_BOUND],
        final_calibration="55 actual-box bisections plus endpoints and replay; binomial tolerance order",
        nonclaims=["no real detector", "no learned matching/NMS", "no actual-risk equality from equal cap",
                   "no whole-pipeline novelty claim", "no gradient/global-optimum guarantee", "no free extra geometry"],
        stop_rule="single frozen protocol run; no test-dependent tuning")


def run(root, seeds=SEEDS, quick=False):
    root = Path(root)
    out = root / "reports" / "v4" / "abc"
    out.mkdir(parents=True, exist_ok=True)
    config = protocol(seeds, quick)
    (out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    protocol_hash = digest(config)
    (out / "source_identity.json").write_text(json.dumps({
        str(Path(p).name): hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (__file__, old.__file__, v2.__file__, v3.__file__)}, indent=2) + "\n")
    all_results, all_raw = [], []
    started = time.perf_counter()
    for seed in seeds:
        start = time.perf_counter()
        ledger = Ledger()
        counts = config["counts"]
        train = generate_images(counts["train"], seed * 1000 + 40, f"v4:abc:{seed}:train", ledger)
        dev = generate_images(counts["dev"], seed * 1000 + 41, f"v4:abc:{seed}:dev", ledger)
        train_limits = object_limits(train, ledger, "shared_train_thresholds")
        dev_limits = object_limits(dev, ledger, "shared_dev_thresholds")
        caches = []
        for lam in v3.TRAIN_LAMBDAS:
            caches.append(v2.build_teacher_cache(train, lam))
            ledger.add("warmstart_teacher", "image_geometry_evaluations", 26 * len(train["c"]))
        shared = v3.shared_fit(train, caches, config["warmstart_imitation_epochs"])
        ledger.add("warmstart_imitation", "projected_image_evaluations", len(train["c"]) * config["warmstart_imitation_epochs"])
        warm = []
        for beta in v3.BETAS:
            theta, history = direct_fit(train, train_limits, shared, beta,
                                       config["warmstart_direct_epochs"], ledger, "warmstart_direct")
            score = development(dev, dev_limits, theta, ledger, "warmstart_dev")
            warm.append(dict(beta=beta, theta=theta.tolist(), development=score, history=history))
        winner = min(warm, key=lambda x: (x["development"]["excess"], x["beta"]))
        base = np.array(winner["theta"])
        parameters = {"v3_direct": base.copy()}
        training = {"warmstart": warm}
        for method in METHODS[1:]:
            checkpoints = [dict(update=0, theta=base.tolist(), development=winner["development"])]
            def checkpoint(theta, update):
                checkpoints.append(dict(update=update, theta=theta.tolist(),
                    development=development(dev, dev_limits, theta, ledger, method + "_dev")))
            if method == "continued_direct":
                _, detail = direct_fit(train, train_limits, base, winner["beta"],
                                       config["continuation_epochs"], ledger, "direct_training", checkpoint)
            elif method == "dense_imitation":
                rng = np.random.default_rng(seed + 15203)
                targets, detail = [], []
                for lam in v3.TRAIN_LAMBDAS:
                    target, item = dense_teacher(train, lam, rng, config["dense_teacher_candidates"],
                                                 ledger, "imitation_training")
                    targets.append(target)
                    detail.append(dict(lambda_value=lam, **item))
                imitation_fit(train, np.mean(targets, axis=0), base, config["continuation_epochs"],
                               ledger, "imitation_training", checkpoint)
            else:
                _, detail = calibration_aware_fit(train, train_limits, base, config["gaussian_pairs"],
                                                  seed, ledger, checkpoint)
            chosen = min(checkpoints, key=lambda x: (x["development"]["excess"], x["update"]))
            parameters[method] = np.array(chosen["theta"])
            training[method] = dict(details=detail, checkpoints=checkpoints, selected_update=chosen["update"])
        extra = {method: ledger.counts[stage]["image_geometry_evaluations"]
                 for method, stage in (("continued_direct", "direct_training"),
                                       ("dense_imitation", "imitation_training"),
                                       ("calibration_aware", "new_training"))}
        assert set(extra.values()) == {config["geometry_budget_per_additional_arm"]}, extra
        frozen = dict(seed=seed, protocol_sha256=protocol_hash,
                      parameters={k: v.tolist() for k, v in parameters.items()},
                      training=training, training_geometry=extra,
                      final_calibration_accessed=False, efficiency_accessed=False, test_accessed=False)
        frozen_hash = digest(frozen)
        (out / f"frozen_before_cal_seed{seed}.json").write_text(json.dumps(frozen, indent=2) + "\n")
        # Final calibration and efficiency samples are generated only after the
        # four complete parameter paths above have been frozen on disk.
        cal = generate_images(counts["calibration"], seed * 1000 + 42, f"v4:abc:{seed}:cal", ledger)
        choices = {method: continuous_calibrate(cal, theta, ledger, "final_calibration", RISK_DELTA / len(METHODS))
                   for method, theta in parameters.items()}
        eff = generate_images(counts["efficiency"], seed * 1000 + 43, f"v4:abc:{seed}:efficiency", ledger)
        selection = cost_select(eff, parameters, choices, ledger)
        deployment = dict(seed=seed, frozen_model_sha256=frozen_hash, choices=choices, selection=selection,
                          test_accessed=False)
        deployment_hash = digest(deployment)
        (out / f"frozen_before_test_seed{seed}.json").write_text(json.dumps(deployment, indent=2) + "\n")
        test = generate_images(counts["test"], seed * 1000 + 44, f"v4:abc:{seed}:test", ledger)
        sets = [set(d["root_id"].tolist()) for d in (train, dev, cal, eff, test)]
        disjoint = all(not sets[i].intersection(sets[j]) for i in range(5) for j in range(i))
        evaluations = {}
        for method, theta in parameters.items():
            d = allocation(test, theta, ledger, "test")
            for scope, lam in (("continuous", choices[method]["lambda_value"]), ("fixed_0.6", .6), ("fixed_0.625", .625)):
                m = metrics(test, lam, d, ledger, "test")
                key = scope + "/" + method
                evaluations[key] = {k: float(v.mean()) for k, v in m.items()}
                evaluations[key].update(lambda_value=lam, n=len(d), failures=int(m["risk"].sum()),
                                        certified=bool(choices[method]["certified"]) if scope == "continuous" else False)
                for i, rid in enumerate(test["root_id"]):
                    all_raw.append(dict(seed=seed, root_id=str(rid), scope=scope, method=method,
                        lambda_value=lam, certified=evaluations[key]["certified"],
                        endpoint_infeasible=int(test["endpoint_infeasible"][i]),
                        **{k: float(v[i]) for k, v in m.items()}))
        selected = selection["method"]
        evaluations["deployed"] = (dict(evaluations["continuous/" + selected], selected_method=selected)
                                  if selected else dict(selected_method=None, certified=False))
        audit = audit_geometry(subset(train, np.arange(min(100, len(train["c"])))),
                               parameters["calibration_aware"], ledger)
        assert audit["critical_lambda_max_absolute_difference"] < 1e-12
        assert audit["endpoint_infeasible_flags_equal"] and audit["inference_ignores_ground_truth"] and audit["path_nested"]
        item = dict(seed=seed, protocol_sha256=protocol_hash, model_sha256=frozen_hash,
                    deployment_sha256=deployment_hash, split_ids_disjoint=disjoint,
                    choices=choices, efficiency_selection=selection, evaluations=evaluations,
                    training_geometry=extra, compute=ledger.export(), audit=audit,
                    selected_updates={m: training[m]["selected_update"] for m in METHODS[1:]},
                    seconds=time.perf_counter() - start)
        all_results.append(item)
        (out / f"seed_{seed}.json").write_text(json.dumps(item, indent=2) + "\n")
        np.savez_compressed(out / f"models_seed{seed}.npz", **parameters)
        print(json.dumps(dict(experiment="ABC_v4", seed=seed, seconds=round(item["seconds"], 2),
              checkpoints=item["selected_updates"], selected=selected,
              risk={m: evaluations["continuous/" + m]["risk"] for m in METHODS},
              excess={m: evaluations["continuous/" + m]["excess_area"] for m in METHODS})), flush=True)
    aggregate = {}
    for key in all_results[0]["evaluations"]:
        if "risk" not in all_results[0]["evaluations"][key]:
            continue
        aggregate[key] = {metric: v3.seed_interval([r["evaluations"][key][metric] for r in all_results]) for metric in METRICS}
        aggregate[key]["certificates"] = sum(r["evaluations"][key]["certified"] for r in all_results)
    comparisons = {}
    for scope in ("continuous", "fixed_0.6", "fixed_0.625"):
        for method in METHODS[1:]:
            left, right = scope + "/" + method, scope + "/v3_direct"
            comparisons[left + " minus " + right] = {metric: v3.seed_interval([
                r["evaluations"][left][metric] - r["evaluations"][right][metric] for r in all_results]) for metric in METRICS}
        left, right = scope + "/calibration_aware", scope + "/continued_direct"
        comparisons[left + " minus " + right] = {metric: v3.seed_interval([
            r["evaluations"][left][metric] - r["evaluations"][right][metric] for r in all_results]) for metric in METRICS}
    result = dict(experiment="ABC_v4", protocol_sha256=protocol_hash, config=config,
                  aggregate=aggregate, paired_seed_differences=comparisons, per_seed=all_results,
                  independent_test_images=counts["test"] * len(seeds), raw_rows=len(all_raw),
                  new_efficiency_acceptances=sum(r["efficiency_selection"]["efficiency_certified"] for r in all_results),
                  elapsed_seconds=time.perf_counter() - started,
                  interpretation="Risk certificates concern fixed paths at selected operating points. Differences in actual risk, recall, and lambda remain reported. Seed intervals are exploratory.")
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with gzip.open(out / "test_roots.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_raw[0]))
        writer.writeheader()
        writer.writerows(all_raw)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.root, args.seeds, args.quick)
