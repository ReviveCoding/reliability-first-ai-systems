"""ABC extension pilot: exact region geometry, projected allocation, and set targets.

This is a controlled synthetic experiment. It does not reproduce an original
detector, the dissertation's ABC regressors, or a real driving benchmark.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import beta

METHODS = ("uniform", "point_teacher", "mean_teacher", "set_teacher", "direct_set")
ETA = 0.05
BOUND = 0.5 - ETA
LAMBDA_GRID = (0.0, 0.30, 0.40, 0.50, 0.60, 0.70)
RISK_THRESHOLD = 0.10
RECALL_THRESHOLD = 0.90
DELTA = 0.05


def project(z, c, bound=BOUND):
    """Weighted Euclidean projection onto c.d=0 and |d|<=bound.

    The objective is 0.5 sum c_i(d_i-z_i)^2. Coordinates with c_i=0
    are fixed to zero, and carry no projection weight or gradient.
    """
    z = np.asarray(z, dtype=float)
    c = np.asarray(c, dtype=float)
    scalar_row = z.ndim == 1
    if scalar_row:
        z, c = z[None, :], c[None, :]
    if z.shape != c.shape or np.any(c < 0):
        raise ValueError("z/c shape mismatch or negative weights")
    active = c > 0
    low = np.min(np.where(active, z - bound, np.inf), axis=1)
    high = np.max(np.where(active, z + bound, -np.inf), axis=1)
    none = ~np.any(active, axis=1)
    low[none] = high[none] = 0.0
    for _ in range(40):
        nu = 0.5 * (low + high)
        d = np.where(active, np.clip(z - nu[:, None], -bound, bound), 0.0)
        positive = np.sum(c * d, axis=1) > 0
        low = np.where(positive, nu, low)
        high = np.where(positive, high, nu)
    d = np.where(active, np.clip(z - (low + high)[:, None] * 0.5,
                                 -bound, bound), 0.0)
    return d[0] if scalar_row else d


def projection_vjp(d, c, grad, bound=BOUND):
    """Reverse derivative on the current free face; exact away from knots."""
    d, c, grad = (np.asarray(x, dtype=float) for x in (d, c, grad))
    free = (np.abs(d) < bound - 1e-7) & (c > 0)
    cf = np.sum(c * free, axis=-1, keepdims=True)
    correction = np.sum(grad * free, axis=-1, keepdims=True)
    return np.where(free, grad - c * correction / np.maximum(cf, 1e-30), 0.0)


def warp(lam, d):
    return float(lam) + 2.0 * min(float(lam), 1.0 - float(lam)) * d


def boxes_at(outer, inner, lam, d):
    return outer + warp(lam, d)[..., None] * (inner - outer)


def rectangle_metrics(boxes, gt):
    """Exact continuous rectangles, no rasterization or IoU threshold matching."""
    lengths = np.maximum(0.0, np.minimum(boxes[..., 2:], gt[..., 2:])
                         - np.maximum(boxes[..., :2], gt[..., :2]))
    tp = lengths[..., 0] * lengths[..., 1]
    area = np.prod(np.maximum(boxes[..., 2:] - boxes[..., :2], 0.0), axis=-1)
    gt_area = np.prod(gt[..., 2:] - gt[..., :2], axis=-1)
    recall = tp / gt_area
    precision = tp / np.maximum(area, 1e-30)
    f1 = 2.0 * recall * precision / np.maximum(recall + precision, 1e-30)
    iou = tp / np.maximum(area + gt_area - tp, 1e-30)
    excess = (area - tp) / gt_area
    return dict(recall=recall, precision=precision, f1=f1, iou=iou,
                excess=excess, area=area, undercoverage=1.0 - recall)


def generate_images(n, seed, split):
    """Observable noisy size cues, fixed proposals and latent GT rectangles.

    Each root contains three spatially separated, fixed-class objects. These
    supplied correspondences never change with lambda; NMS is not rerun.
    """
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n, 3))
    signal -= np.mean(signal, axis=1, keepdims=True)
    signal = np.clip(signal, -1.6, 1.6)
    observable = signal + rng.normal(0, 0.16, size=(n, 3))
    scale = rng.uniform(0.88, 1.10, size=(n, 3))
    aspect = rng.uniform(0.85, 1.15, size=(n, 3))
    uncertainty = rng.uniform(0.0, 1.0, size=(n, 3))
    centers = np.broadcast_to(np.array([[0.18, 0.25], [0.50, 0.67],
                                        [0.82, 0.25]]), (n, 3, 2)).copy()
    centers += rng.normal(0, 0.003, size=(n, 3, 2))
    wh_outer = np.stack((0.29 * scale * aspect, 0.29 * scale / aspect), axis=-1)
    wh_inner = np.stack((0.10 * scale * aspect, 0.10 * scale / aspect), axis=-1)
    outer = np.concatenate((centers - wh_outer / 2, centers + wh_outer / 2), axis=-1)
    inner = np.concatenate((centers - wh_inner / 2, centers + wh_inner / 2), axis=-1)
    gt_size = np.clip(0.168 + 0.024 * signal + rng.normal(0, 0.003, (n, 3)),
                      0.115, 0.225)
    gt_wh = np.stack((gt_size * scale * aspect, gt_size * scale / aspect), axis=-1)
    offset = rng.normal(0, 0.002 + 0.003 * uncertainty[..., None], (n, 3, 2))
    gt_center = centers + offset
    # A small predeclared unreachable subgroup is not repaired by larger claims.
    unreachable = rng.random(n) < 0.012
    gt_wh[unreachable, 0, :] *= 2.05
    gt = np.concatenate((gt_center - gt_wh / 2, gt_center + gt_wh / 2), axis=-1)
    c = np.sum(np.abs(inner - outer), axis=-1)  # image coordinates normalized to 1
    features = np.stack((observable, observable ** 2,
                         uncertainty, scale - 1.0, aspect - 1.0), axis=-1)
    return dict(x=features, c=c, outer=outer, inner=inner, gt=gt,
                root_id=np.array([f"{split}:{seed}:{i}" for i in range(n)]),
                unreachable=unreachable)


def teacher_candidates(c):
    """Uniform current candidate plus a fixed finite pair-move budget."""
    n, k = c.shape
    bank = [np.zeros_like(c)]
    for i in range(k):
        for j in range(i + 1, k):
            for step in (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4):
                d = np.zeros_like(c)
                # Same signed coordinate budget transferred between the pair.
                amount = step * np.minimum(c[:, i], c[:, j])
                d[:, i] = amount / c[:, i]
                d[:, j] = -amount / c[:, j]
                bank.append(d)
    return np.stack(bank, axis=1)


def teacher(data, lam, tolerance=0.025):
    bank = teacher_candidates(data["c"])
    metrics = rectangle_metrics(
        boxes_at(data["outer"][:, None], data["inner"][:, None], lam, bank),
        data["gt"][:, None])
    # This utility is fixed in advance; the final statistical risk is separate.
    risk_shortfall = np.maximum(0.94 - np.min(metrics["recall"], axis=-1), 0.0)
    loss = (6.0 * risk_shortfall + 2.0 * np.mean(metrics["undercoverage"], axis=-1)
            + 0.12 * np.mean(metrics["excess"], axis=-1))
    good = loss <= np.min(loss, axis=1, keepdims=True) + tolerance
    return bank, good, loss


def fit_head(data, lam, strategy, bank, good, epochs=100):
    """Full-batch linear head with the exact weighted projection reverse rule."""
    x, c = data["x"], data["c"]
    theta = np.zeros(x.shape[-1])
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    first = np.argmax(good, axis=1)
    fixed_point = bank[np.arange(len(c)), first]
    averaged = np.sum(bank * good[..., None], axis=1) / np.sum(good, axis=1)[:, None]
    scale = np.maximum(c.sum(axis=1), 1e-30)
    for epoch in range(1, epochs + 1):
        d = project(np.einsum("nkp,p->nk", x, theta), c)
        if strategy == "set_teacher":
            distance = np.sum(c[:, None] * (d[:, None] - bank) ** 2, axis=-1)
            selected = np.argmin(np.where(good, distance, np.inf), axis=1)
            target = bank[np.arange(len(c)), selected]
        elif strategy == "point_teacher":
            target = fixed_point
        elif strategy == "mean_teacher":
            target = averaged
        else:
            raise ValueError(strategy)
        grad_d = 2.0 * c * (d - target) / scale[:, None] / len(c)
        grad_z = projection_vjp(d, c, grad_d)
        grad = np.einsum("nkp,nk->p", x, grad_z) + 2e-4 * theta
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        theta -= 0.035 * (m / (1 - 0.9 ** epoch)) / (np.sqrt(v / (1 - 0.999 ** epoch)) + 1e-8)
    return theta


def evaluate(data, lam, theta):
    d = (np.zeros_like(data["c"]) if theta is None else
         project(np.einsum("nkp,p->nk", data["x"], theta), data["c"]))
    metrics = rectangle_metrics(boxes_at(data["outer"], data["inner"], lam, d), data["gt"])
    return dict(
        risk=(np.min(metrics["recall"], axis=1) < RECALL_THRESHOLD).astype(float),
        undercoverage=np.mean(metrics["undercoverage"], axis=1),
        recall=np.mean(metrics["recall"], axis=1),
        precision=np.mean(metrics["precision"], axis=1),
        f1=np.mean(metrics["f1"], axis=1),
        iou=np.mean(metrics["iou"], axis=1),
        excess_area=np.mean(metrics["excess"], axis=1),
        prediction_area=np.sum(metrics["area"], axis=1),
        budget_error=np.abs(np.sum(data["c"] * d, axis=1)),
    )


def cp_upper(k, n, delta=0.05):
    return 1.0 if k == n else float(beta.ppf(1 - delta, k + 1, n - k))


def bootstrap_difference(left, right, rng, repeats=800):
    """Paired roots, stratified by the five already trained policies/seeds."""
    diffs = [a - b for a, b in zip(left, right)]
    draws = np.zeros(repeats)
    for diff in diffs:
        for start in range(0, repeats, 100):
            idx = rng.integers(0, len(diff), (min(100, repeats - start), len(diff)))
            draws[start:start + len(idx)] += diff[idx].mean(axis=1) / len(diffs)
    return dict(mean=float(np.mean([d.mean() for d in diffs])),
                ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
                interpretation="paired root bootstrap conditional on the fitted seed policies")


def run(output_dir, seeds=None, quick=False):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds or ([11] if quick else [11, 23, 37, 51, 71]))
    counts = dict(train=180 if quick else 700, dev=100 if quick else 250,
                  calibration=350 if quick else 1800, test=400 if quick else 2000)
    epochs = 35 if quick else 100
    total_candidates = 1 + (len(LAMBDA_GRID) - 1) * 4
    # Uniform, point, mean, set are unique; direct is the identical set policy.
    simultaneous_delta = DELTA / total_candidates
    start = time.perf_counter()
    seed_results, records = [], []
    arrays = {name: {metric: [] for metric in ("risk", "undercoverage", "f1", "excess_area")}
              for name in METHODS}
    for seed in seeds:
        data = {split: generate_images(n, seed * 100 + j, f"s{seed}:{split}")
                for j, (split, n) in enumerate(counts.items())}
        candidates = {name: [] for name in METHODS}
        teachers = []
        for lam in LAMBDA_GRID:
            thetas = {"uniform": None}
            if lam:
                bank, good, teacher_loss = teacher(data["train"], lam)
                teachers.append(dict(lambda_value=lam,
                                     fraction_multiple_good=float(np.mean(good.sum(axis=1) > 1)),
                                     mean_good_count=float(good.sum(axis=1).mean()),
                                     queries_per_image=bank.shape[1]))
                for method in ("point_teacher", "mean_teacher", "set_teacher"):
                    thetas[method] = fit_head(data["train"], lam, method, bank, good, epochs)
                # Exact reparameterization negative control, not a new expressivity claim.
                thetas["direct_set"] = thetas["set_teacher"].copy()
            else:
                thetas.update({m: np.zeros(data["train"]["x"].shape[-1]) for m in METHODS[1:]})
            for method in METHODS:
                cal = evaluate(data["calibration"], lam, thetas[method])
                dev = evaluate(data["dev"], lam, thetas[method])
                failures = int(cal["risk"].sum())
                upper = cp_upper(failures, counts["calibration"], simultaneous_delta)
                candidates[method].append(dict(
                    lambda_value=lam, theta=None if thetas[method] is None else thetas[method].tolist(),
                    calibration_failures=failures, calibration_n=counts["calibration"],
                    simultaneous_risk_upper=upper,
                    certified=bool(upper <= RISK_THRESHOLD),
                    development_excess_area=float(dev["excess_area"].mean())))
        per_seed = dict(seed=seed, counts=counts, teachers=teachers, methods={})
        for method in METHODS:
            eligible = [c for c in candidates[method] if c["certified"]]
            if not eligible:
                raise RuntimeError(f"No certified candidate for seed {seed}/{method}; do not silently deploy")
            selected = min(eligible, key=lambda c: (c["development_excess_area"], c["lambda_value"]))
            theta = None if selected["theta"] is None else np.array(selected["theta"])
            result = evaluate(data["test"], selected["lambda_value"], theta)
            summary = {k: float(v.mean()) for k, v in result.items()}
            summary["test_risk_cp_upper95"] = cp_upper(int(result["risk"].sum()), counts["test"])
            summary["unreachable_fraction"] = float(data["test"]["unreachable"].mean())
            per_seed["methods"][method] = dict(selected=selected, test=summary,
                                                     candidates=candidates[method])
            for metric in arrays[method]:
                arrays[method][metric].append(result[metric])
            for i, root in enumerate(data["test"]["root_id"]):
                records.append(dict(seed=seed, root_id=root, method=method,
                                    lambda_value=selected["lambda_value"],
                                    unreachable=int(data["test"]["unreachable"][i]),
                                    **{k: float(v[i]) for k, v in result.items()}))
        seed_results.append(per_seed)
    summary = {method: {metric: dict(mean=float(np.mean([a.mean() for a in seq])),
                                    seed_std=float(np.std([a.mean() for a in seq], ddof=1)) if len(seq) > 1 else None)
                        for metric, seq in metrics.items()} for method, metrics in arrays.items()}
    comparisons = {}
    rng = np.random.default_rng(913)
    for baseline in ("uniform", "point_teacher", "mean_teacher", "direct_set"):
        comparisons[f"set_teacher_minus_{baseline}"] = {
            metric: bootstrap_difference(arrays["set_teacher"][metric], arrays[baseline][metric], rng)
            for metric in ("risk", "undercoverage", "f1", "excess_area")}
    payload = dict(experiment="box_correction", scope="controlled synthetic geometry; not original ABC replication",
                   version="1.0", seeds=seeds, counts_per_seed=counts,
                   protocol=dict(lambda_grid=LAMBDA_GRID, eta=ETA, risk_limit=RISK_THRESHOLD,
                                 risk_event="minimum matched-object region recall below 0.90 in an image",
                                 independent_unit="image with three fixed correspondences",
                                 familywise_delta=DELTA, unique_candidate_count=total_candidates,
                                 per_candidate_delta=simultaneous_delta,
                                 teacher_objective="6 max(0, .94-min recall)+2 mean undercoverage+.12 mean excess area",
                                 teacher_pair_candidates_per_image=25, teacher_good_tolerance=0.025,
                                 epochs=epochs, features=["noisy relative size cue", "squared cue", "observable uncertainty", "scale", "aspect"],
                                 direct_set="same feasible family, targets, fitted parameters; exact negative control",
                                 nms="fixed once; no post-correction suppression", matching="fixed supplied correspondence"),
                   summary=summary, comparisons=comparisons, seed_results=seed_results,
                   compute=dict(teacher_geometry_evaluations_per_seed=counts["train"] * 25 * (len(LAMBDA_GRID)-1),
                                head_fits_per_seed=3 * (len(LAMBDA_GRID)-1),
                                direct_control_additional_fit_cost=0,
                                teacher_cache_shared_identically_by_all_learned_methods=True,
                                elapsed_seconds=time.perf_counter()-start),
                   limitations=["No detector checkpoint, original proposals, driving images, or original ABC reproduction.",
                                "The direct residual control is analytically and numerically identical at each deployed lambda.",
                                "Calibration covers the binary image event, not a finite-sample bound on mean fractional undercoverage.",
                                "Exact supplied object correspondence excludes detection/matching/NMS errors.",
                                "A geometric coordinate budget is not an area budget; actual excess area is measured.",
                                "Good sets are tolerance-best among 25 searched candidates, not all feasible corrections.",
                                "Bootstrap intervals condition on the fitted policies; five training seeds are descriptive robustness checks.",
                                "The parametric simulation favors informative size cues; real-world transfer remains untested."])
    json_path = out / "box_correction_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = out / "box_correction_test_roots.csv.gz"
    with gzip.open(csv_path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return dict(summary=summary, comparisons=comparisons, summary_path=str(json_path),
                roots_path=str(csv_path), elapsed_seconds=payload["compute"]["elapsed_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.output_dir, args.seeds, args.quick)
    print(json.dumps(result, indent=2))
