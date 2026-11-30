"""ABC v5: image-tail-weighted direct learning.

The synthetic three-object geometry, five-coefficient projected head, monotone
lambda path, and final continuous risk calibration are unchanged.  The new
loss gives extra training weight to images with the largest combined excess
and soft undercoverage loss.  It tests whether the v4 direct learner's remaining
failures are a mean-loss problem rather than an optimization-budget problem.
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
from scipy.stats import t as student_t

from . import box_correction as old
from . import box_correction_v2 as v2
from . import box_correction_v3 as v3
from . import box_correction_v4 as v4

SEEDS = (809, 811, 821, 823, 827)
METHODS = ("v3_direct", "tail_mild", "tail_strong")
CONFIGS = {
    "v3_direct": None,
    "tail_mild": dict(tail_fraction=.20, tail_weight=2.0),
    "tail_strong": dict(tail_fraction=.10, tail_weight=4.0),
}
COUNTS = dict(train=700, dev=400, calibration=3000, test=2000)


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tail_loss_gradient(data, d, limits, beta, tail_fraction, tail_weight, tau=.015):
    n, k = d.shape
    possible = np.all(np.isfinite(limits), axis=1)
    rr = np.where(np.isfinite(limits), limits, 0.)
    per_loss = np.zeros(n)
    per_grad = np.zeros_like(d)
    for lam in v3.TRAIN_LAMBDAS:
        alpha = 2 * min(lam, 1-lam)
        u = lam + alpha*d
        excess, excess_grad = v3.excess_and_derivative(data, u)
        margin = u - rr
        worst = margin.argmax(axis=1)
        v = margin[np.arange(n), worst]
        tail = tau*np.logaddexp(0., v/tau)*possible
        sigmoid = np.exp(-np.logaddexp(0., -v/tau))*possible
        image_grad = alpha*excess_grad/k
        image_grad[np.arange(n), worst] += alpha*beta*sigmoid
        per_loss += (excess.mean(axis=1) + beta*tail)/len(v3.TRAIN_LAMBDAS)
        per_grad += image_grad/len(v3.TRAIN_LAMBDAS)
    top_n = max(1, int(np.ceil(tail_fraction*n)))
    top = np.argpartition(per_loss, -top_n)[-top_n:]
    weights = np.ones(n); weights[top] = tail_weight
    weights /= weights.mean()
    return float(np.mean(weights*per_loss)), weights[:, None]*per_grad/n, dict(
        top_n=top_n, mean_loss=float(per_loss.mean()),
        top_mean_loss=float(per_loss[top].mean()), weight_mean=float(weights.mean()))


def fit_tail(data, limits, initial, beta, epochs, cfg):
    theta = np.array(initial, float)
    first = np.zeros_like(theta); second = np.zeros_like(theta)
    history = []
    for epoch in range(1, epochs+1):
        d = v3.allocation(data, theta)
        loss, grad_d, diag = tail_loss_gradient(data, d, limits, beta, **cfg)
        grad_z = old.projection_vjp(d, data["c"], grad_d)
        grad = np.einsum("nkp,nk->p", data["x"], grad_z) + .0002*theta
        first = .9*first + .1*grad; second = .999*second + .001*grad**2
        theta -= .006*(first/(1-.9**epoch))/(np.sqrt(second/(1-.999**epoch))+1e-8)
        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            history.append(dict(epoch=epoch, objective=loss, **diag))
    return theta, history


def run(root=".", seeds=SEEDS, quick=False):
    root = Path(root)
    out = root / "reports" / "v5" / "abc"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty ABC v5 output directory")
    out.mkdir(parents=True, exist_ok=True)
    counts = dict(train=140, dev=100, calibration=600, test=300) if quick else COUNTS.copy()
    epochs = 30 if quick else 120
    protocol = dict(experiment="ABC_v5", seeds=list(seeds), methods=list(METHODS),
        counts=counts, epochs=epochs, beta_candidates=list(v3.BETAS),
        tail_configs=CONFIGS, risk_limit=.10, family_alpha=.05,
        primary_question="Does image-tail weighting improve calibrated image risk/excess relative to the same five-parameter direct learner?",
        geometry="unchanged synthetic fixed-correspondence three-object setting",
        real_detector=False, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out / "protocol.json", protocol)
    results, raw = [], []
    started = time.perf_counter()
    for seed in seeds:
        ledger = v4.Ledger()
        train = v4.generate_images(counts["train"], seed*1000+50, f"v5:abc:{seed}:train", ledger)
        dev = v4.generate_images(counts["dev"], seed*1000+51, f"v5:abc:{seed}:dev", ledger)
        train_limits = v4.object_limits(train, ledger, "train_thresholds")
        dev_limits = v4.object_limits(dev, ledger, "dev_thresholds")
        caches = [v2.build_teacher_cache(train, lam) for lam in v3.TRAIN_LAMBDAS]
        shared = v3.shared_fit(train, caches, 30 if quick else 100)
        params, training = {}, {}
        for method in METHODS:
            candidates = []
            for beta in v3.BETAS:
                if method == "v3_direct":
                    theta, hist = v4.direct_fit(train, train_limits, shared, beta, epochs,
                                                ledger, f"train_{method}")
                else:
                    theta, hist = fit_tail(train, train_limits, shared, beta, epochs,
                                           CONFIGS[method])
                    ledger.add(f"train_{method}", "image_geometry_evaluations",
                               len(train["c"])*len(v3.TRAIN_LAMBDAS)*epochs)
                score = v4.development(dev, dev_limits, theta, ledger, f"dev_{method}")
                candidates.append(dict(beta=beta, theta=theta.tolist(), history=hist,
                                       development=score))
            winner = min(candidates, key=lambda x: (x["development"]["excess"], x["beta"]))
            params[method] = np.asarray(winner["theta"])
            training[method] = dict(candidates=candidates, selected_beta=winner["beta"])
        frozen = dict(seed=seed, parameters={k:v.tolist() for k,v in params.items()},
                      training=training, calibration_accessed=False, test_accessed=False)
        save(out / f"frozen_seed{seed}.json", frozen)
        cal = v4.generate_images(counts["calibration"], seed*1000+52, f"v5:abc:{seed}:cal", ledger)
        choices = {m:v4.continuous_calibrate(cal, params[m], ledger, "calibration",
                                             .05/len(METHODS)) for m in METHODS}
        test = v4.generate_images(counts["test"], seed*1000+53, f"v5:abc:{seed}:test", ledger)
        evals = {}
        for method in METHODS:
            d = v3.allocation(test, params[method])
            for scope, lam in (("continuous", choices[method]["lambda_value"]),
                               ("fixed_0.625", .625)):
                m = v4.metrics(test, lam, d, ledger, "test")
                key = f"{scope}/{method}"
                evals[key] = {k:float(v.mean()) for k,v in m.items()}
                evals[key].update(lambda_value=lam, failures=int(m["risk"].sum()),
                                  certified=choices[method]["certified"] if scope == "continuous" else False)
                for i, rid in enumerate(test["root_id"]):
                    raw.append(dict(seed=seed, root_id=str(rid), scope=scope, method=method,
                        lambda_value=lam, endpoint_infeasible=int(test["endpoint_infeasible"][i]),
                        **{k:float(v[i]) for k,v in m.items()}))
        item = dict(seed=seed, choices=choices, evaluations=evals, training=training,
                    compute=ledger.export())
        results.append(item); save(out / f"seed_{seed}.json", item)
        np.savez_compressed(out / f"models_seed{seed}.npz", **params)
        print(json.dumps(dict(experiment="ABC_v5", seed=seed,
            risk={m:evals[f"continuous/{m}"]["risk"] for m in METHODS},
            excess={m:evals[f"continuous/{m}"]["excess_area"] for m in METHODS})), flush=True)
    with gzip.open(out / "test_roots.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    aggregate, paired = {}, {}
    for scope in ("continuous", "fixed_0.625"):
        for method in METHODS:
            key=f"{scope}/{method}"
            aggregate[key]={metric:v3.seed_interval([r["evaluations"][key][metric] for r in results])
                            for metric in v3.METRICS}
            aggregate[key]["certificates"]=sum(r["evaluations"][key]["certified"] for r in results)
        for method in METHODS[1:]:
            left,right=f"{scope}/{method}",f"{scope}/v3_direct"
            paired[f"{left}_minus_{right}"]={metric:v3.seed_interval([
                r["evaluations"][left][metric]-r["evaluations"][right][metric]
                for r in results]) for metric in v3.METRICS}
    result=dict(experiment="ABC_v5",protocol=protocol,aggregate=aggregate,
                paired_seed_differences=paired,per_seed=results,
                independent_test_images=counts["test"]*len(seeds),
                elapsed_seconds=time.perf_counter()-started,
                limitations=[
                    "Synthetic fixed matched boxes; no detector, classification, or NMS.",
                    "Top-loss membership is a nonsmooth training heuristic, not a risk certificate.",
                    "Final risk control uses independent calibration; seed intervals are exploratory."])
    save(out / "summary.json", result)
    return result


if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default=".")
    ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS)); ap.add_argument("--quick",action="store_true")
    a=ap.parse_args(); run(a.root,a.seeds,a.quick)
