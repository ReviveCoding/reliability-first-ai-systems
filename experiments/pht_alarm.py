"""Causal RUL alarm extension; controlled fleets and official C-MAPSS inputs.

This is not a reproduction of the three-stage PHT LSTM. A separately trained,
frozen sklearn predictor supplies endpoints to the new postprediction head.
All engine observations stop at failure. Official truncated test trajectories
are deliberately excluded from the blackout counterfactual experiment.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import pickle
import platform
import time
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import scipy
from scipy.special import expit, logsumexp
from scipy.stats import beta, binom
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

DEFAULT_SEEDS = [17, 29, 43, 71, 101]
ETA = 0.05
BOUND = 0.5 - ETA
METHODS = ["uniform", "hard_margin", "pair_softmin", "window_lse"]


@dataclass
class Engine:
    root: str
    x: np.ndarray
    y: np.ndarray
    failure: int
    domain: str


@dataclass
class FrozenEngine:
    root: str
    features: np.ndarray
    q0: np.ndarray
    residual: np.ndarray
    failure: int
    domain: str


def causal_features(sensors: np.ndarray) -> np.ndarray:
    """Only current and preceding sensor samples enter any feature row."""
    n, p = sensors.shape
    count = np.arange(1, n + 1)[:, None]
    prefix_mean = np.cumsum(sensors, axis=0) / count
    lag = np.maximum(np.arange(n) - 5, 0)
    delta = sensors - sensors[lag]
    age = np.arange(1, n + 1, dtype=float)[:, None] / 100.0
    return np.column_stack((sensors, prefix_mean, delta, age))


def synthetic_fleet(seed: int, sizes: dict[str, int]) -> dict[str, list[Engine]]:
    """A causal sensor generator; known failure labels never enter features."""
    rng = np.random.default_rng(seed)
    result = {}
    for split, count in sizes.items():
        engines = []
        for i in range(count):
            life = int(rng.integers(58, 89))
            elapsed = np.arange(1, life + 1)
            remaining = life - elapsed
            mode = rng.integers(0, 2)
            # Observable operating condition explains part of the sensor bias.
            operating = float(rng.uniform(-1, 1))
            latent_bias = rng.normal(0, 1.4)
            noise_scale = 1.0 + 1.6 * mode
            health_sensor = (remaining + 2.2 * operating + latent_bias
                             + rng.normal(0, noise_scale, life)) / 80.0
            aux_sensor = ((remaining / 80.0) ** 2
                          + rng.normal(0, 0.025 + 0.025 * mode, life))
            sensors = np.column_stack((health_sensor, aux_sensor,
                                       np.full(life, operating),
                                       np.full(life, mode)))
            engines.append(Engine(f"s{seed}:{split}:{i}", causal_features(sensors),
                                  remaining.astype(float), life, "synthetic"))
        result[split] = engines
    return result


def cmapss_fleet(data_dir: Path, seed: int) -> dict[str, list[Engine]]:
    """Stratified engine split on complete FD001/FD003 training trajectories."""
    groups = {k: [] for k in ("base", "margin", "endpoint", "head", "cal", "test")}
    # Per FD: 25+10+10+10+30+15=100. Split before feature fitting.
    sizes = dict(base=25, margin=10, endpoint=10, head=10, cal=30, test=15)
    rng = np.random.default_rng(seed)
    for fd in ("FD001", "FD003"):
        values = np.loadtxt(data_dir / f"train_{fd}.txt")
        ids = np.unique(values[:, 0]).astype(int)
        assert len(ids) == 100
        ids = rng.permutation(ids)
        cursor = 0
        # Seven near-constant sensors omitted based on the documented subset.
        useful = [2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
        for split, n in sizes.items():
            for unit in ids[cursor:cursor+n]:
                rows = values[values[:, 0] == unit]
                times = rows[:, 1].astype(int)
                if not np.array_equal(times, np.arange(1, len(times)+1)):
                    raise ValueError("Missing cycles invalidate this blackout definition")
                sensors = rows[:, [4+j for j in useful]]
                # The dataset identity is observable, not a hidden failure label.
                sensors = np.column_stack((sensors, np.full(len(rows), fd == "FD003")))
                groups[split].append(Engine(f"{fd}:{unit}", causal_features(sensors),
                                            (times[-1]-times).astype(float),
                                            int(times[-1]), fd))
            cursor += n
    return groups


def pair_value_gradient(margins: np.ndarray, blackout: int,
                        tau: float = 0.0) -> tuple[float, np.ndarray]:
    """O(T) max over separated pairs, using a valid selected subgradient.

    Z_tau=max_{j-i>=w} softmin_tau(M_i,M_j). At tau=0 this equals
    min_contiguous_blackouts max_surviving_times M_t exactly.
    """
    m = np.asarray(margins, dtype=float)
    n = len(m)
    if not 1 <= blackout < n:
        raise ValueError("blackout must be in [1, T-1]")
    pref = np.maximum.accumulate(m)
    # Prefix max index, deterministic earliest tie.
    indices = np.empty(n, dtype=int)
    best = 0
    for i in range(n):
        if m[i] > m[best]:
            best = i
        indices[i] = best
    j = np.arange(blackout, n)
    left = pref[j-blackout]
    right = m[j]
    if tau > 0:
        v = -tau * np.logaddexp(-left/tau, -right/tau)
    else:
        v = np.minimum(left, right)
    k = int(np.argmax(v))
    i, j0 = int(indices[j[k]-blackout]), int(j[k])
    grad = np.zeros(n)
    if tau > 0:
        wi = float(expit((m[j0]-m[i])/tau))
        grad[i], grad[j0] = wi, 1-wi
    elif m[i] < m[j0]:
        grad[i] = 1.0
    elif m[i] > m[j0]:
        grad[j0] = 1.0
    else:
        grad[i] = grad[j0] = 0.5
    return float(v[k]), grad


def exact_blackout_margin(margins: np.ndarray, blackout: int) -> float:
    """Independent exhaustive reference used in invariants, not training."""
    m = np.asarray(margins)
    if not 1 <= blackout < len(m):
        raise ValueError("invalid blackout")
    return float(min(np.max(np.concatenate((m[:s], m[s+blackout:])))
                     for s in range(len(m)-blackout+1)))


def window_lse_value_gradient(margins: np.ndarray, blackout: int,
                              error: float) -> tuple[float, np.ndarray]:
    """Normalized window LSE with conservative absolute error <= error.

    Both temperatures share an error budget. This deliberately evaluates the
    full window-time matrix as the conventional smooth reference.
    """
    m = np.asarray(margins, dtype=float)
    n = len(m)
    windows = n-blackout+1
    nout = n-blackout
    if not 1 <= blackout < n:
        raise ValueError("invalid blackout")
    tau = error / max(np.log(nout)+np.log(windows), 1e-12)
    start = np.arange(windows)[:, None]
    times = np.arange(n)[None, :]
    outside = (times < start) | (times >= start+blackout)
    a = np.where(outside, m[None, :]/tau, -np.inf)
    ln = logsumexp(a, axis=1)
    maxima = tau*(ln-np.log(nout))
    lnouter = logsumexp(-maxima/tau)
    value = -tau*(lnouter-np.log(windows))
    weights = np.exp(-maxima/tau-lnouter)
    grad = np.sum(weights[:, None]*np.exp(a-ln[:, None]), axis=0)
    return float(value), grad


def soft_first_alarm_cost(q: np.ndarray, failure: int, h: float,
                          delay: int, temperature: float = 1.0):
    """Differentiable first-ack cost surrogate without transmission blackout.

    Exact blackout-aware first-maintenance cost is used in all final results.
    No safety guarantee is based on this surrogate.
    """
    p = expit((h-q)/temperature)
    n = len(q)
    waste = np.maximum(0, failure-(np.arange(n)+1+delay))/failure
    continuation = np.zeros(n+1)
    for i in range(n-1, -1, -1):
        continuation[i] = p[i]*waste[i]+(1-p[i])*continuation[i+1]
    survival = np.concatenate(([1.0], np.cumprod(1-p[:-1])))
    derivative = -survival*(waste-continuation[1:])*p*(1-p)/temperature
    return float(continuation[0]), derivative


def warp(lam: float, d: np.ndarray) -> np.ndarray:
    return lam+2*min(lam, 1-lam)*d


def inverse_warp(t: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.where(t <= 0.5+d, t/(1+2*d), (t-2*d)/(1-2*d))


def engine_d(engine: FrozenEngine, theta: np.ndarray) -> np.ndarray:
    return BOUND*np.tanh(engine.features@theta)


def predict(engine: FrozenEngine, theta: np.ndarray, lam: float) -> np.ndarray:
    return engine.q0+engine.residual*warp(lam, engine_d(engine, theta))


def critical_lambda(engine: FrozenEngine, theta: np.ndarray, h: float,
                    delay: int, blackout: int) -> float:
    """Failure event is B(engine)<lambda, including ties as successful alarms."""
    n = engine.failure-delay
    q0 = engine.q0[:n]
    residual = engine.residual[:n]
    d = engine_d(engine, theta)[:n]
    a = np.full(n, -np.inf)
    all_safe = q0+residual <= h
    partial = (q0 <= h) & ~all_safe & (residual > 0)
    a[all_safe] = 1.0
    y = (h-q0[partial])/residual[partial]
    a[partial] = inverse_warp(y, d[partial])
    return pair_value_gradient(a, blackout)[0]


def tolerance_calibrate(scores: np.ndarray, epsilon: float, delta: float):
    n = len(scores)
    admissible = [k for k in range(1, n+1) if binom.cdf(k-1, n, epsilon) <= delta]
    if not admissible:
        return {"certified": False, "lambda": 0.0, "reason": "sample_count",
                "n": n, "epsilon": epsilon, "delta": delta, "order_k": None}
    k = max(admissible)
    value = float(np.sort(scores)[k-1])
    feasible = bool(np.isfinite(value) and value >= 0)
    return {"certified": feasible, "lambda": min(value, 1.0) if feasible else 0.0,
            "reason": "certified" if feasible else "unsafe_or_inconclusive_lower_endpoint",
            "n": n, "epsilon": epsilon, "delta": delta, "order_k": k,
            "calibration_failures": int(np.sum(scores < max(value, 0))) if feasible else None}


def actual_alarm_outcome(q: np.ndarray, failure: int, h: float,
                         delay: int, blackout: int):
    """Retry until first delivered alarm. Blackout only affects transmission."""
    times = np.flatnonzero(q <= h)+1
    starts = np.arange(1, failure-blackout+2)
    if len(times):
        eligible = ((times[None, :] < starts[:, None])
                    | (times[None, :] >= starts[:, None]+blackout))
        first = np.min(np.where(eligible, times[None, :], failure+1), axis=1)
    else:
        first = np.full(len(starts), failure+1)
    deadline = failure-delay
    # All possible single blackout windows, not independently redrawn inputs.
    return {"unsafe": int(np.any(first > deadline)),
            "waste": float(np.mean(np.maximum(0, failure-(first+delay))/failure)),
            "mean_ack": float(np.mean(first)),
            "mean_blackout_failure": float(np.mean(first > deadline))}


def cp_upper(k: int, n: int, alpha: float = .05) -> float:
    return 1.0 if k == n else float(beta.ppf(1-alpha, k+1, n-k))


def build_frozen(groups: dict[str, list[Engine]], seed: int):
    base_x = np.concatenate([e.x[::3] for e in groups["base"]])
    base_y = np.concatenate([e.y[::3] for e in groups["base"]])
    f = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=15,
                                     learning_rate=.08, l2_regularization=1.,
                                     random_state=seed).fit(base_x, base_y)
    margin_errors = np.concatenate([f.predict(e.x)-e.y for e in groups["margin"]])
    # Training margin only. It is not a coverage certificate.
    margin = max(0.0, float(np.quantile(margin_errors, .9)))
    ex = np.concatenate([e.x[::3] for e in groups["endpoint"]])
    ey = np.concatenate([e.y[::3] for e in groups["endpoint"]])
    eq0 = np.maximum(0, f.predict(ex)-margin)
    signed_targets = ey-eq0
    # Signed residuals are retained during fitting; only the endpoint is clipped.
    r = HistGradientBoostingRegressor(max_iter=45, max_leaf_nodes=9,
                                     learning_rate=.08, l2_regularization=2.,
                                     random_state=seed+1).fit(ex, signed_targets)
    train_features = []
    temporary = {}
    for split, engines in groups.items():
        temporary[split] = []
        for e in engines:
            fp = f.predict(e.x)
            q0 = np.maximum(0, fp-margin)
            rp = np.maximum(0, r.predict(e.x))
            # A compact head sees current sensor, prefix mean and frozen endpoints.
            p = (e.x.shape[1]-1)//3
            selected = np.column_stack((e.x[:, :min(p, 5)],
                                         e.x[:, p:p+min(p, 5)], fp, rp))
            temporary[split].append((e, selected, q0, rp))
            if split == "head":
                train_features.append(selected)
    scaler = StandardScaler().fit(np.concatenate(train_features))
    frozen = {}
    for split, engines in temporary.items():
        frozen[split] = [FrozenEngine(e.root,
                                     np.column_stack((np.ones(len(e.y)),
                                                      np.clip(scaler.transform(x), -6, 6))),
                                     q0, rp, e.failure, e.domain)
                         for e, x, q0, rp in engines]
    models = {"base": f, "residual": r, "feature_scaler": scaler,
              "margin": margin, "signed_residual_target_min": float(signed_targets.min()),
              "signed_residual_negative_fraction": float(np.mean(signed_targets < 0))}
    return frozen, models


def train_head(engines: list[FrozenEngine], method: str, h: float,
               delay: int, blackout: int, steps: int = 65):
    theta = np.zeros(engines[0].features.shape[1])
    m1 = np.zeros_like(theta)
    m2 = np.zeros_like(theta)
    history = []
    lam = .5
    tau = .8
    for iteration in range(steps):
        gradient = np.zeros_like(theta)
        loss = 0.0
        actual_cost = 0.0
        violations = 0
        for e in engines:
            tanh = np.tanh(e.features@theta)
            q = e.q0+e.residual*warp(lam, BOUND*tanh)
            value, gq = soft_first_alarm_cost(q, e.failure, h, delay)
            n = e.failure-delay
            margins = h-q[:n]
            if method == "hard_margin":
                z, gz = pair_value_gradient(margins, blackout)
            elif method == "pair_softmin":
                z, gz = pair_value_gradient(margins, blackout, tau)
            elif method == "window_lse":
                z, gz = window_lse_value_gradient(margins, blackout, tau*np.log(2))
            else:
                raise ValueError(method)
            # Actual first-alarm utility surrogate is primary; robust margin is
            # an auxiliary constraint penalty with a fixed preregistered weight.
            penalty_weight = .07
            loss += value+penalty_weight*np.logaddexp(0, -z)
            gq[:n] += penalty_weight*expit(-z)*gz
            gradient += e.features.T@(gq*e.residual*BOUND*(1-tanh*tanh))
            if iteration in (0, steps-1):
                out = actual_alarm_outcome(q, e.failure, h, delay, blackout)
                actual_cost += out["waste"]
                violations += out["unsafe"]
        gradient /= len(engines)
        loss /= len(engines)
        gradient += .002*theta
        m1 = .9*m1+.1*gradient
        m2 = .999*m2+.001*gradient*gradient
        theta -= .035*(m1/(1-.9**(iteration+1)))/(np.sqrt(m2/(1-.999**(iteration+1)))+1e-8)
        theta = np.clip(theta, -3, 3)
        if iteration % 10 == 0 or iteration == steps-1:
            history.append({"step": iteration, "train_loss": float(loss),
                            "gradient_norm": float(np.linalg.norm(gradient))})
    return theta, history


def paired_bootstrap(difference: np.ndarray, seed: int, iterations=1500):
    rng = np.random.default_rng(seed)
    d = np.asarray(difference)
    draws = rng.integers(0, len(d), size=(iterations, len(d)))
    means = d[draws].mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def run_dataset(groups, seed, dataset, output_dir, quick=False):
    start = time.perf_counter()
    frozen, models = build_frozen(groups, seed)
    h = 9.0 if dataset == "synthetic" else 20.0
    delay, blackout = 5, 4
    epsilon = .05 if dataset == "synthetic" else .10
    # Four independent method families, familywise calibration confidence .95.
    delta = .05/len(METHODS)
    p = frozen["head"][0].features.shape[1]
    heads = {"uniform": np.zeros(p)}
    histories = {}
    for method in METHODS[1:]:
        theta, hist = train_head(frozen["head"], method, h, delay, blackout,
                                 12 if quick else 65)
        heads[method] = theta
        histories[method] = hist
    results = []
    rows = []
    scores_saved = {}
    costs = {}
    for method, theta in heads.items():
        scores = np.array([critical_lambda(e, theta, h, delay, blackout)
                           for e in frozen["cal"]])
        calibration = tolerance_calibrate(scores, epsilon, delta)
        if dataset != "synthetic":
            # Fixed FD strata are independent engines but not a single IID draw
            # from the mixture required by this binomial tolerance theorem.
            # Keep the numeric cutoff as an exploratory selection rule only.
            calibration["iid_formula_feasible"] = calibration["certified"]
            calibration["iid_formula_reason"] = calibration["reason"]
            calibration["certified"] = False
            calibration["reason"] = "exploratory_fixed_strata_no_iid_certificate"
        lam = calibration["lambda"]
        out = [actual_alarm_outcome(predict(e, theta, lam), e.failure, h, delay, blackout)
               for e in frozen["test"]]
        unsafe = np.array([v["unsafe"] for v in out])
        waste = np.array([v["waste"] for v in out])
        costs[method] = waste
        for e, record in zip(frozen["test"], out):
            rows.append({"dataset": dataset, "seed": seed, "root": e.root,
                         "domain": e.domain, "method": method, "lambda": lam,
                         "certified": calibration["certified"], **record})
        results.append({"dataset": dataset, "seed": seed, "method": method,
                        "calibration": calibration, "test_n": len(out),
                        "test_failures": int(unsafe.sum()),
                        "test_risk": float(unsafe.mean()),
                        "test_risk_upper95": cp_upper(int(unsafe.sum()), len(out))
                            if dataset == "synthetic" else None,
                        "early_maintenance_waste": float(waste.mean()),
                        "theta": theta.tolist()})
        scores_saved[method] = [float(s) if np.isfinite(s) else None for s in scores]
    # Single lambda direct residual has the identical feasible family.
    theta = heads["pair_softmin"]
    lam = results[2]["calibration"]["lambda"]
    equivalence_error = max(float(np.max(np.abs(predict(e, theta, lam)
                           -(e.q0+e.residual*(lam+2*min(lam, 1-lam)*engine_d(e, theta))))))
                            for e in frozen["test"])
    # Global d is solely a monotone change of lambda; exact calibration cancels it.
    uniform_lam = results[0]["calibration"]["lambda"]
    shifted_lam = float(inverse_warp(np.array([uniform_lam]), np.array([.15]))[0])
    reparam_error = max(float(np.max(np.abs(predict(e, heads["uniform"], uniform_lam)
                         -(e.q0+e.residual*warp(shifted_lam, np.full(len(e.q0), .15))))))
                         for e in frozen["test"])
    contrast = costs["pair_softmin"]-costs["uniform"]
    split_ids = {split: [e.root for e in es] for split, es in groups.items()}
    all_ids = sum(split_ids.values(), [])
    if len(set(all_ids)) != len(all_ids):
        raise AssertionError("Engine split leakage")
    zero_residual = np.mean(np.concatenate([e.residual == 0 for e in frozen["head"]]))
    detail = {"dataset": dataset, "seed": seed, "elapsed_seconds": time.perf_counter()-start,
              "scope": "new alarm layer on frozen baseline, not PHT LSTM reproduction",
              "parameters": {"h": h, "delay": delay, "blackout": blackout,
                             "epsilon": epsilon, "family_delta": .05,
                             "head_train_lambda": .5, "eta": ETA},
              "split_ids": split_ids, "results": results, "calibration_scores": scores_saved,
              "training_history": histories,
              "diagnostics": {"single_lambda_equivalence_max_error": equivalence_error,
                              "uniform_reparameterization_max_error": reparam_error,
                              "zero_residual_fraction_head": float(zero_residual),
                              "signed_residual_negative_fraction": models["signed_residual_negative_fraction"]},
              "paired_waste_pair_minus_uniform": {"mean": float(contrast.mean()),
                         "bootstrap_ci95": paired_bootstrap(contrast, seed+101)},
              "frozen_margin": models["margin"]}
    filename = output_dir / f"pht_alarm_{dataset}_seed{seed}.json"
    filename.write_text(json.dumps(detail, ensure_ascii=False, indent=2, allow_nan=False))
    model_dir = output_dir.parent / "models"
    model_dir.mkdir(exist_ok=True)
    with (model_dir/f"pht_alarm_{dataset}_seed{seed}.pkl").open("wb") as file:
        pickle.dump({**models, "heads": heads, "parameters": detail["parameters"],
                     "deployment": {r["method"]: r["calibration"] for r in results}}, file)
    return detail, rows


def run(output_dir, seeds=None, quick=False, include_cmapss=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = DEFAULT_SEEDS if seeds is None else list(seeds)
    sizes = dict(base=150, margin=70, endpoint=70, head=75, cal=240, test=600)
    if quick:
        sizes = dict(base=40, margin=20, endpoint=20, head=12, cal=100, test=100)
    records, rows = [], []
    data_dir = Path(__file__).resolve().parents[1]/"data"
    for seed in seeds:
        datasets = [("synthetic", synthetic_fleet(seed, sizes))]
        if include_cmapss and (data_dir/"train_FD001.txt").exists():
            datasets.append(("cmapss_FD001_FD003", cmapss_fleet(data_dir, seed)))
        for name, groups in datasets:
            detail, raw = run_dataset(groups, seed, name, output_dir, quick)
            records.append(detail)
            rows.extend(raw)
            print(json.dumps({"experiment": "pht_alarm", "dataset": name, "seed": seed,
                              "seconds": round(detail["elapsed_seconds"], 2),
                              "pair_minus_uniform_waste": detail["paired_waste_pair_minus_uniform"]["mean"]}),
                  flush=True)
    raw_file = output_dir/"pht_alarm_roots.csv.gz"
    with gzip.open(raw_file, "wt", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    flat = [r for detail in records for r in detail["results"]]
    summary_rows = []
    for dataset in sorted(set(r["dataset"] for r in flat)):
        for method in METHODS:
            values = [r for r in flat if r["dataset"] == dataset and r["method"] == method]
            summary_rows.append({"dataset": dataset, "method": method,
                                 "seeds": len(values),
                                 "certified_seeds": sum(r["calibration"]["certified"] for r in values),
                                 "mean_test_risk": float(np.mean([r["test_risk"] for r in values])),
                                 "mean_waste": float(np.mean([r["early_maintenance_waste"] for r in values])),
                                 "mean_lambda": float(np.mean([r["calibration"]["lambda"] for r in values])),
                                 "test_roots_per_seed": values[0]["test_n"]})
    summary = {"experiment": "pht_alarm", "seeds": seeds, "quick": quick,
               "scope": "Controlled sensor simulation plus official simulated C-MAPSS training fleets; no physical deployment",
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__, "sklearn": sklearn.__version__},
               "summary": summary_rows,
               "aggregation_caution": "C-MAPSS repeated splits reuse engines. Do not pool their rows as independent physical units.",
               "raw_file": raw_file.name,
               "sources": ["https://doi.org/10.1016/j.ress.2022.108717",
                           "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data",
                           "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
                           "https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm"]}
    (output_dir/"pht_alarm_summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                                indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-cmapss", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, args.seeds, args.quick, not args.no_cmapss)
