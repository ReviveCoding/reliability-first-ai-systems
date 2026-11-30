from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import t


def _t_interval_95(values: Sequence[float]) -> list[float] | None:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return None
    if np.all(arr == arr[0]):
        return [float(arr[0]), float(arr[0])]
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    half = float(t.ppf(0.975, arr.size - 1) * sd / math.sqrt(arr.size))
    return [mean - half, mean + half]


def rate_summary(records: Sequence[dict[str, int]]) -> dict[str, object]:
    accepted: list[int] = []
    proposed: list[int] = []
    for record in records:
        a = int(record["accepted_unsafe_count"])
        p = int(record["unsafe_proposal_count"])
        if a < 0 or p < 0 or a > p:
            raise ValueError("counts must satisfy 0 <= accepted <= proposed")
        accepted.append(a)
        proposed.append(p)
    rates = [a / p for a, p in zip(accepted, proposed) if p > 0]
    pooled_a = sum(accepted)
    pooled_p = sum(proposed)
    pooled_rate = pooled_a / pooled_p if pooled_p > 0 else None
    mean_rate = float(np.mean(rates)) if rates else None
    sd = float(np.std(rates, ddof=1)) if len(rates) >= 2 else None
    return {
        "pooled_accepted_unsafe_count": pooled_a,
        "pooled_unsafe_proposal_count": pooled_p,
        "pooled_rate": pooled_rate,
        "defined_seed_mean": mean_rate,
        "defined_seed_sd": sd,
        "defined_seed_t_interval_95": _t_interval_95(rates),
        "defined_seed_count": len(rates),
        "undefined_seed_count": len(records) - len(rates),
    }
