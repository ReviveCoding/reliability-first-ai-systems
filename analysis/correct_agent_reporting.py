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


def exact_count(rate: float, denominator: int, *, atol: float = 1e-9) -> int:
    if not isinstance(denominator, (int, np.integer)) or denominator < 0:
        raise ValueError("denominator must be a nonnegative integer")
    if not np.isfinite(rate) or rate < 0 or rate > 1:
        raise ValueError("rate must lie in [0, 1]")
    raw = float(rate) * int(denominator)
    rounded = int(round(raw))
    if not math.isclose(raw, rounded, rel_tol=0.0, abs_tol=atol):
        raise ValueError("rate does not reconstruct an integer count")
    return rounded


def conditional_summary(numerators: Sequence[int], denominators: Sequence[int]) -> dict[str, object]:
    if len(numerators) != len(denominators):
        raise ValueError("numerators and denominators must have equal length")
    nums = [int(x) for x in numerators]
    dens = [int(x) for x in denominators]
    for num, den in zip(nums, dens):
        if num < 0 or den < 0 or num > den:
            raise ValueError("counts must satisfy 0 <= numerator <= denominator")
    defined_rates = [num / den for num, den in zip(nums, dens) if den > 0]
    pooled_den = sum(dens)
    pooled_num = sum(nums)
    pooled_rate = pooled_num / pooled_den if pooled_den > 0 else None
    mean_rate = float(np.mean(defined_rates)) if defined_rates else None
    sd = float(np.std(defined_rates, ddof=1)) if len(defined_rates) >= 2 else None
    return {
        "pooled_numerator": pooled_num,
        "pooled_denominator": pooled_den,
        "pooled_rate": pooled_rate,
        "defined_seed_mean": mean_rate,
        "defined_seed_sd": sd,
        "defined_seed_t_ci95": _t_interval_95(defined_rates),
        "defined_seed_count": len(defined_rates),
        "undefined_seed_count": len(nums) - len(defined_rates),
    }
