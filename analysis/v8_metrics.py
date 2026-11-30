from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import beta, t as student_t


def plain(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def interval(values: Iterable[float]) -> dict[str, Any]:
    a = np.asarray(list(values), dtype=float)
    if a.size == 0:
        return {"mean": None, "seed_sd": None, "seed_t_ci95": None, "n": 0}
    mean = float(a.mean())
    if a.size < 2:
        return {"mean": mean, "seed_sd": None, "seed_t_ci95": None, "n": int(a.size)}
    sd = float(a.std(ddof=1))
    half = float(student_t.ppf(0.975, a.size - 1) * sd / math.sqrt(a.size))
    return {"mean": mean, "seed_sd": sd, "seed_t_ci95": [mean - half, mean + half], "n": int(a.size)}


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return 1.0
    if k < 0 or k > n:
        raise ValueError("invalid count")
    if k == n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def cp_lower(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return 0.0
    if k < 0 or k > n:
        raise ValueError("invalid count")
    if k == 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


def status(certified: bool, improved: bool | None, engineering_ok: bool = True) -> str:
    if not engineering_ok:
        return "ENGINEERING_FAILURE"
    if not certified:
        return "UNCERTIFIED"
    if improved is None:
        return "INCONCLUSIVE"
    return "PASS" if improved else "CERTIFIED_NO_GAIN"


def write_json(path: str | Path, value: Any) -> None:
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
