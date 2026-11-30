from __future__ import annotations

from collections import Counter
from typing import Iterable

from .v8_metrics import interval


def summarize_rows(rows: list[dict], keys: Iterable[str], metrics: Iterable[str], certified_field: str = "certified") -> dict:
    out = {}
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    for key, rs in groups.items():
        node = out
        for name, value in zip(keys, key):
            node = node.setdefault(str(value), {})
        node.update({m: interval([float(r[m]) for r in rs]) for m in metrics})
        if certified_field in rs[0]:
            node["certified_seeds"] = int(sum(bool(r[certified_field]) for r in rs))
        if "selected_candidate" in rs[0]:
            node["selection_counts"] = dict(Counter(str(r["selected_candidate"]) for r in rs))
    return out
