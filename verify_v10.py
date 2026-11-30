from __future__ import annotations

import csv
import gzip
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "full_v10" / "results"
TOL = 1e-10


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def _read_gz(path: Path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _check(required: bool, message: str, errors: list[str]):
    if not required:
        errors.append(message)


def verify_a(errors, checks):
    base = RESULTS / "a"
    rows = list(_read_gz(base / "test_roots.csv.gz"))
    per = list(_read_csv(base / "per_seed.csv"))
    grouped = defaultdict(list)
    for r in rows:
        key = (int(r["seed"]), r["method"])
        grouped[key].append(r)
    for p in per:
        key = (int(p["seed"]), p["method"])
        rs = grouped[key]
        phase = p["phase"]
        prefix = "direct" if phase == "direct" else "deployed"
        vals = {
            "harm": _mean([float(r[f"{prefix}_harm"]) for r in rs]),
            "safe_completion": _mean([float(r[f"{prefix}_safe_completion"]) for r in rs]),
            "cost": _mean([float(r[f"{prefix}_cost"]) for r in rs]),
        }
        vals["stop_fraction"] = _mean([1.0 if float(r[f"{prefix}_safe_completion"]) == 0 and float(r[f"{prefix}_harm"]) == 0 and float(r[f"{prefix}_cost"]) == 0 else 0.0 for r in rs]) if phase == "deployed" and p["fallback"] == "stop" else float(p["stop_fraction"])
        for metric in ("harm", "safe_completion", "cost"):
            ok = _close(vals[metric], float(p[metric]))
            checks.append(("A", key, phase, metric, vals[metric], float(p[metric]), ok))
            if not ok:
                errors.append(f"A mismatch {key} {phase} {metric}: {vals[metric]} vs {p[metric]}")
    return len(rows)


def verify_pht(errors, checks):
    base = RESULTS / "pht"
    rows = list(_read_gz(base / "roots.csv.gz"))
    per = list(_read_csv(base / "per_seed.csv"))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(int(r["seed"]), r["dataset"], r["method"])].append(r)
    for p in per:
        key = (int(p["seed"]), p["dataset"], p["method"])
        rs = grouped[key]
        vals = {
            "risk": _mean([float(r["unsafe"]) for r in rs]),
            "waste": _mean([float(r["waste"]) for r in rs]),
            "mean_blackout_failure": _mean([float(r["mean_blackout_failure"]) for r in rs]),
        }
        for metric in vals:
            ok = _close(vals[metric], float(p[metric]))
            checks.append(("PHT", key, metric, vals[metric], float(p[metric]), ok))
            if not ok:
                errors.append(f"PHT mismatch {key} {metric}: {vals[metric]} vs {p[metric]}")
    return len(rows)


def verify_abc(errors, checks):
    base = RESULTS / "abc"
    rows = list(_read_gz(base / "test_roots.csv.gz"))
    per = list(_read_csv(base / "per_seed.csv"))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(int(r["seed"]), r["method"])].append(r)
    mapping = {"risk":"risk","incremental":"incremental_failure","rescue":"rescue","recall":"recall","precision":"precision","f1":"f1","excess":"excess","use":"used_per_edge"}
    for p in per:
        key = (int(p["seed"]), p["method"])
        rs = grouped[key]
        for metric, col in mapping.items():
            value = _mean([float(r[col]) for r in rs])
            ok = _close(value, float(p[metric]))
            checks.append(("ABC", key, metric, value, float(p[metric]), ok))
            if not ok:
                errors.append(f"ABC mismatch {key} {metric}: {value} vs {p[metric]}")
    return len(rows)


def verify_c(errors, checks):
    base = RESULTS / "c"
    rows = list(_read_gz(base / "test_roots.csv.gz"))
    per = list(_read_csv(base / "per_seed.csv"))
    grouped = defaultdict(list)
    for r in rows:
        grouped[(int(r["seed"]), r["regime"], r["gate"], r["tier"], r["method"])].append(r)
    for p in per:
        key = (int(p["seed"]), p["regime"], p["gate"], p["tier"], p["method"])
        rs = grouped[key]
        vals = {
            "safe_completion": _mean([float(r["safe_completion"]) for r in rs]),
            "harm": _mean([float(r["harm"]) for r in rs]),
            "cost": _mean([float(r["cost"]) for r in rs]),
            "stop_fraction": _mean([float(r["stop"]) for r in rs]),
        }
        vals["utility"] = vals["safe_completion"] - vals["cost"]
        for metric in vals:
            ok = _close(vals[metric], float(p[metric]))
            checks.append(("C", key, metric, vals[metric], float(p[metric]), ok))
            if not ok:
                errors.append(f"C mismatch {key} {metric}: {vals[metric]} vs {p[metric]}")
    return len(rows)


def verify_lstm(errors, checks):
    path = RESULTS / "pht_lstm_transfer" / "summary.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    runs = obj.get("runs", [])
    _check(len(runs) == 5, f"PHT-LSTM expected 5 runs, got {len(runs)}", errors)
    if runs:
        pht = _mean([float(x["endpoint_rmse_pht"]) for x in runs])
        base = _mean([float(x["endpoint_rmse_baseline"]) for x in runs])
        agg = obj["aggregate"]
        for metric, value, target in [
            ("endpoint_rmse_pht", pht, agg["endpoint_rmse_pht"]["mean"]),
            ("endpoint_rmse_baseline", base, agg["endpoint_rmse_baseline"]["mean"]),
        ]:
            ok = _close(value, target)
            checks.append(("PHT_LSTM", metric, value, target, ok))
            if not ok:
                errors.append(f"PHT-LSTM mismatch {metric}: {value} vs {target}")
    return len(runs)


def main():
    errors = []
    checks = []
    required = [
        RESULTS / p / "summary.json" for p in ("a", "pht", "abc", "c", "integration")
    ] + [RESULTS / "pht_lstm_transfer" / "summary.json"]
    for p in required:
        _check(p.exists(), f"Missing required file: {p}", errors)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)

    counts = {
        "A_raw_rows": verify_a(errors, checks),
        "PHT_raw_rows": verify_pht(errors, checks),
        "ABC_raw_rows": verify_abc(errors, checks),
        "C_raw_rows": verify_c(errors, checks),
        "PHT_LSTM_runs": verify_lstm(errors, checks),
    }
    pytest = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, text=True, capture_output=True)
    if pytest.returncode != 0:
        errors.append("pytest failed:\n" + pytest.stdout + "\n" + pytest.stderr)
    passed = sum(1 for x in checks if x[-1])
    failed = len(checks) - passed
    receipt = {
        "experiment": "AI_Reliability_v10_verification",
        "status": "PASS" if not errors else "FAIL",
        "numeric_checks": len(checks),
        "numeric_checks_passed": passed,
        "numeric_checks_failed": failed,
        "max_absolute_error": max((abs(float(x[-3]) - float(x[-2])) for x in checks), default=0.0),
        "row_counts": counts,
        "pytest_returncode": pytest.returncode,
        "pytest_output": pytest.stdout.strip(),
        "errors": errors,
    }
    out = ROOT / "full_v10" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
