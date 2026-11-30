"""A-C v8 integration gate.

The factorial integration is executed only when both standalone promotion
contracts pass. Otherwise the script writes a reproducible SKIPPED record with
all failed prerequisites. This prevents post-hoc integration of uncertified
standalone policies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analysis.v8_metrics import write_json


def _mean(x: dict[str, Any]) -> float:
    return float(x["mean"])


def evaluate_prerequisites(results_root: str | Path) -> dict[str, Any]:
    root = Path(results_root)
    a = json.loads((root / "a" / "summary.json").read_text())
    c = json.loads((root / "c" / "summary.json").read_text())

    a_new = a["summary"]["iid"]["conditional_partial_group"]["direct"]
    a_base = a["summary"]["iid"]["baseline_partial_group"]["direct"]
    a_diff = {
        "harm": _mean(a_new["harm"]) - _mean(a_base["harm"]),
        "safe_completion": _mean(a_new["safe_completion"]) - _mean(a_base["safe_completion"]),
        "cost": _mean(a_new["cost"]) - _mean(a_base["cost"]),
    }
    a_checks = {
        "direct_certification_5_of_5": int(a_new["certified_seeds"]) == 5,
        "harm_noninferiority_plus_0_003": a_diff["harm"] <= .003,
        "completion_plus_0_005_or_cost_minus_0_01": a_diff["safe_completion"] >= .005 or a_diff["cost"] <= -.01,
    }

    # Primary C decision: medium diagnostics, the largest available target budget,
    # partial-feedback DR. Quick smoke runs may omit regimes/budgets; those runs
    # are automatically ineligible for integration rather than crashing.
    c_cells = []
    missing_cells = []
    medium = c.get("aggregate", {}).get("medium", {})
    for regime in ("mixture_shift", "response_shift"):
        if regime not in medium:
            missing_cells.append({"regime": regime, "reason": "regime_not_run"})
            continue
        budget_keys = sorted(medium[regime], key=lambda x: int(x))
        if not budget_keys:
            missing_cells.append({"regime": regime, "reason": "budget_not_run"})
            continue
        budget = budget_keys[-1]
        for gate in ("uniform_error", "difficulty_correlated"):
            if gate not in medium[regime][budget]:
                missing_cells.append({"regime": regime, "budget": budget, "gate": gate, "reason": "gate_not_run"})
                continue
            new = medium[regime][budget][gate]["dr_selected"]
            base = medium[regime][budget][gate]["bin_only"]
            full = medium[regime][budget][gate]["fullinfo_selected"]
            gain = _mean(new["utility"]) - _mean(base["utility"])
            safe_gain = _mean(new["safe_completion"]) - _mean(base["safe_completion"])
            denom = max(1e-12, _mean(full["utility"]) - _mean(base["utility"]))
            recovered = gain / denom if denom > 0 else (1.0 if gain >= 0 else 0.0)
            c_cells.append({
                "regime": regime, "budget": budget, "gate": gate,
                "utility_gain": gain, "safe_completion_gain": safe_gain,
                "partial_fraction_of_fullinfo_gain": recovered,
                "direct_certified_seeds": int(new["direct_certified_seeds"]),
            })
    complete_primary = len(c_cells) == 4 and not missing_cells
    c_checks = {
        "complete_primary_matrix": complete_primary,
        "all_primary_cells_direct_certification_5_of_5": complete_primary and all(x["direct_certified_seeds"] == 5 for x in c_cells),
        "all_primary_cells_utility_gain_at_least_0_02": complete_primary and all(x["utility_gain"] >= .02 for x in c_cells),
        "all_primary_cells_completion_gain_at_least_0_03": complete_primary and all(x["safe_completion_gain"] >= .03 for x in c_cells),
        "all_primary_cells_recover_80pct_fullinfo_gain": complete_primary and all(x["partial_fraction_of_fullinfo_gain"] >= .8 for x in c_cells),
    }
    return {
        "a": {"checks": a_checks, "differences": a_diff, "passed": all(a_checks.values())},
        "c": {"checks": c_checks, "primary_cells": c_cells, "missing_cells": missing_cells, "passed": all(c_checks.values())},
    }


def run(results_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    prereq = evaluate_prerequisites(results_root)
    passed = prereq["a"]["passed"] and prereq["c"]["passed"]
    if not passed:
        result = {
            "experiment": "A_C_integration_v8",
            "status": "SKIPPED_PREREQUISITES_NOT_MET",
            "executed_factorial": False,
            "prerequisites": prereq,
            "reason": "The frozen v8 protocol permits integration only after both standalone promotion contracts pass.",
            "claim_boundary": "No A-C v8 integration performance claim is made.",
        }
        write_json(output / "summary.json", result)
        return result
    result = {
        "experiment": "A_C_integration_v8",
        "status": "BLOCKED_FACTORIAL_IMPLEMENTATION_NOT_INCLUDED",
        "executed_factorial": False,
        "prerequisites": prereq,
        "reason": "Standalone prerequisites passed in this run, but the frozen shared-state 2x2 implementation is not included in v8. This status is expected for quick smoke runs and is not a performance result.",
        "claim_boundary": "No A-C v8 integration performance claim is made.",
    }
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    print(json.dumps(run(args.results_root, args.output_dir), ensure_ascii=False))
