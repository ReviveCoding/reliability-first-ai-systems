"""Check real-recovery JSONL structure without asserting authentic provenance.

This is an intake check, not an off-policy estimator or a v13 experiment runner.
It preserves pending/censored rows in counts and never fills missing outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re


REQUIRED = {
    "provenance", "source_system", "source_event_id", "episode_id", "decision_id",
    "decision_timestamp", "context_before_action", "available_actions",
    "logged_action", "logging_policy_version", "logging_policy_sha256",
    "logging_probabilities", "logged_action_propensity", "action_started_at",
    "outcome_observed_at", "outcome_status", "safe_completion", "harm", "cost",
    "cost_unit",
}
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.(?P<fraction>\d+))?(?:Z|[+-]\d{2}:\d{2})$")


class ContractError(ValueError):
    """A record fails the declared intake contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def number(value, field: str) -> float:
    require(type(value) in (int, float), f"{field}: expected a number, not a boolean")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ContractError(f"{field}: must be finite") from exc
    require(math.isfinite(result), f"{field}: must be finite")
    return result


def timestamp(value, field: str) -> tuple[datetime, str]:
    """Compare offset-aware whole seconds, then exact fractional seconds."""
    match = TIMESTAMP.fullmatch(value) if isinstance(value, str) else None
    require(match is not None,
            f"{field}: expected a timestamp with an explicit UTC offset")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ContractError(f"{field}: invalid timestamp") from exc
    require(result.utcoffset() is not None, f"{field}: UTC offset required")
    # ISO digits sort as decimals after removing trailing zeroes, so .1 and
    # .100 compare equal and sub-microsecond ordering survives fromisoformat.
    fraction = (match.group("fraction") or "").rstrip("0")
    return result.replace(microsecond=0), fraction


def reject_constant(value: str):
    raise ContractError(f"non-finite JSON constant: {value}")


def finite_json_float(value: str) -> float:
    result = float(value)
    require(math.isfinite(result), "non-finite JSON number")
    return result


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate_record(row: dict) -> None:
    require(isinstance(row, dict), "record must be an object")
    missing = REQUIRED - row.keys()
    require(not missing, "missing fields: " + ", ".join(sorted(missing)))
    require(not (row.keys() - REQUIRED), "unexpected fields: " + ", ".join(sorted(row.keys() - REQUIRED)))
    require(row["provenance"] == "real_logged", "provenance must declare real_logged")
    for field in ("source_system", "source_event_id", "episode_id", "decision_id",
                  "logging_policy_version", "logging_policy_sha256", "cost_unit"):
        require(isinstance(row[field], str) and bool(row[field].strip()),
                f"{field}: expected a nonempty string")
    require(bool(re.fullmatch(r"[0-9a-f]{64}", row["logging_policy_sha256"])),
            "logging_policy_sha256: expected 64 lowercase hexadecimal characters")
    require(isinstance(row["context_before_action"], dict),
            "context_before_action must be an object")
    actions = row["available_actions"]
    require(isinstance(actions, list) and bool(actions), "available_actions must be a nonempty list")
    require(all(isinstance(a, str) and bool(a.strip()) for a in actions),
            "available_actions must contain nonempty strings")
    require(len(actions) == len(set(actions)), "available_actions contains duplicates")
    action = row["logged_action"]
    require(isinstance(action, str) and action in actions, "logged_action is unavailable")
    probabilities = row["logging_probabilities"]
    require(isinstance(probabilities, dict) and set(probabilities) == set(actions),
            "logging_probabilities keys must exactly match available_actions")
    values = [number(probabilities[a], f"logging_probabilities.{a}") for a in actions]
    require(all(0 <= p <= 1 for p in values), "probabilities must be between zero and one")
    require(math.isclose(math.fsum(values), 1.0, rel_tol=0, abs_tol=1e-6),
            "logging_probabilities must sum to one within 1e-6")
    chosen = number(row["logged_action_propensity"], "logged_action_propensity")
    require(0 < chosen <= 1, "logged_action_propensity must be positive and at most one")
    require(math.isclose(chosen, probabilities[action], rel_tol=1e-9, abs_tol=0),
            "logged_action_propensity disagrees with the action-time vector")
    decision = timestamp(row["decision_timestamp"], "decision_timestamp")
    started = timestamp(row["action_started_at"], "action_started_at")
    require(decision <= started, "decision_timestamp is after action_started_at")
    status = row["outcome_status"]
    require(status in ("observed", "pending", "censored"), "invalid outcome_status")
    if status == "observed":
        observed = timestamp(row["outcome_observed_at"], "outcome_observed_at")
        require(started <= observed, "outcome_observed_at is before action_started_at")
        require(type(row["safe_completion"]) is bool and type(row["harm"]) is bool,
                "observed safe_completion and harm must be booleans")
        require(not (row["safe_completion"] and row["harm"]),
                "safe_completion cannot be true when harm is true")
        require(number(row["cost"], "cost") >= 0, "cost must be nonnegative")
    else:
        require(all(row[field] is None for field in
                    ("outcome_observed_at", "safe_completion", "harm", "cost")),
                "pending/censored outcomes must remain null")


def validate_file(path: Path) -> dict:
    counts, chosen_counts, support, availability = Counter(), Counter(), Counter(), Counter()
    decisions, events = set(), set()
    errors, records, valid, deterministic = [], 0, 0, 0
    error_count = 0
    minimum = None

    def error(line_number, reason):
        nonlocal error_count
        error_count += 1
        if len(errors) < 50:
            errors.append({"line": line_number, "reason": reason})

    def stamp(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        before = stamp(os.fstat(handle.fileno()))
        for line_number, raw_line in enumerate(handle, 1):
            digest.update(raw_line)
            try:
                line = raw_line.decode("utf-8-sig" if line_number == 1 else "utf-8")
                if not line.strip():
                    continue
                records += 1
                row = json.loads(line, object_pairs_hook=unique_keys, parse_constant=reject_constant,
                                 parse_float=finite_json_float)
                validate_record(row)
                decision = row["episode_id"], row["decision_id"]
                event = row["source_system"], row["source_event_id"]
                require(decision not in decisions, "duplicate episode_id/decision_id")
                require(event not in events, "duplicate source_system/source_event_id")
                decisions.add(decision)
                events.add(event)
                valid += 1
                counts[row["outcome_status"]] += 1
                chosen_counts[row["logged_action"]] += 1
                p = row["logged_action_propensity"]
                minimum = p if minimum is None else min(minimum, p)
                deterministic += p == 1
                for action, probability in row["logging_probabilities"].items():
                    availability[action] += 1
                    support[action] += probability > 0
            except ValueError as exc:
                error(line_number, str(exc))
        after = stamp(os.fstat(handle.fileno()))
    try:
        path_after = stamp(path.stat())
    except OSError:
        path_after = None
    if before != after or after != path_after:
        error(None, "input changed while being validated; use an immutable source snapshot")
    if records == 0:
        error(None, "no records")
    return {
        "format_status": "STRUCTURAL_PASS" if not error_count else "FAIL",
        "source_sha256": digest.hexdigest(),
        "source_hash_scope": "exact raw bytes consumed during this validation read",
        "records": records,
        "valid_records": valid,
        "error_count": error_count,
        "errors": errors,
        "errors_truncated": error_count > len(errors),
        "outcome_status_counts": dict(counts),
        "logged_action_counts": dict(chosen_counts),
        "minimum_logged_action_propensity": minimum,
        "deterministic_decisions": deterministic,
        "action_support": {a: {"available_decisions": availability[a],
                               "positive_probability_decisions": support[a]}
                           for a in sorted(availability)},
        "authentic_provenance_verified": False,
        "scientific_evaluation_performed": False,
        "limitations": [
            "A declaration of real_logged is not proof of authentic data or action-time probabilities.",
            "Source-record hashes and logging-policy provenance require independent verification.",
            "Positive logged-action propensity does not establish support for every target policy.",
            "Pending and censored outcomes are counted, not imputed or silently discarded.",
            "Feature timing, outcome definitions, split independence and cost comparability need review.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, help="Existing JSONL observations; no data are generated")
    parser.add_argument("--output", type=Path, help="Optional structural-check receipt")
    args = parser.parse_args()
    try:
        receipt = validate_file(args.logs)
    except (OSError, UnicodeError) as exc:
        receipt = {"format_status": "FAIL", "error": str(exc),
                   "authentic_provenance_verified": False, "scientific_evaluation_performed": False}
    rendered = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.output:
        require(args.output.resolve() != args.logs.resolve(), "output must not overwrite the input log")
        require(not (args.output.exists() and args.logs.exists() and args.output.samefile(args.logs)),
                "output must not overwrite the input log through a hard link")
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if receipt["format_status"] == "STRUCTURAL_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
