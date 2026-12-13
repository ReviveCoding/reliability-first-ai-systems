"""Artificial contract fixtures only; these are not real recovery observations."""
import copy
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parent / "validate_recovery_logs.py"
if not MODULE_PATH.exists():
    MODULE_PATH = Path(__file__).resolve().parents[1] / "external_validation" / "recovery" / "validate_recovery_logs.py"
SPEC = importlib.util.spec_from_file_location("recovery_log_contract", MODULE_PATH)
CONTRACT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTRACT)


def fixture_row():
    return {
        "provenance": "real_logged", "source_system": "TEST_ONLY_FIXTURE",
        "source_event_id": "test-event-1", "episode_id": "test-episode-1",
        "decision_id": "test-decision-1", "decision_timestamp": "2026-01-01T00:00:00Z",
        "context_before_action": {"test_diagnostic": 0.2},
        "available_actions": ["retry", "trusted_reread", "restore_checkpoint"],
        "logged_action": "retry", "logging_policy_version": "TEST_ONLY",
        "logging_policy_sha256": "a" * 64,
        "logging_probabilities": {"retry": 0.5, "trusted_reread": 0.25, "restore_checkpoint": 0.25},
        "logged_action_propensity": 0.5, "action_started_at": "2026-01-01T00:00:01Z",
        "outcome_observed_at": "2026-01-01T00:00:02Z", "outcome_status": "observed",
        "safe_completion": True, "harm": False, "cost": 0.1, "cost_unit": "test-unit",
    }


def test_support_and_censoring_are_not_silently_promoted(tmp_path):
    observed, pending = fixture_row(), fixture_row()
    pending.update(source_event_id="test-event-2", decision_id="test-decision-2", outcome_status="censored")
    for field in ("outcome_observed_at", "safe_completion", "harm", "cost"):
        pending[field] = None
    pending["logging_probabilities"] = {"retry": 1.0, "trusted_reread": 0.0, "restore_checkpoint": 0.0}
    pending["logged_action_propensity"] = 1.0
    path = tmp_path / "test-only.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in (observed, pending)))
    result = CONTRACT.validate_file(path)
    assert result["format_status"] == "STRUCTURAL_PASS"
    assert result["outcome_status_counts"] == {"observed": 1, "censored": 1}
    assert result["action_support"]["trusted_reread"]["positive_probability_decisions"] == 1
    assert result["deterministic_decisions"] == 1
    assert result["authentic_provenance_verified"] is False
    assert result["scientific_evaluation_performed"] is False


@pytest.mark.parametrize("field,value", [
    ("logged_action_propensity", 0), ("logged_action_propensity", 0.25),
    ("logged_action_propensity", True), ("cost", float("nan")),
    ("cost", float("inf")), ("cost", -1),
    ("decision_timestamp", "2026-01-01T00:00:00"),
    ("decision_timestamp", "2026-01-01T00:00:03Z"),
    ("outcome_observed_at", "2026-01-01T00:00:00Z"),
    ("harm", True), ("outcome_status", "censored"),
    ("provenance", "simulated"),
    ("logging_policy_sha256", "A" * 64),
    ("undeclared_field", "value"),
    ("available_actions", ["retry", "retry"]),
    ("logging_probabilities", {"retry": 0.5, "trusted_reread": 0.5}),
    ("logging_probabilities", {"retry": 0.5, "trusted_reread": 0.25, "restore_checkpoint": 0.5}),
])
def test_invalid_rows_are_rejected(field, value):
    row = fixture_row()
    row[field] = value
    with pytest.raises(CONTRACT.ContractError):
        CONTRACT.validate_record(row)


def test_tiny_propensity_mismatch_is_not_hidden_by_absolute_tolerance():
    row = fixture_row()
    row["logging_probabilities"] = {"retry": 1e-15, "trusted_reread": 0.5, "restore_checkpoint": 0.5 - 1e-15}
    row["logged_action_propensity"] = 1e-12
    with pytest.raises(CONTRACT.ContractError):
        CONTRACT.validate_record(row)


@pytest.mark.parametrize("duplicate", ["event", "decision"])
def test_repeated_observations_are_rejected(tmp_path, duplicate):
    first, second = fixture_row(), copy.deepcopy(fixture_row())
    if duplicate == "event":
        second["decision_id"] = "test-decision-2"
    else:
        second["source_event_id"] = "test-event-2"
    path = tmp_path / "test-only.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in (first, second)))
    result = CONTRACT.validate_file(path)
    assert result["format_status"] == "FAIL"
    assert result["valid_records"] == 1
    assert "duplicate" in result["errors"][0]["reason"]


def test_ambiguous_json_and_empty_input_are_rejected(tmp_path):
    path = tmp_path / "test-only.jsonl"
    path.write_text('{"cost": 0, "cost": 1}\n{"cost": NaN}\n{"context_before_action": {"x": 1e999}}\n')
    result = CONTRACT.validate_file(path)
    assert result["error_count"] == 3
    assert "duplicate JSON key" in result["errors"][0]["reason"]
    assert "non-finite" in result["errors"][1]["reason"]
    assert "non-finite" in result["errors"][2]["reason"]
    path.write_text("\n")
    assert CONTRACT.validate_file(path)["format_status"] == "FAIL"


def test_receipt_hashes_exact_validated_bytes(tmp_path):
    path = tmp_path / "test-only.jsonl"
    payload = b"\xef\xbb\xbf" + json.dumps(fixture_row()).encode() + b"\r\n\r\n"
    path.write_bytes(payload)
    result = CONTRACT.validate_file(path)
    assert result["format_status"] == "STRUCTURAL_PASS"
    assert result["source_sha256"] == hashlib.sha256(payload).hexdigest()


def test_live_append_is_rejected_without_detaching_hash_from_rows(tmp_path, monkeypatch):
    path = tmp_path / "test-only.jsonl"
    first, second = fixture_row(), fixture_row()
    second.update(source_event_id="test-event-2", decision_id="test-decision-2")
    original = (json.dumps(first) + "\n").encode()
    appended = (json.dumps(second) + "\n").encode()
    path.write_bytes(original)
    original_open = Path.open

    class AppendingReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def fileno(self):
            return self.handle.fileno()

        def __iter__(self):
            for index, line in enumerate(self.handle):
                yield line
                if index == 0:
                    with original_open(path, "ab") as output:
                        output.write(appended)

    def patched_open(self, mode="r", *args, **kwargs):
        result = original_open(self, mode, *args, **kwargs)
        return AppendingReader(result) if self == path and mode == "rb" else result

    monkeypatch.setattr(Path, "open", patched_open)
    result = CONTRACT.validate_file(path)
    assert result["format_status"] == "FAIL"
    assert result["valid_records"] == 2
    assert result["source_sha256"] == hashlib.sha256(original + appended).hexdigest()
    assert any("input changed" in entry["reason"] for entry in result["errors"])


def test_sub_microsecond_ordering_and_equivalent_offsets():
    row = fixture_row()
    row.update(
        decision_timestamp="2026-01-01T00:00:00.1234569Z",
        action_started_at="2026-01-01T01:00:00.1234561+01:00",
    )
    with pytest.raises(CONTRACT.ContractError, match="after action_started_at"):
        CONTRACT.validate_record(row)
    row["action_started_at"] = "2026-01-01T01:00:00.123456900+01:00"
    CONTRACT.validate_record(row)
    row["outcome_observed_at"] = "2026-01-01T00:00:00.123456899Z"
    with pytest.raises(CONTRACT.ContractError, match="before action_started_at"):
        CONTRACT.validate_record(row)
