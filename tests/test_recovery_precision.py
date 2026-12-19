"""Additional timestamp checks for the current recovery validator."""

from pathlib import Path
import importlib.util
import runpy

import pytest

fixture_row = runpy.run_path(str(Path(__file__).with_name("test_recovery_log_contract.py")))["fixture_row"]


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "validate_recovery_logs.py"
SPEC = importlib.util.spec_from_file_location("current_recovery_log_contract", MODULE_PATH)
CONTRACT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTRACT)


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
