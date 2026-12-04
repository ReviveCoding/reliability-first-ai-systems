import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

import run_all_v13 as runner
from v13_runs import active_root


def track_result(*args):
    output = Path(args[-1])
    output.mkdir(parents=True)
    (output / "proof").write_text("fresh")
    return {"promotion": {"status": "done"}}


def test_force_preserves_other_tracks_and_source(tmp_path):
    original = tmp_path / "full_v13/results"
    for name in ("a", "abc", "a_receipt_attack"):
        (original / name).mkdir(parents=True)
        (original / name / "proof").write_text("original")
    (original / "verification_receipt.json").write_text("old")
    with patch.object(runner.agent_control_v13, "run", track_result):
        with pytest.raises(FileExistsError):
            runner.run(tmp_path, tracks=["a"])
        runner.run(tmp_path, tracks=["a"], force=True)
    current = active_root(tmp_path) / "full_v13/results"
    assert (current / "a/proof").read_text() == "fresh"
    assert (original / "a/proof").read_text() == "original"
    assert (current / "abc/proof").read_text() == (current / "a_receipt_attack/proof").read_text() == "original"
    assert not (current / "verification_receipt.json").exists()
    with patch.object(runner.agent_control_v13, "run", track_result), patch.object(
        runner.box_correction_v13, "run", side_effect=RuntimeError("interrupted")
    ), pytest.raises(RuntimeError, match="interrupted"):
        runner.run(tmp_path, tracks=["a", "abc"], force=True)
    assert active_root(tmp_path) / "full_v13/results" == current


def test_concurrent_publication_detects_changed_parent(tmp_path):
    barrier = threading.Barrier(2)

    def complete(*args):
        result = track_result(*args)
        barrier.wait(timeout=10)
        return result

    with patch.object(runner.agent_control_v13, "run", complete), patch.object(
        runner.box_correction_v13, "run", complete
    ), ThreadPoolExecutor(2) as pool:
        jobs = {name: pool.submit(runner.run, tmp_path, tracks=[name], force=True) for name in ("a","abc")}
        conflicts = [name for name, job in jobs.items() if isinstance(job.exception(), RuntimeError)]
        assert len(conflicts) == 1
    with patch.object(runner.agent_control_v13, "run", track_result), patch.object(
        runner.box_correction_v13, "run", track_result
    ):
        runner.run(tmp_path, tracks=conflicts, force=True)
    base = active_root(tmp_path) / "full_v13/results"
    assert (base / "a/proof").read_text() == (base / "abc/proof").read_text() == "fresh"


def test_missing_raw_and_quick_run_cannot_publish_full_report(tmp_path):
    import build_v13_artifacts
    with patch.object(runner.agent_control_v13, "run", track_result):
        runner.run(tmp_path, force=True, tracks=["a"], quick=True)
    with pytest.raises(ValueError, match="full published run"):
        build_v13_artifacts.run(tmp_path, tmp_path / "report")
    assert not (tmp_path / "report").exists()
