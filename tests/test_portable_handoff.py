"""Offline restoration contracts for the original research handoff."""
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import pytest

MODULE = Path(__file__).resolve().parents[1] / "tools/portable_handoff.py"
spec = importlib.util.spec_from_file_location("portable_handoff", MODULE)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/absolute", "a\\b", "a/../../outside", "a//b", "a/./b"])
def test_payload_paths_cannot_leave_package(tmp_path, name):
    with pytest.raises(ValueError):
        handoff.relative_file(tmp_path, name)


def test_bad_zip_is_rejected_before_creating_destination(tmp_path):
    path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("valid.txt", "content")
        archive.writestr("../outside.txt", "invalid")
    destination = tmp_path / "extracted"
    with pytest.raises(ValueError):
        handoff.extract_new(path, destination)
    assert not destination.exists()
    assert not (tmp_path / "outside.txt").exists()


@pytest.fixture
def package(tmp_path, monkeypatch):
    repo = tmp_path / "source with spaces"
    repo.mkdir()
    handoff.run(["git", "init", "-b", "main", str(repo)])
    (repo / "tools").mkdir()
    shutil.copyfile(MODULE, repo / "tools/portable_handoff.py")
    (repo / "docs").mkdir()
    (repo / "docs/PORTABLE_HANDOFF.md").write_text("Offline restore fixture\n")
    (repo / "README.md").write_text("Research fixture\n")
    (repo / ".gitignore").write_text("external_validation/artifacts/\n")
    evidence = repo / "external_validation/evidence"
    evidence.mkdir(parents=True)
    with zipfile.ZipFile(evidence / "recorded.zip", "w") as archive:
        archive.writestr("nested/outcomes.json", "{\"authentic_fixture\": false}")
    (repo / "external_validation/evidence_manifest.json").write_text(json.dumps({
        "archives": [{"path": "evidence/recorded.zip", "run_id": "recorded_fixture"}]}))
    handoff.git(repo, "config", "handoff.machineOnly", "must-not-travel")
    handoff.git(repo, "add", ".")
    handoff.git(repo, "-c", "user.name=Restore Test", "-c", "user.email=restore@example.invalid", "commit", "-m", "Fixture")
    originals = {}
    for name in handoff.ORIGINAL_HASHES:
        source = tmp_path / name
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("original/data.txt", name)
        originals[name] = source
    monkeypatch.setattr(handoff, "ORIGINAL_HASHES", {name: handoff.digest(path) for name, path in originals.items()})
    root = tmp_path / "handoff before move"
    model = root / "assets/models/fixture.bin"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"test input")
    result = handoff.build(Namespace(package_root=root, repo=repo,
        original_v13=originals[handoff.ORIGINAL_V13], original_report=originals[handoff.ORIGINAL_REPORT],
        published_report=None, receipt=[]))
    return root, result


def test_bundle_restores_offline_after_move_with_standalone_git(package, tmp_path):
    root, built = package
    moved = tmp_path / "new path with spaces"
    root.rename(moved)
    result = handoff.restore(Namespace(package_root=moved, destination=None, zip_crc=True,
                                      with_originals=True, with_evidence=True))
    restored = moved / "repo"
    assert result["standalone_git_directory"] is True
    assert (restored / ".git").is_dir()
    assert handoff.git(restored, "rev-parse", "HEAD") == built["source_commit"]
    assert handoff.git(restored, "status", "--porcelain") == ""
    assert handoff.git(restored, "remote", "get-url", "origin") == handoff.REPOSITORY_URL
    assert "must-not-travel" not in (restored / ".git/config").read_text()
    assert (moved / "original_v13/original/data.txt").exists()
    assert (restored / "external_validation/artifacts/recorded_fixture/nested/outcomes.json").exists()


def test_changed_payload_blocks_restore_before_any_checkout(package):
    root, _ = package
    (root / "assets/models/fixture.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed payload"):
        handoff.restore(Namespace(package_root=root, destination=None, zip_crc=False,
                                  with_originals=False, with_evidence=False))
    assert not (root / "repo").exists()


def test_existing_destination_is_not_overwritten(package):
    root, _ = package
    destination = root / "repo"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_bytes(b"preserve user work")
    with pytest.raises(FileExistsError):
        handoff.restore(Namespace(package_root=root, destination=None, zip_crc=False,
                                  with_originals=False, with_evidence=False))
    assert sentinel.read_bytes() == b"preserve user work"


def test_transport_zip_excludes_working_state(package, tmp_path):
    root, _ = package
    (root / "repo").mkdir()
    (root / "repo/private-machine-config.txt").write_text("not a payload")
    output = tmp_path / "transport.zip"
    result = handoff.package_archive(Namespace(package_root=root, output=output))
    with zipfile.ZipFile(output) as archive:
        assert "repository.bundle" in archive.namelist()
        assert "repo/private-machine-config.txt" not in archive.namelist()
        assert archive.testzip() is None
    assert result["sha256"] == handoff.digest(output)


def test_original_identity_is_required_even_if_manifest_is_rewritten(package):
    root, _ = package
    original = root / "originals" / handoff.ORIGINAL_V13
    original.write_bytes(b"replacement")
    path = root / handoff.MANIFEST
    manifest = json.loads(path.read_text())
    for row in manifest["files"]:
        if row["path"] == f"originals/{handoff.ORIGINAL_V13}":
            row.update(bytes=original.stat().st_size, sha256=handoff.digest(original))
    handoff.write_json(path, manifest)
    lines = [f"{row['sha256']}  {row['path']}" for row in manifest["files"]]
    lines.append(f"{handoff.digest(path)}  {handoff.MANIFEST}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Original archive identity changed"):
        handoff.verify(root)


def test_manifest_changes_require_matching_transfer_checksum(package):
    root, _ = package
    path = root / handoff.MANIFEST
    manifest = json.loads(path.read_text())
    manifest["source_commit"] = "0" * 40
    handoff.write_json(path, manifest)
    with pytest.raises(ValueError, match="manifest checksum mismatch"):
        handoff.verify(root)


def test_mandatory_bundle_cannot_be_omitted_from_both_indexes(package):
    root, _ = package
    path = root / handoff.MANIFEST
    manifest = json.loads(path.read_text())
    manifest["files"] = [row for row in manifest["files"] if row["path"] != "repository.bundle"]
    handoff.write_json(path, manifest)
    lines = [f"{row['sha256']}  {row['path']}" for row in manifest["files"]]
    lines.append(f"{handoff.digest(path)}  {handoff.MANIFEST}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Required payload absent"):
        handoff.verify(root)
