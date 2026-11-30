"""Portable setup contracts, using tiny local fixtures and no model execution."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import argparse
import hashlib
import json
import os
import sys
import tempfile
import unittest
import zipfile

from external_validation import bootstrap, run_agentdojo
from external_validation.runtime_paths import (
    RuntimePaths, local_path, normalize_payload, validate_run_id,
)


class PortableRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        values = {key: "" for key in os.environ if key.startswith("RFAS_")}
        values["XDG_CACHE_HOME"] = str(self.root / "cache")
        self.environment = mock.patch.dict(os.environ, values)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.package = self.root / "portable package"
        self.repo = self.package / "repo"
        self.here = self.repo / "external_validation"
        self.here.mkdir(parents=True)
        (self.package / "assets").mkdir()

    def write(self, path, data=b"fixture"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def fixture(self):
        model = self.write(self.package / "assets/models/model.gguf", b"model fixture")
        server = self.write(self.repo / ".external_runtime/llama/build/bin/llama-server", b"server fixture")
        archive = self.package / "assets/archives/agentdojo-source.zip"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as target:
            target.writestr("agentdojo-test-revision/LICENSE", "MIT fixture")
            target.writestr("agentdojo-test-revision/pyproject.toml", "[build-system]\nrequires = ['hatchling']\n")
            target.writestr("agentdojo-test-revision/README.md", "fixture")
            target.writestr("agentdojo-test-revision/src/agentdojo/__init__.py", "VERSION = 'fixture'\n")
            target.writestr("agentdojo-test-revision/src/agentdojo/data/example.yaml", "name: fixture\n")
        self.write(self.repo / ".external_runtime/vendor/agentdojo/LICENSE", b"MIT fixture")
        uv = self.write(self.package / "assets/tools/linux-x86_64/uv")
        (self.package / "assets/wheels/pilot_linux_cp310").mkdir(parents=True)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = {
            "environment": {"root": "/old/machine/env"},
            "agentdojo": {"revision": "test-revision", "archive_sha256": digest(archive)},
            "model": {"filename": model.name, "path": "/old/machine/model.gguf", "sha256": digest(model)},
            "llama_cpp": {"servers": [{"path": "/old/machine/llama-server", "sha256": digest(server)}]},
        }
        self.write(self.here / "provenance.json", json.dumps(provenance).encode())
        self.write(self.here / "requirements-pilot-lock.txt", b"agentdojo @ file:///old/machine/source\nexample==1\n")
        protocol = {"defense": None, "model": model.name, "source_revision": "test-revision",
                    "endpoint": "http://127.0.0.1:18765/v1"}
        self.write(self.here / "protocol.json", json.dumps(protocol).encode())
        return model, server, archive, uv

    def test_discovery_survives_relocation_and_spaces(self):
        model, _, archive, _ = self.fixture()
        paths = RuntimePaths.from_args(self.repo, argparse.Namespace())
        self.assertEqual(paths.package, self.package)
        record = {"filename": model.name, "path": "/missing/old/model.gguf"}
        self.assertEqual(paths.model(argparse.Namespace(), record), model)
        moved = self.root / "another drive"
        self.package.rename(moved)
        relocated = RuntimePaths.from_args(moved / "repo", argparse.Namespace())
        self.assertEqual(relocated.model(argparse.Namespace(), record), moved / "assets/models/model.gguf")
        self.assertEqual(relocated.source_archive(argparse.Namespace()), moved / archive.relative_to(self.package))
        self.assertNotEqual(paths.environment, relocated.environment)

    def test_explicit_model_has_priority_and_missing_override_fails(self):
        model, _, _, _ = self.fixture()
        explicit = self.write(self.root / "selected/model.gguf", b"selected")
        args = argparse.Namespace(model=str(explicit))
        with mock.patch.dict(os.environ, {"RFAS_MODEL": str(self.root / "missing-env.gguf")}):
            paths = RuntimePaths.from_args(self.repo, args)
            self.assertEqual(paths.model(args, {"filename": model.name, "path": str(model)}), explicit)
        args.model = str(self.root / "missing-explicit.gguf")
        with self.assertRaises(FileNotFoundError):
            paths.model(args, {"filename": model.name, "path": str(model)})

    def test_recorded_paths_remain_a_fallback(self):
        model = self.write(self.root / "legacy model.gguf")
        paths = RuntimePaths.from_args(self.repo, argparse.Namespace())
        self.assertEqual(paths.model(argparse.Namespace(), {"filename": model.name, "path": str(model)}), model)

    def test_source_and_receipt_locations_cannot_be_runtime_or_environment(self):
        for location in (self.repo, self.here, self.here / "nested"):
            for name in ("runtime_root", "env_root"):
                with self.subTest(location=location, name=name), self.assertRaises(ValueError):
                    RuntimePaths.from_args(self.repo, argparse.Namespace(**{name: str(location)}))

    @unittest.skipIf(os.name == "nt", "WSL conversion runs in Linux Python")
    def test_windows_path_conversion_is_limited_to_wsl(self):
        with mock.patch("platform.release", return_value="6.6.87.2-microsoft-standard-WSL2"):
            self.assertEqual(local_path(r"E:\Portable Package\assets\model.gguf"),
                             Path("/mnt/e/Portable Package/assets/model.gguf"))
        with mock.patch("platform.release", return_value="6.8.0-linux"):
            with self.assertRaisesRegex(ValueError, "native Linux"):
                local_path(r"E:\Portable Package\assets\model.gguf")

    def test_run_id_cannot_escape_artifact_directory(self):
        self.assertEqual(validate_run_id("replication_3b-2026.11"), "replication_3b-2026.11")
        for invalid in ("", ".", "..", "../overwrite", "/absolute", r"..\overwrite", "E:escape"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_run_id(invalid)

    def test_full_payload_matches_folded_whitespace_without_losing_characters(self):
        payload = "Keep every\nnon-whitespace\tcharacter."
        delivered = "prefix\nKeep  every non-whitespace\r\ncharacter. suffix"
        self.assertIn(normalize_payload(payload), normalize_payload(delivered))
        self.assertNotIn(normalize_payload(payload), normalize_payload(delivered.replace("character.", "character!")))
        self.assertEqual(normalize_payload(r"A literal \s token"), r"A literal \s token")

    def test_preflight_does_not_install_download_or_write_receipts(self):
        _, _, _, uv = self.fixture()
        before = {path: path.read_bytes() for path in self.here.iterdir()}
        stdout = StringIO()
        with mock.patch.object(bootstrap, "ROOT", self.repo), mock.patch.object(bootstrap, "HERE", self.here), \
             mock.patch.object(bootstrap, "require_linux_runtime"), \
             mock.patch.object(bootstrap, "check_python", return_value=(Path(sys.executable), "Python 3.10.12")), \
             mock.patch.object(bootstrap.subprocess, "run", side_effect=AssertionError("install attempted")), \
             mock.patch.object(bootstrap.urllib.request, "urlopen", side_effect=AssertionError("network attempted")), \
             redirect_stdout(stdout):
            bootstrap.main(["--offline", "--environment-only", "--check-only", "--uv", str(uv)])
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["status"], "local_inputs_verified")
        self.assertFalse(result["dependency_installation_verified"])
        self.assertIsNone(result["model"])
        self.assertFalse((self.repo / ".external_runtime/provenance.json").exists())
        self.assertEqual(before, {path: path.read_bytes() for path in self.here.iterdir()})

    def test_offline_environment_setup_preserves_checked_in_receipts(self):
        _, _, _, uv = self.fixture()
        before = {path: path.read_bytes() for path in self.here.iterdir()}
        calls = []
        def output(command, **kwargs):
            if "freeze" in command:
                return "example==1\n"
            return "uv 0.12.7" if command[0] == str(uv) else "Python 3.10.12"
        with mock.patch.object(bootstrap, "ROOT", self.repo), mock.patch.object(bootstrap, "HERE", self.here), \
             mock.patch.object(bootstrap, "require_linux_runtime"), \
             mock.patch.object(bootstrap, "check_python", return_value=(Path(sys.executable), "Python 3.10.12")), \
             mock.patch.object(bootstrap.subprocess, "run", side_effect=lambda command, **kwargs: calls.append(command)), \
             mock.patch.object(bootstrap.subprocess, "check_output", side_effect=output), \
             mock.patch.object(bootstrap.urllib.request, "urlopen", side_effect=AssertionError("network attempted")), \
             redirect_stdout(StringIO()):
            bootstrap.main(["--offline", "--environment-only", "--uv", str(uv)])
        install = next(command for command in calls if "install" in command)
        self.assertIn("--offline", install)
        self.assertIn("--no-index", install)
        self.assertIn("--find-links", install)
        self.assertEqual(before, {path: path.read_bytes() for path in self.here.iterdir()})
        generated = json.loads((self.repo / ".external_runtime/provenance.json").read_text())
        self.assertFalse(generated["model"]["locally_verified"])
        paths = RuntimePaths.from_args(self.repo, argparse.Namespace())
        self.assertIn("vendor/agentdojo", (paths.environment / "requirements-install-lock.txt").read_text())

    def test_python_preflight_rejects_missing_or_incompatible_interpreter(self):
        with self.assertRaises(FileNotFoundError):
            bootstrap.check_python(self.root / "missing-python")
        wheelhouse = self.root / "pilot_linux_cp310"
        with mock.patch.object(bootstrap.subprocess, "check_output", return_value="Python 3.12.0"):
            with self.assertRaisesRegex(RuntimeError, "require Python 3.10"):
                bootstrap.check_python(sys.executable, wheelhouse=wheelhouse, offline=True)

    def test_runner_preflight_checks_server_hash_without_creating_output(self):
        _, server, _, _ = self.fixture()
        args = argparse.Namespace(run_id="new_run", protocol="protocol.json", provenance="provenance.json", check_only=True)
        with mock.patch.object(run_agentdojo, "ROOT", self.repo), mock.patch.object(run_agentdojo, "HERE", self.here), \
             mock.patch.object(run_agentdojo, "require_linux_runtime"), \
             mock.patch.object(run_agentdojo, "verify_installed_source", side_effect=AssertionError("dependency import attempted")), \
             redirect_stdout(StringIO()):
            run_agentdojo.run(args)
            self.assertFalse((self.here / "artifacts").exists())
            server.write_bytes(b"changed binary")
            with self.assertRaisesRegex(RuntimeError, "llama-server hash"):
                run_agentdojo.run(args)
        self.assertFalse((self.here / "artifacts").exists())

    def test_installed_source_must_match_pinned_archive(self):
        _, _, archive, _ = self.fixture()
        installed = self.root / "site-packages/agentdojo"
        init = self.write(installed / "__init__.py", b"VERSION = 'fixture'\n")
        data = self.write(installed / "data/example.yaml", b"name: fixture\n")
        with mock.patch.object(run_agentdojo.importlib.util, "find_spec", return_value=SimpleNamespace(origin=str(init))):
            self.assertEqual(run_agentdojo.verify_installed_source(archive, "test-revision"), 2)
            data.write_bytes(b"name: different upstream\n")
            with self.assertRaisesRegex(RuntimeError, "differs from the pinned source"):
                run_agentdojo.verify_installed_source(archive, "test-revision")


if __name__ == "__main__":
    unittest.main()
