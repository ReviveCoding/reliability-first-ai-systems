"""Prepare the pinned CPU pilot on Linux/WSL without changing historical receipts."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile

if __package__:
    from .runtime_paths import RuntimePaths, add_path_arguments, local_path, option, require_linux_runtime
else:
    from runtime_paths import RuntimePaths, add_path_arguments, local_path, option, require_linux_runtime

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "external_validation"
REVISION = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
SOURCE_URL = f"https://codeload.github.com/ethz-spylab/agentdojo/zip/{REVISION}"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected, label):
    if sha256(path) != expected:
        raise RuntimeError(f"{label} hash mismatch: {path}")


def check_python(value, *, wheelhouse=None, offline=False):
    executable = local_path(shutil.which(str(value)) or value)
    if not executable.is_file():
        raise FileNotFoundError(f"Python interpreter not found: {executable}")
    version = subprocess.check_output([str(executable), "--version"], text=True,
                                      stderr=subprocess.STDOUT, timeout=10).strip()
    match = re.fullmatch(r"Python (\d+)\.(\d+)\.\d+.*", version)
    if not match or int(match[1]) != 3 or int(match[2]) < 10:
        raise RuntimeError(f"Python 3.10 or newer is required: {version}")
    if offline and wheelhouse and wheelhouse.name == "pilot_linux_cp310" and int(match[2]) != 10:
        raise RuntimeError("The packaged pilot_linux_cp310 wheels require Python 3.10; set --python / RFAS_PYTHON")
    return executable, version


def extract_archive(archive, destination, *, source_tree=False):
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            relative = Path(*Path(member.filename).parts[1:]) if source_tree else Path(member.filename)
            if not relative.parts or (source_tree and relative.parts[0] not in {
                "src", "LICENSE", "pyproject.toml", "README.md"
            }):
                continue
            target = destination / relative
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive path escape")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(member))
                if not source_tree:
                    target.chmod(0o755)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    for name in ("agentdojo-archive", "llama-archive", "wheelhouse", "uv", "python"):
        parser.add_argument(f"--{name}", help=f"Explicit input; or RFAS_{name.replace('-', '_').upper()}")
    parser.add_argument("--offline", action="store_true", help="Use local archives, wheels/cache; prohibit uv/network downloads")
    parser.add_argument("--environment-only", action="store_true", help="Prepare the audit environment without model weights or llama.cpp")
    parser.add_argument("--check-only", action="store_true", help="Validate local input hashes and paths without writing/installing anything")
    args = parser.parse_args(argv)
    require_linux_runtime()
    paths = RuntimePaths.from_args(ROOT, args)
    provenance = json.loads((HERE / "provenance.json").read_text(encoding="utf-8"))
    archive = paths.source_archive(args, required=args.offline or args.check_only)
    uv = paths.uv(args)
    wheelhouse = paths.wheelhouse(args)
    python = option(args, "python") or shutil.which("python3.10") or sys.executable
    venv = paths.environment / "venv"
    effective_python = venv / "bin" / "python" if (venv / "bin" / "python").exists() else python
    effective_python, python_version = check_python(effective_python, wheelhouse=wheelhouse, offline=args.offline)
    model = None if args.environment_only else paths.model(args, provenance["model"])
    llama_archive = None if args.environment_only else paths.llama_archive(args, provenance["llama_cpp"])
    if model:
        verify(model, provenance["model"]["sha256"], "Recorded model")
    if llama_archive:
        verify(llama_archive, provenance["llama_cpp"]["archive_sha256"], "Pinned llama.cpp archive")
    if archive.is_file():
        verify(archive, provenance["agentdojo"]["archive_sha256"], "Pinned upstream source archive")
    config = dict(paths.as_dict(), source_archive=str(archive), uv=str(uv), python=str(python),
                  uv_executable=os.access(uv, os.X_OK),
                  effective_python=str(effective_python), python_version=python_version,
                  wheelhouse=str(wheelhouse) if wheelhouse else None,
                  model=str(model) if model else None,
                  llama_archive=str(llama_archive) if llama_archive else None,
                  offline=args.offline, environment_only=args.environment_only)
    if args.check_only:
        print(json.dumps(dict(config, status="local_inputs_verified", dependency_installation_verified=False), indent=2))
        return
    if not os.access(uv, os.X_OK):
        uv.chmod(uv.stat().st_mode | 0o111)
    paths.runtime.mkdir(parents=True, exist_ok=True)
    (paths.runtime / ".gitignore").write_text("*\n", encoding="utf-8")
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading pinned AgentDojo source archive", flush=True)
        temporary = archive.with_suffix(".partial")
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target)
        verify(temporary, provenance["agentdojo"]["archive_sha256"], "Pinned upstream source archive")
        temporary.replace(archive)
    vendor = paths.runtime / "vendor" / "agentdojo"
    extract_archive(archive, vendor, source_tree=True)
    if llama_archive:
        extract_archive(llama_archive, paths.runtime / "llama")
    for folder in (paths.environment, paths.environment / "cache", paths.environment / "tmp"):
        folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UV_CACHE_DIR=str(paths.environment / "cache"),
               TMPDIR=str(paths.environment / "tmp"), UV_LINK_MODE="copy",
               UV_PYTHON_DOWNLOADS="never", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    uv_command = [str(uv), *(["--offline"] if args.offline else [])]
    if not (venv / "bin" / "python").exists():
        subprocess.run([*uv_command, "venv", "--python", str(python), str(venv)], env=env, check=True)
    lock_path = HERE / "requirements-pilot-lock.txt"
    lines = [("agentdojo @ " + vendor.as_uri()) if line.startswith("agentdojo @ ") else line
             for line in lock_path.read_text(encoding="utf-8").splitlines()]
    install_lock = paths.environment / "requirements-install-lock.txt"
    install_lock.write_text("\n".join(lines) + "\n", encoding="utf-8")
    install_args = ["-r", str(install_lock)]
    if wheelhouse:
        install_args += ["--find-links", str(wheelhouse)]
    if args.offline:
        install_args += ["--no-index"]
    print("Installing pinned AgentDojo with isolated dependencies", flush=True)
    subprocess.run([*uv_command, "pip", "install", "--python", str(venv / "bin" / "python"),
                    *install_args], env=env, check=True)
    lock = subprocess.check_output([str(uv), "pip", "freeze", "--python", str(venv / "bin" / "python")],
                                   env=env, text=True)
    (paths.runtime / "requirements-installed.txt").write_text(lock, encoding="utf-8")
    local_provenance = copy.deepcopy(provenance)
    local_provenance["environment"] = {
        "root": str(paths.environment),
        "python": subprocess.check_output([str(venv / "bin" / "python"), "--version"], text=True).strip(),
        "uv": subprocess.check_output([str(uv), "--version"], text=True).strip(),
        "reason": "Machine-local environment/cache is rebuilt independently from portable source and assets.",
    }
    local_provenance["model"]["path"] = str(model) if model else None
    local_provenance["model"]["locally_verified"] = model is not None
    local_provenance["llama_cpp"]["archive"] = str(llama_archive) if llama_archive else None
    local_provenance["llama_cpp"]["servers"] = []
    if llama_archive:
        server = paths.server(args, provenance["llama_cpp"])
        expected = {item["sha256"] for item in provenance["llama_cpp"]["servers"]}
        digest = sha256(server)
        if digest not in expected:
            raise RuntimeError("Extracted llama-server hash mismatch")
        local_provenance["llama_cpp"]["servers"] = [{"path": str(server), "sha256": digest}]
    local_provenance["local_configuration"] = config
    (paths.runtime / "provenance.json").write_text(json.dumps(local_provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(local_provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
