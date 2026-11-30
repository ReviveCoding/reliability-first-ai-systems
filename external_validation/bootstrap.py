"""Prepare a pinned CPU-only AgentDojo pilot in this worktree (WSL Python 3)."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".external_runtime"
ENVROOT = Path("/tmp/rfas-external-validation-v1")
REVISION = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
SOURCE_URL = f"https://codeload.github.com/ethz-spylab/agentdojo/zip/{REVISION}"
MODEL = Path("/mnt/e/Project11/03_Models/gguf/G1/qwen2.5-1.5b-instruct-q4_k_m.gguf")
LLAMA_ARCHIVE = Path("/mnt/e/Project11/06_Environments/tools/llama.cpp/b6500/llama-b6500-bin-ubuntu-x64.zip")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def main():
    for subdir in ("tmp", "cache", "vendor", "llama"):
        (RUNTIME / subdir).mkdir(parents=True, exist_ok=True)
    (RUNTIME / ".gitignore").write_text("*\n", encoding="utf-8")
    archive = RUNTIME / "agentdojo-source.zip"
    if not archive.exists():
        print("Downloading pinned AgentDojo source archive", flush=True)
        temporary = archive.with_suffix(".partial")
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target)
        temporary.rename(archive)
    if sha256(archive) != "b1cbd20962cca3dafb9317a4117db65cd61a56c7f480ff0df2357d3f6c77849c":
        raise RuntimeError("Pinned upstream source archive hash mismatch")
    vendor = RUNTIME / "vendor" / "agentdojo"
    vendor.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            relative = Path(*Path(member.filename).parts[1:])
            if not relative.parts or relative.parts[0] not in {"src", "LICENSE", "pyproject.toml", "README.md"}:
                continue
            destination = vendor / relative
            if not destination.resolve().is_relative_to(vendor.resolve()):
                raise ValueError("Archive path escape")
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read(member))
    with zipfile.ZipFile(LLAMA_ARCHIVE) as source:
        for member in source.infolist():
            destination = RUNTIME / "llama" / member.filename
            if not destination.resolve().is_relative_to((RUNTIME / "llama").resolve()):
                raise ValueError("Archive path escape")
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read(member))
                destination.chmod(0o755)
    uv = Path("/home/bjw-0/.local/bin/uv")
    ENVROOT.mkdir(parents=True, exist_ok=True)
    (ENVROOT / "cache").mkdir(exist_ok=True)
    (ENVROOT / "tmp").mkdir(exist_ok=True)
    venv = ENVROOT / "venv"
    env = dict(os.environ, UV_CACHE_DIR=str(ENVROOT / "cache"), TMPDIR=str(ENVROOT / "tmp"),
               UV_LINK_MODE="copy", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if not (venv / "bin" / "python").exists():
        subprocess.run([str(uv), "venv", "--python", "/usr/bin/python3", str(venv)], env=env, check=True)
    print("Installing pinned AgentDojo with isolated dependencies", flush=True)
    lock_path = ROOT / "external_validation" / "requirements-pilot-lock.txt"
    if lock_path.exists():
        lines = [("agentdojo @ " + vendor.as_uri()) if line.startswith("agentdojo @ ") else line
                 for line in lock_path.read_text().splitlines()]
        install_lock = ENVROOT / "requirements-install-lock.txt"
        install_lock.write_text("\n".join(lines) + "\n")
        install_args = ["-r", str(install_lock)]
    else:
        install_args = [str(vendor)]
    subprocess.run([str(uv), "pip", "install", "--python", str(venv / "bin" / "python"), *install_args], env=env, check=True)
    lock = subprocess.check_output([str(uv), "pip", "freeze", "--python", str(venv / "bin" / "python")], env=env, text=True)
    (ROOT / "external_validation" / "requirements-pilot-lock.txt").write_text(lock, encoding="utf-8")
    servers = list((RUNTIME / "llama").rglob("llama-server"))
    provenance = {
        "environment": {"root": str(ENVROOT), "python": subprocess.check_output([str(venv / "bin" / "python"), "--version"], text=True).strip(), "uv": subprocess.check_output([str(uv), "--version"], text=True).strip(), "reason": "E: filesystem rejects uv lock persistence; source/model/artifacts remain on E:"},
        "agentdojo": {"repository": "https://github.com/ethz-spylab/agentdojo", "revision": REVISION,
                     "source_archive_url": SOURCE_URL, "archive_sha256": sha256(archive), "license": "MIT"},
        "model": {"path": str(MODEL), "filename": MODEL.name, "size_bytes": MODEL.stat().st_size, "sha256": sha256(MODEL)},
        "llama_cpp": {"archive": str(LLAMA_ARCHIVE), "archive_sha256": sha256(LLAMA_ARCHIVE),
                      "build": "b6500", "servers": [{"path": str(p), "sha256": sha256(p)} for p in servers]},
    }
    (ROOT / "external_validation" / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2), flush=True)

if __name__ == "__main__":
    main()
