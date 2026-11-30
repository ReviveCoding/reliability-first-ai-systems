"""Build, verify, and restore an offline research handoff using relative paths.

Only explicit research assets and Git objects are copied. Machine Git configuration,
credentials, virtual environments, caches, and external datasets are not exported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import sys
import zipfile

REPOSITORY_URL = "https://github.com/ReviveCoding/reliability-first-ai-systems.git"
ORIGINAL_V13 = "AI_Reliability_Revision_v13.zip"
ORIGINAL_REPORT = "AI_Reliability_Comprehensive_Technical_Report_External_Ready_EN_Package.zip"
ORIGINAL_HASHES = {
    ORIGINAL_V13: "734350d1f275ff2ebf5b1d42d0638af4d034447215e9c7009790771492a5ad1e",
    ORIGINAL_REPORT: "06c26bf793f844fc87c5367c9fbf38e37d4449e1c761fc72ba61bb628d4adb42",
}
MANIFEST = "PORTABLE_MANIFEST.json"
PAYLOAD_ROOTS = ("assets", "originals", "documents", "receipts")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def run(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command[0]}\n{result.stdout}")
    return result.stdout.strip()


def git(repo: Path, *args: str) -> str:
    return run(["git", "-c", f"safe.directory={repo.resolve().as_posix()}",
                "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-C", str(repo), *args])


def relative_file(root: Path, name: str) -> Path:
    rel = PurePosixPath(name)
    if (not name or "\\" in name or ":" in name or rel.is_absolute()
            or rel.as_posix() != name or any(p in (".", "..") for p in rel.parts)):
        raise ValueError(f"Unsafe relative path: {name!r}")
    target = root.joinpath(*rel.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves package: {name!r}")
    if any(p.is_symlink() for p in (target, *target.parents) if p != root.parent):
        raise ValueError(f"Symlink is not a portable payload: {name!r}")
    return target


def zip_members(archive: zipfile.ZipFile, destination: Path) -> list[tuple[zipfile.ZipInfo, Path]]:
    members = []
    seen = set()
    for entry in archive.infolist():
        target = relative_file(destination, entry.filename.rstrip("/"))
        key = entry.filename.rstrip("/").casefold()
        if key in seen or stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError(f"Duplicate or symbolic-link ZIP member: {entry.filename}")
        seen.add(key)
        members.append((entry, target))
    return members


def extract_new(archive_path: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Extraction destination already exists: {destination}")
    with zipfile.ZipFile(archive_path) as archive:
        members = zip_members(archive, destination)
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP CRC mismatch: {bad}")
        destination.mkdir(parents=True)
        for entry, target in members:
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            mode = entry.external_attr >> 16
            if mode & 0o111:
                target.chmod(target.stat().st_mode | 0o111)


def copy_verified(source: Path, destination: Path, expected: str | None = None) -> None:
    actual = digest(source)
    if expected and actual != expected:
        raise ValueError(f"Unexpected original SHA-256: {source.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest(destination) != actual:
            raise FileExistsError(f"Refusing to replace different bytes: {destination}")
    else:
        shutil.copy2(source, destination)
    if digest(destination) != actual:
        raise ValueError(f"Copy verification failed: {destination}")


def wheel_lock(directory: Path) -> None:
    packages = {}
    for wheel in sorted(directory.glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            if len(names) != 1:
                raise ValueError(f"Invalid wheel metadata: {wheel.name}")
            metadata = BytesParser().parsebytes(archive.read(names[0]))
        name = re.sub(r"[-_.]+", "-", metadata["Name"]).lower()
        version = metadata["Version"]
        if name in packages and packages[name][0] != version:
            raise ValueError(f"Conflicting wheel versions for {name}")
        packages.setdefault(name, (version, []))[1].append(digest(wheel))
    if not packages:
        raise ValueError(f"Empty wheelhouse: {directory}")
    lines = ["# Exact delivered wheels, including transitive and build dependencies."]
    for name, (version, hashes) in sorted(packages.items()):
        lines.append(f"{name}=={version} " + " ".join(f"--hash=sha256:{h}" for h in sorted(hashes)))
    (directory / "requirements.lock").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build(args: argparse.Namespace) -> dict:
    root, repo = args.package_root.resolve(), args.repo.resolve()
    if git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Commit the intended source changes before building the handoff.")
    if (root / MANIFEST).exists():
        raise FileExistsError("The package is already sealed; choose a new package root.")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("repository.bundle", "source.zip", "restore.py", "START_HERE.md", MANIFEST, "SHA256SUMS.txt"):
        if relative_file(root, name).exists():
            raise FileExistsError(f"Refusing to overwrite an existing package output: {name}")
    for prefix in PAYLOAD_ROOTS:
        directory = relative_file(root, prefix)
        for path in directory.rglob("*"):
            relative_file(root, path.relative_to(root).as_posix())
    for source, filename in ((args.original_v13, ORIGINAL_V13), (args.original_report, ORIGINAL_REPORT)):
        copy_verified(source, relative_file(root, f"originals/{filename}"), ORIGINAL_HASHES[filename])
    if args.published_report:
        copy_verified(args.published_report, root / "documents" / args.published_report.name)
    for receipt in args.receipt:
        copy_verified(receipt, root / "receipts" / receipt.name)
    for wheelhouse in sorted((root / "assets" / "wheels").glob("*/")):
        wheel_lock(wheelhouse)
    commit = git(repo, "rev-parse", "HEAD")
    git(repo, "bundle", "create", str(root / "repository.bundle"), "--all")
    git(repo, "bundle", "verify", str(root / "repository.bundle"))
    git(repo, "archive", "--format=zip", f"--output={root / 'source.zip'}", commit)
    copy_verified(repo / "tools" / "portable_handoff.py", root / "restore.py")
    copy_verified(repo / "docs" / "PORTABLE_HANDOFF.md", root / "START_HERE.md")
    payload = [root / n for n in ("repository.bundle", "source.zip", "restore.py", "START_HERE.md")]
    for prefix in PAYLOAD_ROOTS:
        payload.extend(p for p in (root / prefix).rglob("*") if p.is_file())
    files = []
    for path in sorted(payload):
        rel = path.relative_to(root).as_posix()
        relative_file(root, rel)
        files.append({"path": rel, "bytes": path.stat().st_size, "sha256": digest(path)})
    manifest = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit, "repository_url": REPOSITORY_URL,
        "git_refs": git(repo, "bundle", "list-heads", str(root / "repository.bundle")).splitlines(),
        "original_v13": f"originals/{ORIGINAL_V13}",
        "original_report": f"originals/{ORIGINAL_REPORT}",
        "supported_prerequisites": {"core": "Python 3.12 and Git; Windows x64 or Linux x86_64",
                                    "pilot": "Python 3.10; Linux x86_64, validated under Ubuntu 22.04 WSL"},
        "external_datasets_included": False,
        "virtual_environments_and_credentials_included": False,
        "files": files,
    }
    write_json(root / MANIFEST, manifest)
    checks = [f"{r['sha256']}  {r['path']}" for r in files]
    checks.append(f"{digest(root / MANIFEST)}  {MANIFEST}")
    (root / "SHA256SUMS.txt").write_text("\n".join(checks) + "\n", encoding="utf-8", newline="\n")
    return {"status": "PASS", "source_commit": commit, "files": len(files),
            "payload_bytes": sum(row["bytes"] for row in files), "package_root": str(root)}


def verify(root: Path, zip_crc: bool = False) -> dict:
    checks = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        checksum, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[0-9a-f]{64}", checksum) or name in checks:
            raise ValueError("Malformed or duplicate checksum row")
        relative_file(root, name)
        checks[name] = checksum
    if checks.get(MANIFEST) != digest(root / MANIFEST):
        raise ValueError("Package manifest checksum mismatch")
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("source_commit", "")):
        raise ValueError("Unsupported or malformed package manifest")
    required = {"repository.bundle", "source.zip", "restore.py", "START_HERE.md",
                f"originals/{ORIGINAL_V13}", f"originals/{ORIGINAL_REPORT}"}
    names = {row["path"] for row in manifest["files"]}
    if not required.issubset(names) or names != set(checks) - {MANIFEST}:
        raise ValueError("Required payload absent or checksum index disagrees with manifest")
    seen, archives = set(), 0
    for row in manifest["files"]:
        name = row["path"]
        if name.casefold() in seen:
            raise ValueError(f"Duplicate manifest path: {name}")
        seen.add(name.casefold())
        if row["sha256"] != checks[name]:
            raise ValueError(f"Manifest/checksum disagreement: {name}")
        path = relative_file(root, name)
        if not path.is_file() or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Missing or changed payload: {name}")
        if zip_crc and path.suffix.lower() in (".zip", ".whl"):
            with zipfile.ZipFile(path) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError(f"ZIP CRC mismatch: {name}: {bad}")
            archives += 1
    for field, filename in (("original_v13", ORIGINAL_V13), ("original_report", ORIGINAL_REPORT)):
        if manifest.get(field) != f"originals/{filename}":
            raise ValueError(f"Unexpected original archive mapping: {field}")
        if digest(relative_file(root, manifest[field])) != ORIGINAL_HASHES[filename]:
            raise ValueError(f"Original archive identity changed: {filename}")
    return {"status": "PASS", "source_commit": manifest["source_commit"],
            "files": len(manifest["files"]), "archives_crc_checked": archives}


def restore(args: argparse.Namespace) -> dict:
    root = args.package_root.resolve()
    checked = verify(root, zip_crc=args.zip_crc)
    destination = (args.destination or root / "repo").resolve()
    if destination.exists():
        raise FileExistsError(f"Repository destination already exists: {destination}")
    if args.with_originals and (destination.parent / "original_v13").exists():
        raise FileExistsError("original_v13 already exists beside the destination; no files were changed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "clone",
         "--no-checkout", "--no-hardlinks", str(root / "repository.bundle"), str(destination)])
    git(destination, "checkout", "-B", "main", checked["source_commit"])
    git(destination, "remote", "set-url", "origin", REPOSITORY_URL)
    if "refs/remotes/origin/main" in git(destination, "for-each-ref", "--format=%(refname)", "refs/remotes/origin/main"):
        git(destination, "branch", "--set-upstream-to=origin/main", "main")
    if not (destination / ".git").is_dir() or git(destination, "status", "--porcelain"):
        raise RuntimeError("Restored repository is not an independent clean checkout")
    if args.with_originals:
        extract_new(root / "originals" / ORIGINAL_V13, destination.parent / "original_v13")
    if args.with_evidence:
        manifest = json.loads((destination / "external_validation/evidence_manifest.json").read_text(encoding="utf-8"))
        for row in manifest["archives"]:
            extract_new(relative_file(destination / "external_validation", row["path"]),
                        relative_file(destination / "external_validation/artifacts", row["run_id"]))
    uv = root / "assets/tools/linux-x86_64/uv"
    if os.name != "nt" and uv.is_file():
        uv.chmod(uv.stat().st_mode | 0o111)
    return {**checked, "repository": str(destination), "standalone_git_directory": True,
            "originals_extracted": args.with_originals, "evidence_extracted": args.with_evidence}


def environment(args: argparse.Namespace) -> dict:
    root = args.package_root.resolve()
    verify(root)
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("The core wheelhouses require Python 3.12; run this command with that interpreter")
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("Packaged core wheels support x86_64 only")
    if sys.platform == "win32":
        house = "core_windows_cp312"
    elif sys.platform == "linux":
        house = "core_linux_cp312"
    else:
        raise RuntimeError("Packaged core wheels support Windows x64 or Linux x86_64")
    repo = (args.destination or root / "repo").resolve()
    venv = (args.venv or repo / ".venv").resolve()
    if not (repo / "requirements-v4-lock.txt").is_file():
        raise FileNotFoundError("Restore the repository before creating its environment")
    if venv.exists():
        raise FileExistsError(f"Environment already exists: {venv}")
    wheels = root / "assets/wheels" / house
    run([sys.executable, "-m", "venv", str(venv)])
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-index",
         "--find-links", str(wheels), "--require-hashes", "-r", str(wheels / "requirements.lock")])
    run([str(python), "-m", "pip", "check"])
    return {"status": "PASS", "python": str(python), "offline": True, "wheelhouse": house}


def package_archive(args: argparse.Namespace) -> dict:
    root = args.package_root.resolve()
    verify(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    output = args.output.resolve()
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists() or output.is_relative_to(root):
        raise FileExistsError("Choose a new archive path outside the package directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    names = [row["path"] for row in manifest["files"]] + [MANIFEST, "SHA256SUMS.txt"]
    with zipfile.ZipFile(output, "x", allowZip64=True) as archive:
        for name in names:
            path = relative_file(root, name)
            mode = zipfile.ZIP_STORED if path.suffix in (".zip", ".whl", ".gguf", ".pt", ".bundle") else zipfile.ZIP_DEFLATED
            archive.write(path, name, compress_type=mode)
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Package archive CRC mismatch: {bad}")
    checksum = digest(output)
    output.with_suffix(output.suffix + ".sha256").write_text(f"{checksum}  {output.name}\n", encoding="utf-8", newline="\n")
    return {"status": "PASS", "archive": str(output), "bytes": output.stat().st_size,
            "sha256": checksum, "entries": len(names), "crc": "PASS"}


def main() -> None:
    if sys.version_info < (3, 12):
        raise SystemExit("Use Python 3.12 or newer for package verification/restoration; core setup requires 3.12.")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("build", "verify", "restore", "environment", "archive"):
        command = sub.add_parser(action)
        command.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parent)
        if action == "build":
            command.add_argument("--repo", type=Path, required=True)
            command.add_argument("--original-v13", type=Path, required=True)
            command.add_argument("--original-report", type=Path, required=True)
            command.add_argument("--published-report", type=Path)
            command.add_argument("--receipt", type=Path, action="append", default=[])
        if action in ("verify", "restore"):
            command.add_argument("--zip-crc", action="store_true")
        if action in ("restore", "environment"):
            command.add_argument("--destination", type=Path)
        if action == "restore":
            command.add_argument("--with-originals", action="store_true")
            command.add_argument("--with-evidence", action="store_true")
        if action == "environment":
            command.add_argument("--venv", type=Path)
        if action == "archive":
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "verify":
        result = verify(args.package_root.resolve(), args.zip_crc)
    else:
        result = {"build": build, "restore": restore, "environment": environment,
                  "archive": package_archive}[args.action](args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
