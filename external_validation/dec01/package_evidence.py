"""Package derived observations and document their digests without including data or model inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from .verify import HERE, digest, verify


def package(raw, path):
    if path.exists():
        raise FileExistsError(path)
    verify(raw)
    patterns = {
        "kitti_argmax": ["*.json", "predictions.jsonl.gz"],
        "kitti_per_class": ["*.json", "predictions.jsonl.gz"],
        "penn_fudan": ["*.json", "predictions.jsonl.gz"],
        "penn_control": ["*.json"],
        "artifact_recovery": ["summary.json", "decisions.jsonl", "observations.jsonl", "intake.json", "readback.json"],
        "maintenance": ["*.json", "results/*.json"],
        "benign_agent": ["episodes.json", "summary.json"],
    }
    allowed = [raw / "routing.json"]
    for directory, globs in patterns.items():
        for pattern in globs:
            matches = sorted((raw / directory).glob(pattern))
            if not matches:
                raise FileNotFoundError(f"{directory}/{pattern}")
            allowed.extend(matches)
    paths = {f.relative_to(raw).as_posix(): f for f in allowed}
    paths["EXPERIMENT_REPORT.md"] = HERE / "README.md"
    for name in ("protocol.json", "vision_amendment.json", "controlled_protocol.json", "benign_protocol.json"):
        paths["protocols/" + name] = HERE / name
    manifest = {name: digest(f) for name, f in sorted(paths.items())}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        temp = Path(d) / path.name
        with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as out:
            for name, f in sorted(paths.items()):
                out.write(f, name)
            out.writestr("SHA256.json", json.dumps(manifest, indent=2) + "\n")
        with zipfile.ZipFile(temp) as test:
            if test.testzip() is not None or set(test.namelist()) != set(manifest) | {"SHA256.json"}:
                raise ValueError("Incomplete evidence archive")
            for name, expected in manifest.items():
                with test.open(name) as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError(name)
        temp.rename(path)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest(path), "hashed_members": len(manifest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.raw, args.output)))
