"""Record real choices between two offline sources while restoring a frozen package."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from statistics import median

BASE = "604ee5acdcc311a5a867e336a892a1885c5374e5"
ACTIONS = ("original_zip", "git_blob")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def append(stream, event):
    stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def git_file(repo, path):
    return subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", "-C", str(repo),
         "show", f"{BASE}:{path}"], check=True, stdout=subprocess.PIPE,
    ).stdout


def run(repo, archive, output):
    repo = repo.resolve()
    recovery = json.loads(git_file(repo, "release/SOURCE_RECOVERY.json"))
    manifest_bytes = git_file(repo, "release/AI_Reliability_Revision_v13_Manifest.json")
    manifest = json.loads(manifest_bytes)
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if archive_hash != recovery["source_package_sha256"]:
        raise ValueError("The archive differs from the frozen source")
    omitted = {row["path"] for row in recovery["raw_results_outside_git"]}
    members = [row for row in manifest["files"] if row["path"] not in omitted]
    if len(members) != 203 or len({r["path"] for r in members}) != len(members):
        raise ValueError("Unexpected frozen population")
    for r in members:
        path = PurePosixPath(r["path"])
        if path.is_absolute() or ".." in path.parts or ":" in str(path) or "\\" in str(path):
            raise ValueError("Invalid manifest path")
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "restored"
    destination.mkdir()
    policy_hash = digest(Path(__file__).read_bytes())
    trial = secrets.token_hex(12)
    probabilities = dict.fromkeys(ACTIONS, 0.5)
    protocol_file = Path(__file__).with_name("protocol.json")
    protocol_hash = digest(protocol_file.read_bytes())
    records = []
    with zipfile.ZipFile(archive) as source, (output / "decisions.jsonl").open("x", encoding="utf-8") as decisions, (output / "observations.jsonl").open("x", encoding="utf-8") as observations:
        for number, member in enumerate(members):
            path = member["path"]
            key = f"{trial}-{number:04d}"
            action = ACTIONS[secrets.randbelow(len(ACTIONS))]
            record = {
                "source_system": "offline-v13-artifact-restoration", "source_event_id": key,
                "episode_id": key, "decision_id": "restore", "decision_timestamp": now(),
                "context_before_action": {"path": path, "bytes_expected": member["bytes"],
                                         "sha256_expected": member["sha256"]},
                "available_actions": list(ACTIONS), "logged_action": action,
                "logging_policy_version": "random-source-v1", "logging_policy_sha256": policy_hash,
                "logging_probabilities": probabilities, "logged_action_propensity": probabilities[action],
                "cost_unit": "seconds", "provenance": "real_logged",
            }
            append(decisions, {"phase": "decision", "protocol_sha256": protocol_hash, **record})
            record["action_started_at"] = now()
            start = time.perf_counter()
            target = destination / path
            # A partial or corrupt write is counted if it is visible on readback.
            ok, harm = False, False
            try:
                data = source.read("AI_Reliability_Revision_v13/" + path) if action == "original_zip" else git_file(repo, path)
                if len(data) == member["bytes"] and digest(data) == member["sha256"]:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
            except (OSError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile):
                pass
            if target.exists():
                with target.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                ok = actual == member["sha256"] and target.stat().st_size == member["bytes"]
                harm = not ok
            record.update(outcome_status="observed", safe_completion=ok, harm=harm,
                          cost=time.perf_counter() - start, outcome_observed_at=now())
            append(observations, record)
            records.append(record)
    decision_lines = [json.loads(line) for line in (output / "decisions.jsonl").read_text().splitlines()]
    if len(decision_lines) != len(records):
        raise RuntimeError("Decision count mismatch")
    for initial, final in zip(decision_lines, records, strict=True):
        if any(final.get(k) != v for k, v in initial.items() if k not in {"phase", "protocol_sha256"}):
            raise RuntimeError("Action-time decision and joined observation disagree")
    props = {k: sum(row["logged_action"] == k for row in records) for k in ACTIONS}
    summary = {"population": len(members), "protocol_sha256": protocol_hash, "policy_sha256": policy_hash,
               "archive_sha256": archive_hash, "manifest_sha256": digest(manifest_bytes), "git_commit": BASE,
               "action_counts": props, "safe_completions": sum(r["safe_completion"] for r in records),
               "harmful_writes": sum(r["harm"] for r in records), "source_system": records[0]["source_system"],
               "action_propensity": 0.5, "decision_time_join": "verified",
               "latency_seconds_by_source": {a: median([r["cost"] for r in records if r["logged_action"] == a])
                                            for a, count in props.items() if count},
               "log_sha256": {p.name: digest(p.read_bytes()) for p in output.glob("*.jsonl")},
               "status_counts": dict(Counter(r["outcome_status"] for r in records))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.archive, args.output)
