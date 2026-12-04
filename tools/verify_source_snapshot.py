"""Verify the restored, unmodified files from the frozen v13 package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


# Updated entry points remain executable at the package root. These members
# retain their exact original bytes for verification against the 206-entry manifest.
ARCHIVED_ORIGINALS = {"README_V13.md", "build_v13_artifacts.py", "run_all_v13.py", "verify_v13.py"}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (root / "release/AI_Reliability_Revision_v13_Manifest.json").read_text(
            encoding="utf-8"
        )
    )
    recovery = json.loads(
        (root / "release/SOURCE_RECOVERY.json").read_text(encoding="utf-8")
    )
    omitted = {row["path"]: row for row in recovery["raw_results_outside_git"]}
    entries = manifest["files"]
    if len(entries) != 206 or manifest["file_count"] != 206:
        raise RuntimeError("Unexpected original v13 manifest")
    verified = 0
    errors = []
    seen_omitted = set()
    for row in entries:
        rel = row["path"]
        if rel in omitted:
            expected = omitted[rel]
            if row["sha256"] != expected["sha256"] or row["bytes"] != expected["bytes"]:
                errors.append(f"Raw-result metadata mismatch: {rel}")
            seen_omitted.add(rel)
            continue
        path = root / rel
        if rel in ARCHIVED_ORIGINALS:
            path = root / "release" / "v13_original" / (rel + ".original")
        if not path.is_file():
            errors.append(f"Missing: {rel}")
            continue
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != row["sha256"] or path.stat().st_size != row["bytes"]:
            errors.append(f"Changed: {rel}")
            continue
        verified += 1
    if seen_omitted != set(omitted) or len(omitted) != 3:
        errors.append("Unexpected raw-result exclusion list")
    if errors:
        raise SystemExit("\n".join(errors))
    print(json.dumps({
        "status": "PASS",
        "original_manifest_entries": len(entries),
        "verified_tracked_original_files": verified,
        "raw_results_retained_in_frozen_package": len(omitted),
    }, indent=2))


if __name__ == "__main__":
    main()
