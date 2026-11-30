"""Check the complete English report against its recovered original assets."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    docs = root / "docs"
    manifest = json.loads((docs / "REPORT_ASSETS.json").read_text(encoding="utf-8"))
    report = docs / "TECHNICAL_REPORT.md"
    text = report.read_text(encoding="utf-8")
    references = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    expected_paths = {row["path"] for row in manifest["assets"]}
    if set(references) != expected_paths:
        raise SystemExit("Report references do not match the original asset inventory")
    if len(references) != manifest["image_placements"]:
        raise SystemExit("Unexpected number of report image placements")
    if hashlib.sha256(report.read_bytes()).hexdigest() != manifest["markdown_sha256"]:
        raise SystemExit("The recovered original report text has changed")
    for row in manifest["assets"]:
        path = (docs / row["path"]).resolve()
        if not path.is_relative_to(docs.resolve()) or not path.is_file():
            raise SystemExit(f"Missing or invalid report asset: {row['path']}")
        if path.stat().st_size != row["bytes"]:
            raise SystemExit(f"Report asset size mismatch: {row['path']}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"Report asset hash mismatch: {row['path']}")
    print(json.dumps({
        "status": "PASS",
        "report_text_matches_original": True,
        "image_placements": len(references),
        "unique_image_files": len(expected_paths),
        "missing_or_changed_images": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
