"""Rebuild the v11 report from the retained six-track summary into an explicit output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def build_reports(summary: Path, output: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    original = root / "analysis" / "build_v11_detailed_report.py"
    tracks = {
        "a": "A",
        "pht": "PHT",
        "abc": "ABC",
        "c_mix": "C_Mix",
        "c_recovery": "C_Recovery",
        "integration": "integration",
    }
    frozen = json.loads(summary.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        script = stage / "analysis" / original.name
        script.parent.mkdir()
        shutil.copyfile(original, script)
        for folder, key in tracks.items():
            source = stage / "full_v11" / "results" / folder / "summary.json"
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps(frozen[key]), encoding="utf-8")
        subprocess.run([sys.executable, str(script)], check=True, stdout=subprocess.DEVNULL)
        reports = stage / "full_v11" / "reports"
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(reports.iterdir()):
            shutil.copyfile(path, output / path.name)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    default = root / "docs/reports/v0.13.3/evidence/AI_Reliability_Revision_v11_Summary.json"
    parser.add_argument("--summary", type=Path, default=default)
    parser.add_argument("--output-dir", type=Path, default=root / "build" / "reports" / "v11")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    for retained in (root / "docs" / "reports", root / "full_v11" / "reports"):
        if destination == retained or retained in destination.parents:
            parser.error("Choose an output directory outside the retained reports.")
    build_reports(args.summary, destination)


if __name__ == "__main__":
    main()
