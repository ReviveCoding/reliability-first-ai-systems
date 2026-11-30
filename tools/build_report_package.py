"""Build the portable report package while preserving report and image bytes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile


SOURCE_SHA256 = "06c26bf793f844fc87c5367c9fbf38e37d4449e1c761fc72ba61bb628d4adb42"
ROOT = "AI_Reliability_English_Report_Package/"
QA_NAME = "AI_Reliability_Comprehensive_Technical_Report_External_Ready_EN_Validation.json"
QA_MEMBER = ROOT + QA_NAME
SUM_MEMBER = ROOT + "SHA256SUMS.txt"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked_sums(members: dict[str, bytes]) -> int:
    count = 0
    for line in members[SUM_MEMBER].decode("utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name.startswith("./"):
            name = name[2:]
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid checksum path")
        if digest(members[ROOT + name]) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        count += 1
    if count != 36:
        raise ValueError("Unexpected report checksum inventory")
    return count


def build(source: Path, output: Path, receipt_path: Path, tag: str) -> dict:
    destinations = [source, output, receipt_path, output.parent / QA_NAME]
    for index, first in enumerate(destinations):
        for second in destinations[index + 1:]:
            if first.resolve() == second.resolve() or (
                first.exists() and second.exists() and first.samefile(second)
            ):
                raise ValueError("Source, package, receipt and validation paths must be distinct")
    original_bytes = source.read_bytes()
    if digest(original_bytes) != SOURCE_SHA256:
        raise ValueError("Unexpected source report package")
    with zipfile.ZipFile(io.BytesIO(original_bytes)) as archive:
        if archive.testzip() is not None:
            raise ValueError("Source ZIP CRC failure")
        infos = archive.infolist()
        if len({info.filename for info in infos}) != len(infos):
            raise ValueError("Duplicate source ZIP members")
        members = {info.filename: archive.read(info.filename) for info in infos}
    checked_sums(members)
    qa = json.loads(members[QA_MEMBER])
    portable = copy.deepcopy(qa)
    for key in ("docx", "pdf", "markdown"):
        portable["files"][key] = PurePosixPath(qa["files"][key]).name
        if ROOT + portable["files"][key] not in members:
            raise ValueError(f"Missing report file: {key}")
    replacement = (json.dumps(portable, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    changed = dict(members)
    changed[QA_MEMBER] = replacement
    old_hash, new_hash = digest(members[QA_MEMBER]), digest(replacement)
    sums = members[SUM_MEMBER].decode("utf-8")
    if sums.count(old_hash) != 1:
        raise ValueError("Expected one original validation checksum")
    changed[SUM_MEMBER] = sums.replace(old_hash, new_hash).encode("utf-8")
    checked_sums(changed)
    actual_changes = sorted(name for name in members if members[name] != changed[name])
    if actual_changes != sorted([QA_MEMBER, SUM_MEMBER]):
        raise ValueError("Unexpected change to report content")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w") as archive:
        for info in infos:
            archive.writestr(info, changed[info.filename])
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Publication ZIP CRC failure")
        delivered = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    if delivered != changed:
        raise ValueError("Publication ZIP content mismatch")
    checks = checked_sums(delivered)
    (output.parent / QA_NAME).write_bytes(replacement)
    receipt = {
        "release_tag": tag,
        "status": "PASS",
        "source_package": {"filename": source.name, "bytes": len(original_bytes), "sha256": SOURCE_SHA256},
        "publication_package": {"filename": output.name, "bytes": output.stat().st_size,
                                "sha256": digest(output.read_bytes()), "zip_crc": "PASS"},
        "validation_file": {"filename": QA_NAME, "sha256": new_hash},
        "change": "Three validation file paths made relative; the associated checksum updated.",
        "changed_members": actual_changes,
        "unchanged_regular_members": sum(not info.is_dir() and info.filename not in actual_changes for info in infos),
        "verified_checksum_entries": checks,
        "document_text_and_images_unchanged": True,
        "docx_pdf_markdown_unchanged": True,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--release-tag", required=True)
    args = parser.parse_args()
    receipt = build(args.source, args.output, args.receipt, args.release_tag)
    print(json.dumps({"status": receipt["status"], "publication_package": receipt["publication_package"],
                      "unchanged_regular_members": receipt["unchanged_regular_members"],
                      "verified_checksum_entries": receipt["verified_checksum_entries"]}))


if __name__ == "__main__":
    main()
