"""Record a relocated 3B model for future runs without rewriting historical evidence."""
from pathlib import Path
import argparse
import copy
import hashlib
import json

if __package__:
    from .runtime_paths import RuntimePaths, add_path_arguments, local_path
else:
    from runtime_paths import RuntimePaths, add_path_arguments, local_path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "external_validation"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("--base-provenance", help="Prepared runtime provenance (default: runtime/provenance.json)")
    parser.add_argument("--check-only", action="store_true", help="Verify model hash without writing a local receipt")
    args = parser.parse_args(argv)
    paths = RuntimePaths.from_args(ROOT, args)
    base_path = local_path(args.base_provenance) if args.base_provenance else paths.runtime / "provenance.json"
    if not base_path.is_file():
        raise FileNotFoundError(f"Prepared runtime provenance not found: {base_path}; run bootstrap.py first")
    provenance = json.loads(base_path.read_text(encoding="utf-8"))
    historical = json.loads((HERE / "provenance_3b.json").read_text(encoding="utf-8"))
    model = paths.model(args, historical["model"])
    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != historical["model"]["sha256"]:
        raise RuntimeError("Recorded 3B model hash mismatch")
    record = copy.deepcopy(historical["model"])
    record.update(path=str(model), size_bytes=model.stat().st_size, locally_verified=True)
    if not args.check_only:
        provenance["model"] = record
        paths.runtime.mkdir(parents=True, exist_ok=True)
        (paths.runtime / "provenance_3b.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
