"""Resolve published v13 results without modifying the reference checkout."""
import json
from pathlib import Path


def run_store(root, output_root=None):
    return (Path(output_root) if output_root is not None else Path(root) / ".v13-runs").resolve()


def active_root(root, output_root=None):
    store = run_store(root, output_root)
    pointer = store / "current.json"
    if not pointer.exists():
        return Path(root).resolve()
    name = json.loads(pointer.read_text())["generation"]
    if not isinstance(name, str) or len(name) != 32 or any(c not in "0123456789abcdef" for c in name):
        raise ValueError("Invalid v13 generation in current.json")
    generation = store / name
    if not (generation / "full_v13/results").is_dir():
        raise FileNotFoundError(generation)
    return generation
