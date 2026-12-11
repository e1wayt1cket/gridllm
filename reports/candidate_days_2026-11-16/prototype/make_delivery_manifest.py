"""Regenerate the delivery manifest from the files on disk.

Metadata is read back from the artifacts that own it, so a changed file or a
changed check cannot leave the manifest describing an older state.
"""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DELIVERY = ROOT / "reports/candidate_days_2026-11-16"
SELF = "delivery_manifest.json"
POOL_DIR = ROOT / "reports/load_selection_2026-11-13/evidence/source_pool"
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"


def entry(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def resolve(name):
    """The library manifest records input names; their locations are fixed."""
    for candidate in (POOL_DIR / name, SPLIT if name == SPLIT.name else None):
        if candidate is not None and candidate.is_file():
            return candidate.relative_to(ROOT).as_posix()
    raise KeyError(f"Unknown library input: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default=str(DELIVERY))
    args = parser.parse_args()
    directory = Path(args.directory).resolve()
    library = json.loads((directory / "evidence/manifest.json").read_text(encoding="utf-8"))
    verification = json.loads((directory / "evidence/verification.json").read_text(encoding="utf-8"))
    snapshot = json.loads((directory / "frozen_tree_snapshot.json").read_text(encoding="utf-8"))

    files = {p.relative_to(directory).as_posix(): entry(p)
             for p in sorted(directory.rglob("*")) if p.is_file() and p.name != SELF}
    inputs = {path: entry(ROOT / path) for path in
              (resolve(name) for name in library["inputs"])}
    trees = {name: tree["file_count"] for name, tree in snapshot["trees"].items()}

    manifest = {
        "allowed_dates": len(library["allowed_dates"]),
        "clearing_tested": library["clearing_tested"],
        "dataset_version": library["dataset_version"],
        "date": "2026-11-16",
        "excluded": {SELF: "self-referential: a file cannot carry its own sha256; "
                          "every other file under this directory is listed"},
        "frozen_tree_snapshot": {"path": "frozen_tree_snapshot.json",
                                 "total_files": snapshot["total_files"], "trees": trees},
        "files": files,
        "inputs": inputs,
        "library_status": library["status"],
        "retained_dates": len(library["retained_dates"]),
        "verification": {"path": "evidence/verification.json",
                         "status": verification["status"],
                         "checks": verification["checks"],
                         "checks_all_true": all(verification["checks"].values()),
                         "failures": verification.get("failures", {})},
    }
    (directory / SELF).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    print(f"listed {len(files)} files, {len(inputs)} inputs, "
          f"{snapshot['total_files']} frozen entries")


if __name__ == "__main__":
    main()
