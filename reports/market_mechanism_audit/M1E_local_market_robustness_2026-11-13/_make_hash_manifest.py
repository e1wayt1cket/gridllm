"""Stream hashes of audit dependencies and outputs, including archived evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

M1E = Path(__file__).resolve().parent
ROOT = M1E.parents[2]
sys.path.insert(0, str(M1E / "prototype"))
from audit_io import atomic_json, manifest_files, protected_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    if not run.is_relative_to(M1E):
        raise ValueError("Run must be inside M1E")
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    before = json.loads((run / "protected_before.json").read_text(encoding="utf-8"))
    current = protected_snapshot(ROOT)
    unchanged = before == current
    outputs = [p for p in M1E.rglob("*") if p.is_file()
               and p.name != "hash_manifest.json" and "__pycache__" not in p.parts
               and p.suffix not in (".pyc", ".tmp") and ".runtime" not in p.parts]
    dependencies = [ROOT / item["path"] for item in config["inputs"]]
    inputs = manifest_files(ROOT, dependencies)
    document = dict(schema=2, fingerprint=config["fingerprint"], sample=config["sample"],
                    inputs_match=inputs == config["inputs"], protected_unchanged=unchanged,
                    inputs=inputs, outputs=manifest_files(ROOT, outputs),
                    exclusions=["runtime dependencies", "bytecode caches", "incomplete temporary artifacts"],
                    runtime=config["runtime"])
    atomic_json(M1E / "hash_manifest.json", document)
    print(json.dumps({"inputs_match": document["inputs_match"], "protected_unchanged": unchanged,
                      "input_count": len(inputs), "output_count": len(outputs)}))
    return 0 if unchanged and document["inputs_match"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
