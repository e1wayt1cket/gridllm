"""Rebuild the library twice and compare the outputs byte for byte.

The same-input rebuild is a claim about bytes, so it is checked by producing
the bytes again rather than by trusting a recorded run. Both rebuilds and the
delivered evidence directory must agree on every output file.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from select_daily_sources import load_pool, write_library


ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "reports/load_selection_2026-11-13/evidence/source_pool"
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"
OUTPUTS = ("day_selection.csv", "source_bus_mapping.csv", "bus_active_load_mw.npz",
           "bus_active_load_mw.csv", "manifest.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", default=str(ROOT / "reports/candidate_days_2026-11-16/evidence"))
    parser.add_argument("--record", default=None)
    args = parser.parse_args()
    evidence = Path(args.evidence).resolve()
    pool = load_pool(POOL)
    build_hashes = []
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        for slot in (first, second):
            write_library(Path(slot) / "library", POOL, SPLIT, pool)
            build_hashes.append({name: digest(Path(slot) / "library" / name) for name in OUTPUTS})
    delivered = {name: digest(evidence / name) for name in OUTPUTS}
    equal_across_builds = build_hashes[0] == build_hashes[1]
    equal_to_evidence = build_hashes[0] == delivered
    record = {"outputs": list(OUTPUTS),
              "rebuild_a": build_hashes[0], "rebuild_b": build_hashes[1],
              "delivered": delivered,
              "rebuilds_agree": equal_across_builds,
              "rebuilds_match_delivered": equal_to_evidence,
              "status": "REPRODUCIBLE" if equal_across_builds and equal_to_evidence else "REPRODUCIBILITY_FAILED"}
    if args.record:
        Path(args.record).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(record["status"], json.dumps({"rebuilds_agree": equal_across_builds,
                                        "rebuilds_match_delivered": equal_to_evidence}))
    return 0 if record["status"] == "REPRODUCIBLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
