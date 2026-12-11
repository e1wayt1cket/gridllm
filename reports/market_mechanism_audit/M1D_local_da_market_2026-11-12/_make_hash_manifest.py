"""Regenerate hash_manifest.json for the M1D deliverables.

Records only the files this audit created. Nothing under src/, config/,
tests/, policies/, runs/ or snapshots/ appears because none was touched; a
missing entry is the evidence of that, not an omission.
"""
import hashlib
import io
import json
import os

M1D_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(M1D_DIR, "..", "..", ".."))
SKIP = {"hash_manifest.json", os.path.basename(__file__), "__pycache__"}


def collect():
    targets = []
    for name in sorted(os.listdir(M1D_DIR)):
        if name in SKIP:
            continue
        path = os.path.join(M1D_DIR, name)
        if os.path.isfile(path):
            targets.append(os.path.join(
                "reports", "market_mechanism_audit",
                "M1D_local_da_market_2026-11-12", name))
    proto = os.path.join(M1D_DIR, "prototype")
    for name in sorted(os.listdir(proto)):
        if name in SKIP:
            continue
        targets.append(os.path.join(
            "reports", "market_mechanism_audit",
            "M1D_local_da_market_2026-11-12", "prototype", name))
    return targets


def main():
    entries = []
    for rel in collect():
        full = os.path.join(ROOT, rel)
        entries.append({
            "path": rel.replace(os.sep, "/"),
            "sha256": hashlib.sha256(open(full, "rb").read()).hexdigest(),
            "bytes": os.path.getsize(full),
        })
    doc = {
        "manifest_id": "m1d_local_da_market_2026-11-12",
        "generated": "2026-11-12",
        "note": ("Hashes of the files this audit created. No file under src/, "
                 "config/, tests/, policies/, runs/ or snapshots/ is listed "
                 "because none was touched."),
        "file_count": len(entries),
        "files": entries,
    }
    out = os.path.join(M1D_DIR, "hash_manifest.json")
    with io.open(out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print("wrote %s with %d entries" % (out, len(entries)))


if __name__ == "__main__":
    main()
