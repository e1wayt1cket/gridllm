"""Generate the v8 manifests with the pinned generator's code.

The pinned generator is not edited; `formal_training_v8` replaces its constants
and config payload. `--out` defaults to the v8 directory.
"""

from __future__ import annotations

import argparse
import sys

import formal_training_v8 as v8
import make_formal_training_manifests as mfm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--out", default=str(v8.OUT))
    args = parser.parse_args(argv)
    v8.install_generator(mfm)
    forwarded = ["--check"] if args.check else []
    forwarded += ["--finalize"] if args.finalize else []
    return mfm.main(forwarded + ["--out", args.out])


if __name__ == "__main__":
    sys.exit(main())
