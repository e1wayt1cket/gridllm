"""Run or check the v8 formal-training manifests.

The pinned gate is not edited; `formal_training_v8` points it at the v8
directory, extends its data checks to protocol 8 and maps protocol 8 to the v7
contract, because episode, block and terminal-SOC rules are unchanged.
"""

from __future__ import annotations

import sys

import formal_training_v8 as v8
import make_formal_training_manifests as mfm
import run_formal_training as rt

v8.install_generator(mfm)
v8.install_launcher(rt)


if __name__ == "__main__":
    sys.exit(rt.main())
