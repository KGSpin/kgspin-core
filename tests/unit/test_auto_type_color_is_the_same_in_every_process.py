"""`_auto_color_for_type` is documented as deterministic: a type gets the same color in every process, whatever
PYTHONHASHSEED is (the built-in `hash()` of a string is salted per process)."""
from __future__ import annotations

import os
import subprocess
import sys

NAMES = ["ALPHA_TYPE", "BETA_TYPE", "GAMMA_TYPE", "DELTA_TYPE", "EPSILON_TYPE", "ZETA_TYPE"]
SCRIPT = ("import sys; from kgspin_core.cli.pattern_loaders import _auto_color_for_type as c; "
          "print([c(n) for n in sys.argv[1:]])")


def _colors(seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    return subprocess.run([sys.executable, "-c", SCRIPT, *NAMES], env=env, capture_output=True, text=True,
                          check=True).stdout


def test_colors_do_not_depend_on_the_hash_seed():
    assert _colors("1") == _colors("2") == _colors("3")
