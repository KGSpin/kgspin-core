"""BUG-575 site 2: equal-length declared title tokens tie-break by text, not hash seed.

``_title_cell`` tried the longest declared token first with ``sorted(key=len)`` over a
frozenset, so on a cell carrying both ``director`` and ``chairman`` (8 characters each)
the token it reported followed ``PYTHONHASHSEED``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from kgspin_core.execution.officer_tables import _title_cell

REPO = Path(__file__).resolve().parents[2]
_LINE = "Director and Chairman of the Board"
_TOKENS = frozenset({"director", "chairman", "executive vice president", "chief technology officer"})


def test_equal_length_tokens_tie_break_alphabetically():
    assert _title_cell(_LINE, _TOKENS) == "chairman"
    assert _title_cell("Chief Technology Officer and Executive Vice President", _TOKENS) \
        == "chief technology officer"


def test_longest_token_still_wins():
    assert _title_cell("Executive Vice President, Director", _TOKENS) == "executive vice president"


def test_title_cell_is_stable_across_hash_seeds():
    prog = ("from kgspin_core.execution.officer_tables import _title_cell as t;"
            f"print(t({_LINE!r}, frozenset({sorted(_TOKENS)!r})))")
    seen = set()
    for seed in ("0", "1", "2", "3", "42", "1729"):
        env = dict(os.environ, PYTHONHASHSEED=seed,
                   PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]))
        seen.add(subprocess.run([sys.executable, "-c", prog], env=env, capture_output=True,
                                text=True, check=True).stdout.strip())
    assert seen == {"chairman"}, seen
