"""PRD-139 T2 — the proper-noun run a MASTER HEAD heads (ADR-106/107 amendment D14(e)).

``master_head_run`` is a second entry point beside ``proper_noun_runs``: after a
master head the run continues over name-shaped tokens, model codes and a bare
numeral directly after a name-shaped token. Invented surfaces only; the head is
whatever the caller matched (the alias index's job, T3).

The guards pin that ``proper_noun_runs``, ``is_proper_noun_shaped`` and the
detector-birth refusal are unchanged: their source is sha-equal to the base
``4c00f256c`` and their outputs on the base's fixtures are the base's outputs.
"""

from __future__ import annotations

import hashlib
import inspect

import pytest

from kgspin_core.execution import _cue_claim as C
from kgspin_core.execution._cue_claim import (
    HEAD_NO_REMAINDER, HEAD_NOT_NAME_SHAPED, HEAD_POSSESSIVE_CLITIC, master_head_run, proper_noun_runs,
)


def _run(text: str, head: str, nth: int = 0):
    at = -1
    for _ in range(nth + 1):
        at = text.index(head, at + 1)
    return master_head_run(text, at, at + len(head))


@pytest.mark.parametrize("text,head,surface", [
    # model codes the three-letter all-caps arm cannot see (F1)
    ("the Zentrix Q100 and the Corvo Lyn 2 cores.", "Zentrix", "Zentrix Q100"),
    ("trained on Halvard V100 accelerators", "Halvard", "Halvard V100"),
    ("the Zentrix G80 was the first", "Zentrix", "Zentrix G80"),
    # a bare numeral directly after a name-shaped continuation token
    ("the Zentrix Q100 and the Corvo Lyn 2 cores.", "Corvo", "Corvo Lyn 2"),
    ("an Corvo Ostra 7502 server", "Corvo", "Corvo Ostra 7502"),
    # hyphenated and internal-capital tokens, then a bracket boundary
    ("a Pelk Cortiq-A72 APU (quad-core) board", "Pelk", "Pelk Cortiq-A72 APU"),
    ("the Corvo Ostra 7702P chip", "Corvo", "Corvo Ostra 7702P"),
    # a multi-token run stops at the first lower-case word
    ("the Zentrix Data Center Grid Manager tool", "Zentrix", "Zentrix Data Center Grid Manager"),
    # a sentence mark ends the run; the next sentence never joins it
    ("on a Varn Xeor Gold CPU. The cluster", "Varn", "Varn Xeor Gold CPU"),
    # a separator ends the run (the token is kept)
    ("Zentrix Hollow, Zentrix Q100 and others", "Zentrix", "Zentrix Hollow"),
    # a continuation token's possessive clitic is dropped and closes the run
    ("the Zentrix Hollow's design", "Zentrix", "Zentrix Hollow"),
    # a head written inside a bracket still heads its run; a closing bracket ends it
    ("the host (Varn Xeor Gold CPU with 32 cores) ran", "Varn", "Varn Xeor Gold CPU"),
    ("the host (Varn Xeor Gold) ran", "Varn", "Varn Xeor Gold"),
])
def test_run_continues_over_the_whole_name(text, head, surface):
    run, why = _run(text, head)
    assert why is None
    assert run.surface == surface
    assert text[run.start:run.end] == surface
    assert run.head_end - run.start == len(head)


def test_both_heads_in_one_sentence_are_independent():
    text = "the Zentrix Q100 and the Corvo Lyn 2 cores."
    assert _run(text, "Zentrix")[0].surface == "Zentrix Q100"
    assert _run(text, "Corvo")[0].surface == "Corvo Lyn 2"


@pytest.mark.parametrize("text,head", [
    ("Zentrix's Hollow accelerators", "Zentrix"),
    ("Zentrix’s Hollow accelerators", "Zentrix"),
])
def test_possessive_head_never_fires(text, head):
    assert _run(text, head) == (None, HEAD_POSSESSIVE_CLITIC)


@pytest.mark.parametrize("text,head", [
    ("the Zentrix team reported", "Zentrix"),          # lower-case word
    ("Corvo 2023 results were", "Corvo"),               # numeral after the head itself
    ("Zentrix Quell Inc. reported", "Zentrix Quell Inc."),  # legal-name residue
    ("as Zentrix, the vendor", "Zentrix,"),             # separator on the head
    ("built by Zentrix.", "Zentrix"),                   # sentence end
    ("Zentrix (the vendor) Hollow", "Zentrix"),         # bracket: a gap wider than one space
    ("Zentrix  Hollow", "Zentrix"),                     # a layout / cell gap
    ("Zentrix\nHollow", "Zentrix"),                     # a line break
    ("Zentrix\tHollow", "Zentrix"),                     # a cell separator
])
def test_no_remainder_never_fires(text, head):
    assert _run(text, head) == (None, HEAD_NO_REMAINDER)


@pytest.mark.parametrize("text,head", [
    ("the model ran on Zentrix Q100 boards", "on"),     # a master alias that is an ordinary word
    ("built by zentrix Hollow", "zentrix"),
])
def test_head_not_written_as_a_name_never_fires(text, head):
    assert _run(text, head) == (None, HEAD_NOT_NAME_SHAPED)


def test_offsets_cut_the_original_text():
    text = "x (gloss) the Zentrix Q100 accelerator"
    run, _ = _run(text, "Zentrix")
    assert text[run.start:run.end] == "Zentrix Q100"


# ---- guards: the existing entry points are unchanged ----------------------

#: sha256 of each function's source at the base 4c00f256c, except `proper_noun_runs` and `is_proper_noun_shaped`:
#: those two are pinned to their source after the release scrub, which changed only their docstring and comment text
#: (the code is unchanged).
BASE_SOURCE_SHA = {
    "proper_noun_runs": "ca96da086ca03560a15990844e8e261e43d0020f11b7772ac9ae5d9eb78b3b62",
    # RE-PINNED (held row C8): the reader reads the pack's proper_noun_patterns
    "is_proper_noun_shaped": "3520635be047b99b7eaa42c5262014709913d6ac6646ab88e975fd5101a36b33",
    "_tokens_with_offsets": "4b54547dab8a61da02c265530e6ae01d39c9d0276dc04ef89cba3208dc63d19f",
    "_trim_edges": "30cd6bf9208e58914f9a826b70faedb7350ce02ca2006bbad40eb8716128b959",
    "_blank_brackets": "9fe369da2285756b7f6f2a58db93e84c1db2bf7cad8f4fd5adb347a8f846a666",
}
DETECTOR_BIRTH_REFUSAL_SHA = "51297a0841239e8f77211565a135eda321dcde2467b77eac8bcfc198cb3565c4"


@pytest.mark.parametrize("name", sorted(BASE_SOURCE_SHA))
def test_shared_helpers_are_byte_identical_to_base(name):
    src = inspect.getsource(getattr(C, name))
    assert hashlib.sha256(src.encode()).hexdigest() == BASE_SOURCE_SHA[name]


def test_detector_birth_refusal_is_unchanged_and_reads_the_moved_pattern():
    from kgspin_core.flow import spine_bindings as S
    src = inspect.getsource(S._detector_birth_refusal)
    assert hashlib.sha256(src.encode()).hexdigest() == DETECTOR_BIRTH_REFUSAL_SHA
    assert S._MODEL_CODE is C._MODEL_CODE
    assert C._MODEL_CODE.pattern == r"[A-Z]{1,4}-?[0-9]+[A-Z0-9]*"
    words = frozenset({"the"})
    assert S._detector_birth_refusal("the Q100", words) is None
    assert S._detector_birth_refusal("the company", words) == "common_noun"
    assert S._detector_birth_refusal("2023", words) == "number"


#: (sentence, proper_noun_runs output at the base 4c00f256c)
BASE_RUNS = [
    # RE-PINNED (held row C8, F1 §8 removed the all-capitals `>= 3` letter count): "Q100" is now
    # written as a name, so the run is (5, 17, "Zentrix Q100") (was (5, 12, "Zentrix") at the base)
    ("\u2026the Zentrix Q100 and the Corvo Lyn 2 cores.",
     ((5, 17, "Zentrix Q100"), (26, 35, "Corvo Lyn"))),
    ("Lumo\u00ae, Lumo Pro\u00ae, Lumo Max\u00ae and Vexa\u00ae products",
     ((7, 15, "Lumo Pro"), (18, 26, "Lumo Max"), (32, 36, "Vexa"))),
    ("We sell Lumo\u00ae, Lumo Pro\u00ae and Vexa\u00ae products",
     ((8, 12, "Lumo"), (15, 23, "Lumo Pro"), (29, 33, "Vexa"))),
    ("The Northern Assembly (NA) Open Ledgers Act (OLA)",
     ((0, 21, "The Northern Assembly"), (27, 43, "Open Ledgers Act"))),
]


@pytest.mark.parametrize("text,expected", BASE_RUNS)
def test_proper_noun_runs_outputs_are_the_base_outputs(text, expected):
    assert proper_noun_runs(text) == expected
