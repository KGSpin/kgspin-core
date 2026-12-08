"""PRD-139 T3 / A3 — legal-name residue never fires the embedded-master trigger.

FP class (i) of PRD-139 §4.4: a master's legal name written in full ("<Name> Inc.",
"<Name> <Second>") is a LONGER alias of the same master, so the longest-alias head
covers the whole name and nothing name-shaped is left to continue it
(``no_remainder``). This is a DATA-DRIVEN conformance test over the tuner's
master pack (R1/R6): it reads the records and holds no name of its own (core
test fixtures carry invented names only; VP Eng G1 MAJOR-3). Every master that
has a short alias AND a longer alias extending it ("<short> <more>") is a residue
case; each is written in a neutral sentence and must not fire.

The pack path comes from ``KGSPIN_PRD139_MASTER_PACK``. When it is absent the
test SKIPS with a loud reason — it is never silently green. A3 counts only a run
where both tests pass (not skipped).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kgspin_core.execution._cue_claim import HEAD_NO_REMAINDER, master_head_run
from kgspin_core.execution._master_alias_index import MasterAliasIndex
from kgspin_core.flow.spine_bindings import _normalize

PACK_ENV = "KGSPIN_PRD139_MASTER_PACK"


@pytest.fixture(scope="module")
def pack():
    raw = os.environ.get(PACK_ENV, "")
    if not raw or not Path(raw).is_file():
        pytest.skip(f"PRD-139 A3 NOT VERIFIED: the tuner's master pack is not supplied "
                    f"({PACK_ENV}={raw!r}). Set it to the pack that passed the G3 handshake; "
                    f"a skip here never counts toward A3.")
    doc = json.loads(Path(raw).read_text())
    records = doc.get("records", doc) if isinstance(doc, dict) else {}
    return records, MasterAliasIndex(records, _normalize)


def _residue_cases(records):
    """(legal surface as written) for every master whose longer alias extends a shorter one."""
    by_id = {}
    for key, rec in records.items():
        if isinstance(rec, dict) and rec.get("id") is not None and rec.get("surface"):
            by_id.setdefault(rec["id"], []).append((_normalize(str(key)), str(rec["surface"])))
    cases = []
    for aliases in by_id.values():
        keys = {k for k, _ in aliases}
        for key, surface in aliases:
            words = key.split()
            if len(words) > 1 and any(" ".join(words[:n]) in keys for n in range(1, len(words))):
                # a pack may store aliases lower-cased; a filing writes the legal name as a name
                cases.append(surface if surface != surface.lower() else surface.title())
    return sorted(set(cases))


def test_the_pack_has_residue_cases(pack):
    records, _ = pack
    assert _residue_cases(records), "the pack has no master with a legal-name extension of a short alias"


def test_legal_name_residue_leaves_no_remainder(pack):
    records, index = pack
    fired = []
    cases = _residue_cases(records)
    for surface in cases:
        text = f"{surface} reported revenue for the year."
        heads = [h for h in index.heads(text) if h.start == 0]
        if not heads:
            continue
        head = heads[0]
        run, why = master_head_run(text, head.start, head.end)
        if run is not None:
            fired.append((surface, text[head.start:head.end], run.surface))
    assert not fired, f"{len(fired)}/{len(cases)} legal names fired as hosts, e.g. {fired[:5]}"
    # the residue class proper: a name-shaped legal name is refused for NO remainder
    shaped = [c for c in cases if c[:1].isalpha()]
    refusals = {master_head_run(f"{c} reported.", 0, len(c))[1] for c in shaped}
    assert refusals <= {HEAD_NO_REMAINDER, "head_not_name_shaped"}, refusals
