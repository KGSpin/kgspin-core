"""The vendored v6.3 flows AS SERVED by a test artifact double (fixture-roster sweep, 2026-09-24).

``tests/fixtures/flows/v63/`` is a GENERATED copy of kgspin-blueprint's ratified flows
(``scripts/spec/sync_v63_flows.py``; drift-gated by ``tests/capabilities/test_v63_flow_fixtures.py``).
Those flows name every surface sieve the production artifact serves. A test that pairs one with an
``_ArtifactDouble`` / ``NativeBundleDouble`` pairs it with an artifact whose linguistic pack carries
only the blocks the double was given — usually none — and since the BUG-385 warn bridge ended
(``executor.UNSERVED_POLICY_SUNSET``, 2026-09-24T00:00Z) that pairing refuses at ``clean_candidates``
with ``UnservedPolicy``. Before the sunset the engine dropped the unserved sieve from the run's
roster and ran on. This module makes the SAME drop, in the fixture, where a reader can see it:

    FIXTURES = served_fixture_dir()                  # the double carries no pack block
    FIXTURES = served_fixture_dir(("function_words",))  # a double that carries one

A sieve is dropped iff ``capabilities/sieves.py`` declares it needs a pack block the double does
not carry — nothing else changes, so every fixture's output is the output it had under the bridge
(0 moved objects, by construction; measured per fixture in the sweep's dev-report). The generated
copies are never edited; ``tests/flow/test_fixture_flow_serviceability_20260924.py`` refuses a test
that executes a vendored flow without coming through here, so the next sunset cannot strand a
fixture the way this one did.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from kgspin_core.capabilities.sieves import SIEVES

VENDORED = Path(__file__).resolve().parent / "fixtures" / "flows" / "v63"

#: blocks carried -> (served dir, {flow file: [dropped sieves]}) — one temp dir per block set.
_SERVED: Dict[Tuple[str, ...], Tuple[Path, Dict[str, List[str]]]] = {}


def unserved_sieves(blocks: Iterable[str] = ()) -> List[str]:
    """The sieves a double carrying ``blocks`` cannot serve (each needs a block it lacks)."""
    have = set(blocks)
    return sorted(name for name, sieve in SIEVES.items()
                  if sieve.requires_pack_block and sieve.requires_pack_block not in have)


def served_flow_text(text: str, blocks: Iterable[str] = ()) -> Tuple[str, List[str]]:
    """``text`` (a flow YAML) with every roster line naming an unserved sieve removed."""
    dropped: List[str] = []
    for name in unserved_sieves(blocks):
        pattern = re.compile(rf"^[ \t]*-[ \t]+{re.escape(name)}\b[^\n]*\n", re.MULTILINE)
        text, n = pattern.subn("", text)
        if n:
            dropped.append(name)
    return text, dropped


def _drop_step(text: str, name: str) -> str:
    """Remove a ``  - step: <name>`` entry and its indented body."""
    out, skipping = [], False
    for ln in text.split("\n"):
        if re.match(rf"^  - step: {name}\b", ln):
            skipping = True
            continue
        if skipping and ln.startswith("    "):
            continue
        skipping = False
        out.append(ln)
    return "\n".join(out)


def collapse_order_text(text: str, *, fan_out: bool) -> str:
    """ADR-106 Amendment 4 — a flow in the COLLAPSE ORDER, exactly as relayed to blueprint:

    * discovery: ``… register_doc_aliases → scan_relationship_signals → discover_relationship_candidates →
      master_data_evidence → observe_type → identity_snap → …``, no ``re_observe``;
    * fan-out:   ``… claim_spans → discover_relationship_candidates → master_data_evidence → observe_type →
      identity_snap → …``, no ``re_observe``.

    The identity on a flow already in that order (blueprint's 6.3.42 flows, once the pin moves)."""
    if re.search(r"^  - step: discover_relationship_candidates\b", text, re.M):
        return text
    if not re.search(r"^  - step: (extract_relationships_trigger|bind_relationships)\b", text, re.M):
        return text                                   # not a deterministic flow (agentic): untouched
    # R2: master data is visible to the selection — `master_data_evidence` BEFORE discover
    pre = ([] if fan_out else ["  - step: scan_relationship_signals"]) + [
        "  - step: master_data_evidence", "  - step: discover_relationship_candidates"]
    text = re.sub(r"^(  - step: observe_type\b)", "\n".join(pre) + r"\n\1", text, count=1, flags=re.M)
    return _drop_step(text, "re_observe")


def collapse_order_steps(steps):
    """ADR-106 Amendment 4 — a HAND-BUILT test flow's step list in the collapse order: the pre-collapse
    ``discover_relationship_candidates`` and ``master_data_evidence`` before the first observation step, and no
    ``re_observe``. A list with no relationship step (``extract_relationships_trigger`` / ``bind_relationships``) or
    already in the order is returned unchanged."""
    names = [s["step"] for s in steps]
    if "discover_relationship_candidates" in names or not (
            {"extract_relationships_trigger", "bind_relationships"} & set(names)):
        return list(steps)
    discovery = "extract_relationships_trigger" in names and "scan_relationship_signals" not in names
    out = []
    for s in steps:
        if s["step"] == "re_observe":
            continue
        if s["step"] == "observe_type" and not any(x["step"] == "discover_relationship_candidates" for x in out):
            out += ([{"step": "scan_relationship_signals"}] if discovery else []) + [
                {"step": "master_data_evidence"}, {"step": "discover_relationship_candidates"}]
        out.append(s)
    return out


def served_fixture_dir(blocks: Iterable[str] = ()) -> Path:
    """A directory holding all vendored flows as served by a double carrying ``blocks``."""
    key = tuple(sorted(set(blocks)))
    if key not in _SERVED:
        out = Path(tempfile.mkdtemp(prefix="served-v63-flows-"))
        drops: Dict[str, List[str]] = {}
        for src in sorted(VENDORED.iterdir()):
            if src.is_file():
                text = src.read_text(encoding="utf-8")
                if src.name.endswith(".yaml"):
                    text, drops[src.name] = served_flow_text(text, key)
                    # ADR-106 Amendment 4: served in the collapse order until blueprint's 6.3.42 flows land
                    text = collapse_order_text(text, fan_out=src.name.startswith("fan_out_"))
                (out / src.name).write_text(text, encoding="utf-8")
        _SERVED[key] = (out, drops)
    return _SERVED[key][0]


def served_drops(blocks: Iterable[str] = ()) -> Dict[str, List[str]]:
    """{flow file: sieves dropped} for the served directory of ``blocks``."""
    served_fixture_dir(blocks)
    return dict(_SERVED[tuple(sorted(set(blocks)))][1])
