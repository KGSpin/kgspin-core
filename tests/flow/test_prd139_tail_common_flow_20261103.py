"""PRD-139 am. 1 — the tail-common factor at the span stage, both flow families .

The probe of ``test_prd139_embedded_master_flow`` with ``embedded_master_factors.tail_common_penalty``
declared TOP LEVEL (la-c43) and a fixture lexicon bound as ``ctx.services['ordinary_lexicon']``:

* absent key: every embedded_master event and the outputs are byte-identical to a run that binds the
  lexicon too (the lexicon is not read);
* declared: the claim event carries the remainder, its membership and lemma, and the pin; an entry
  remainder's strength is multiplied by the penalty; the summary names the lexicon;
* declared with no lexicon bound: ``tail_lexicon_unavailable``, no penalty.

Peak ~2.4 GB (spaCy, as the T5 file): run under the host lock. Invented names only.
"""

from __future__ import annotations

import json

import pytest

from kgspin_core.execution._ordinary_lexicon import OrdinaryLexicon
from tests.execution.test_prd139_tail_common_20261103 import make_lexicon
from tests.flow.test_prd139_embedded_master_flow import FLOWS, MASTER, MAIN_ENTITY, _f, artifact, events

TEXT = ("Pellwater Corporation reported results for the year.\n\n"
        "Orlith Corporation Servers are sold to clients worldwide.\n\n"
        "Orlith Corporation Quill 7 Pro is sold to clients worldwide.\n\n")
ENTRY_HOST, OTHER_HOST = "Orlith Corporation Servers", "Orlith Corporation Quill 7 Pro"


def run(name, art, lexicon=None):
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
    from tests.fixtures.unread_levers.synthetic import flow

    bundle = NativeBundle(art)
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items()
               if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(weights, type_paths={
                    n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": MAIN_ENTITY, "genre": None, "master_data": MASTER,
                "doc_id": f"prd139-tail-{name}"}
    if lexicon is not None:
        services["ordinary_lexicon"] = lexicon
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow(name)), TEXT, ontology=bundle.ontology.eligibility, services=services)


def _tail_art(penalty=0.5):
    art = artifact(cell=1.0)
    art["embedded_master_factors"]["tail_common_penalty"] = _f(penalty)
    return art


def _em(state):
    return [json.dumps({"o": e.outcome, "i": e.inputs, "obj": e.object_id}, sort_keys=True, default=str)
            for e in events(state)]


def _claims(state):
    return {e.inputs["host"]: e.inputs for e in events(state, reason_code="embedded_master_claim")}


@pytest.fixture(scope="module")
def lex(tmp_path_factory):
    return OrdinaryLexicon.load(make_lexicon(tmp_path_factory.mktemp("lex")))


@pytest.mark.parametrize("name", FLOWS)
def test_absent_key_events_are_byte_identical_with_or_without_a_lexicon(name, lex):
    plain, bound = run(name, artifact(cell=1.0)), run(name, artifact(cell=1.0), lexicon=lex)
    assert _em(plain) == _em(bound)
    assert not any("tail_" in line for line in _em(plain))


@pytest.mark.parametrize("name", FLOWS)
def test_declared_the_entry_remainder_is_penalized_and_logged(name, lex):
    st = run(name, _tail_art(0.5), lexicon=lex)
    claims = _claims(st)
    entry, other = claims[ENTRY_HOST], claims[OTHER_HOST]
    assert (entry["tail_remainder"], entry["tail_in_lexicon"], entry["tail_lemma"]) == \
           ("Servers", True, "server")
    assert entry["tail_lexicon_pin"] == lex.pin() and entry["tail_common_penalty"] == 0.5
    assert (other["tail_remainder"], other["tail_in_lexicon"]) == ("Quill 7 Pro", False)
    assert entry["strength"] == other["strength"] * 0.5
    (summary,) = events(st, reason_code="embedded_master_summary")
    assert summary.inputs["tail_lexicon_pin"] == lex.pin()
    assert summary.inputs["tail_lexicon_status"] == "read"


@pytest.mark.parametrize("name", FLOWS)
def test_declared_with_no_lexicon_bound_is_unavailable_and_unpenalized(name):
    st = run(name, _tail_art(0.5))
    claims = _claims(st)
    assert claims[ENTRY_HOST]["tail_in_lexicon"] is None
    assert claims[ENTRY_HOST]["tail_reason"] == "tail_lexicon_unavailable"
    assert claims[ENTRY_HOST]["strength"] == claims[OTHER_HOST]["strength"]
    (summary,) = events(st, reason_code="embedded_master_summary")
    assert summary.inputs["tail_lexicon_status"] == "tail_lexicon_unavailable"
