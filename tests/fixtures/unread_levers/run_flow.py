"""Full-pipeline harness for the gap (a) probes: one probe flow, end to end.

Used by ``tests/flow/test_unread_levers_relation_kind_cues_20261008.py`` and by the
sprint demo (``demo-output.md``), so the demo and the test run the SAME path.
The artifact and the flows are built in test code (``synthetic.py``); no
generated file is vendored. The agentic flow's model call is stubbed at the
``LLM_BACKEND`` service — the boundary every agentic step calls through — with a
scripted reply, so it runs with no network and no spend.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from tests.fixtures.unread_levers.synthetic import build_artifact, flow

#: Fabricated names only. One sentence per producer the probe needs to reach:
#: an anchor phrase (trigger rule / anchor binder), a cue sum over typed offerings
#: (span claim), a cue phrase between two companies (type signature), and pairs a
#: relation model may propose.
TEXT = (
    "Pellwater Corporation reported results for the year.\n\n"
    "Pellwater Corporation acquired Orlith Corporation in March.\n\n"
    "Pellwater Corporation sells a new product to clients: Vexalon™ and Quillo®.\n\n"
    "Pellwater Corporation took over Harvell Corporation after a long review.\n\n"
    "Brassvane Corporation competes with Pellwater Corporation in every region.\n\n"
)
MAIN_ENTITY = "Pellwater Corporation"

#: The scripted model reply for the agentic flow: two edges on declared predicates
#: of DIFFERENT kinds, every surface in TEXT.
AGENTIC_REPLY = json.dumps({
    "entities": [
        {"text": "Pellwater Corporation", "entity_type": "COMPANY"},
        {"text": "Orlith Corporation", "entity_type": "COMPANY"},
        {"text": "Brassvane Corporation", "entity_type": "COMPANY"},
    ],
    "relationships": [
        {"subject": {"text": "Pellwater Corporation", "entity_type": "COMPANY"},
         "predicate": "acquired",
         "object": {"text": "Orlith Corporation", "entity_type": "COMPANY"}},
        {"subject": {"text": "Brassvane Corporation", "entity_type": "COMPANY"},
         "predicate": "competes_with",
         "object": {"text": "Pellwater Corporation", "entity_type": "COMPANY"}},
    ],
})


class _Reply:
    def __init__(self, text: str) -> None:
        self.text, self.model, self.finish_reason = text, "scripted/probe", "stop"
        self.tokens_used, self.prompt_tokens, self.completion_tokens = 0, 0, 0


class ScriptedBackend:
    """The model boundary, stubbed: every prompt gets the next scripted reply."""

    model = "scripted/probe"

    def __init__(self, replies: Optional[List[str]] = None) -> None:
        self.replies = list(replies or [AGENTIC_REPLY])
        self.prompts: List[str] = []

    def complete(self, prompt: str, **_kw: Any) -> _Reply:
        self.prompts.append(prompt)
        return _Reply(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])


def synthetic_artifact(kinds: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, Any]:
    """The probe artifact (built in test code), ``relation_kind`` overridden per ``kinds``."""
    return build_artifact(kinds)


def run(flow_name: str, data: Dict[str, Any], text: str = TEXT,
        main_entity: str = MAIN_ENTITY, backend: Optional[ScriptedBackend] = None):
    """Run probe flow ``flow_name`` end to end; return the final FlowState."""
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.agentic_bindings import LLM_BACKEND
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    bundle = NativeBundle(data)
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items()
               if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(
                    weights, type_paths={n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": main_entity, "genre": None, "master_data": {},
                "doc_id": f"unread-levers-{flow_name}"}
    if flow_name == "agentic":
        services[LLM_BACKEND] = backend or ScriptedBackend()
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow(flow_name)), text,
        ontology=bundle.ontology.eligibility, services=services)


def producer_of(rel: Dict[str, Any]) -> str:
    """The producer an edge came from, as the edge itself records it."""
    return str(rel.get("source") or rel.get("evidence_source") or rel.get("formation")
               or "(unlabelled)")
