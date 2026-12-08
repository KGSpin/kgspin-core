"""`observe_type` reads `layout_document` (the dropped-label vote, piece 3) and
now declares it. Found by the blueprint lane's flow-AST matrix (0 of 6 flows of record); core's own graph gate did not
see the read, which sits in `spine_bindings._cast_label_votes`, called from `bindings.observe_type`."""
from __future__ import annotations

import inspect

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities._types import Cardinality
from kgspin_core.flow import spine_bindings as sb


def test_the_vote_reads_the_layout_and_observe_type_declares_it():
    assert 'state.one("layout_document")' in inspect.getsource(sb._cast_label_votes)
    ports = {p.kind: p for p in CAPABILITIES["observe_type"].consumes}
    assert ports["layout_document"].cardinality is Cardinality.ZERO_OR_ONE, (
        "optional: read only when the artifact declares a model_label_drop row")
