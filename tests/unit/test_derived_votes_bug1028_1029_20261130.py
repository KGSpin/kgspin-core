"""BUG-1028 (birth_anchor) and BUG-1029 (seat-scoped GLiNER): relationship-derived typing votes.

Each vote let one relationship cue type its own endpoint and then form the
edge, while counting as independent evidence. Both are now filed in the relationship typing group (family
seat_prior, R1), marked relationship-derived: they COUNT beside another family and never SETTLE a name alone. The
birth vote never goes to a name with stoplist or against evidence; the seat-scoped model keeps its own score.
"""
from __future__ import annotations

from types import SimpleNamespace

from kgspin_core.algebra import observation as OBS
from kgspin_core.flow import spine_bindings as SB


def _vote(family, mass, type_name="COMPANY", derived=False):
    detail = {OBS.RELATIONSHIP_DERIVED_KEY: True} if derived else {}
    marker = SimpleNamespace(derivation=SimpleNamespace(detail=detail))
    return SimpleNamespace(type_name=type_name, family=family, calibrated=mass, marker=marker)


def test_a_derived_vote_alone_never_settles():
    alone = [_vote("seat_prior", 0.9, derived=True)]
    assert OBS.agreeing_votes(alone, "COMPANY")[0] == {}
    assert OBS.type_evidence(alone, "COMPANY") == 0.0
    assert OBS.derived_votes_only(alone, "COMPANY")


def test_a_derived_vote_counts_beside_an_independent_family():
    votes = [_vote("seat_prior", 0.5, derived=True), _vote("spacy", 0.35)]
    assert OBS.type_evidence(votes, "COMPANY") == 0.85
    assert not OBS.derived_votes_only(votes, "COMPANY")


def test_the_real_seat_prior_beside_a_derived_vote_is_not_derived_alone():
    # one family, the group's strongest vote decides: a real prior at least as strong keeps the family independent
    votes = [_vote("seat_prior", 0.5), _vote("seat_prior", 0.5, derived=True)]
    assert OBS.type_evidence(votes, "COMPANY") == 0.5 and not OBS.derived_votes_only(votes, "COMPANY")
    stronger = [_vote("seat_prior", 0.5), _vote("seat_prior", 0.8, derived=True)]
    assert OBS.type_evidence(stronger, "COMPANY") == 0.0


def _bundle(seat_prior_types=("COMMERCIAL_OFFERING", "COMPANY")):
    onto = {t: SimpleNamespace(evidence_weights={"seat_prior": 1.0, "gliner": 1.0})
            for t in seat_prior_types}
    onto["PERSON"] = SimpleNamespace(evidence_weights={"gliner": 1.0})
    return SimpleNamespace(ontology=SimpleNamespace(items=onto.items))


class _Markers:
    def __init__(self):
        self.all = []

    def append(self, m):
        self.all.append(m)
        return m

    def live(self):
        return list(self.all)


def test_seat_scoped_model_keeps_its_score_and_is_never_family_gliner():
    obj = SimpleNamespace(markers=_Markers())
    out = []
    fams = SB._seat_scoped_votes(obj, "Part D", 0, text="", predicate="offers", seat="object", admitted=["COMMERCIAL_OFFERING"],
                                 votes={"part d": {"COMMERCIAL_OFFERING": 0.43, "PERSON": 0.9}}, markers=out,
                                 bundle=_bundle())
    assert fams == {"seat_prior"}
    (m,) = out                                                  # PERSON declares no seat_prior weight: no vote
    assert m.family == "seat_prior" and m.source_id == "seat_gliner:offers"
    assert m.raw_score == 0.43 and m.derivation.detail["model_score"] == 0.43
    assert m.derivation.detail[OBS.RELATIONSHIP_DERIVED_KEY] is True


def test_the_seat_scoped_model_reports_the_model_score(monkeypatch):
    import kgspin_core.execution._gliner_labels as GL
    monkeypatch.setattr(GL, "gliner_hits", lambda text, plan: [  # noqa: ARG005
        {"text": "Part D", "gliner_type": "product", "gliner_confidence": 0.41},
        {"text": "Part D", "gliner_type": "product", "gliner_confidence": 0.47}])
    plan = SimpleNamespace(labels=["product"], resolve=lambda _label: "COMMERCIAL_OFFERING")
    assert SB._seat_scoped_gliner("Medicare Part D drugs", plan) == {"part d": {"COMMERCIAL_OFFERING": 0.47}}


def _birth(monkeypatch, judged):
    marks = []
    monkeypatch.setattr(SB, "_mark", lambda *a, **k: marks.append((a[2], a[3], k.get("reason_code"))))
    monkeypatch.setattr(SB, "_seat_spec_of", lambda _bundle, _p: SimpleNamespace(weights={"birth_anchor": 0.5}))
    monkeypatch.setattr(SB, "identity_of", lambda _o: "obj-1")
    out = []
    SB._cast_birth_anchor_vote(SimpleNamespace(), SimpleNamespace(), _bundle(), predicate="holds_position_at",
                               seats={"object_types": ["COMPANY"]}, seat="object", member=judged,
                               canonical={}, sentence_index=3, markers_out=out)
    return out, marks


def test_the_birth_vote_never_goes_to_a_stoplisted_name(monkeypatch):
    judged = SimpleNamespace(markers=_Markers(), attributes={
        "surface": "Board", "suppressions": [{"type": "COMPANY", "token": "board", "grade": "outvotable"}]})
    out, marks = _birth(monkeypatch, judged)
    assert out == [] and marks[-1] == ("birth_anchor_vote", "refused", "birth_anchor_on_rejected_name")


def test_the_birth_vote_is_a_derived_relationship_group_vote(monkeypatch):
    judged = SimpleNamespace(markers=_Markers(), attributes={"surface": "Glassdoor"})
    out, _ = _birth(monkeypatch, judged)
    (m,) = out
    assert m.family == "seat_prior" and m.source_id == "birth_anchor:holds_position_at:object"
    assert m.raw_score == 0.5 and m.derivation.detail[OBS.RELATIONSHIP_DERIVED_KEY] is True
