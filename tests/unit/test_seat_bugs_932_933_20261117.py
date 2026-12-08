"""BUG-932 and BUG-933, the two latent seat defects found in the c37 diagnosis.

BUG-932: spaCy's ``Token.head`` returns a fresh object on every access, so an identity test (``t.head is t``) never
holds, even at the ROOT. The seat code compares indices. The test tokens below behave like spaCy's: ``.head`` builds
a new object each time.

BUG-933: a filer mention resolved from a self-reference ("we") enters seat choice with the WRITTEN mention's span,
not one as long as the canonical name. The tokens and names are test tokens, not language content.
"""
from __future__ import annotations

from kgspin_core.execution import _seat_choice as SC


class _Tok:
    """A parse token whose ``.head`` is a FRESH object on every access (spaCy's behaviour)."""

    def __init__(self, doc, i, text, idx, dep, head_i, pos="NOUN"):
        self._doc, self.i, self.text, self.idx, self.dep_, self._h, self.pos_ = doc, i, text, idx, dep, head_i, pos

    @property
    def head(self):
        h = self._doc[self._h]
        return _Tok(h._doc, h.i, h.text, h.idx, h.dep_, h._h, h.pos_)


def _doc(rows):
    doc: list = []
    for i, (text, idx, dep, head_i, pos) in enumerate(rows):
        doc.append(_Tok(doc, i, text, idx, dep, head_i, pos))
    return doc


# "aa bbbb cc" - aa (nsubj of bbbb), bbbb (ROOT), cc (dobj of bbbb)
ROWS = [("aa", 0, "nsubj", 1, "PRON"), ("bbbb", 3, "ROOT", 1, "VERB"), ("cc", 8, "dobj", 1, "NOUN")]


def test_bug932_the_test_tokens_behave_like_spacy():
    doc = _doc(ROWS)
    assert doc[1].head is not doc[1] and doc[1].head.i == doc[1].i


def test_bug932_a_span_holding_the_root_heads_on_the_root():
    doc = _doc(ROWS)
    # the span "aa bbbb": both tokens' heads are inside it; the ROOT is the head (before the fix: the first token)
    assert SC._head(doc, 0, 7).i == 1
    assert SC._head(doc, 0, 2).i == 0                       # a span of one token heads on it
    assert SC._head(doc, 3, 11).i == 1                      # "bbbb cc": the ROOT again


def test_bug932_the_noun_frame_anchor_keeps_the_noun_of_a_copular_cue():
    # a cue "bbbb cc" where bbbb is the noun subject of the copula cc (the ROOT): the ANCHOR stays the noun
    rows = [("bbbb", 0, "nsubj", 1, "NOUN"), ("cc", 5, "ROOT", 1, "AUX"), ("dd", 8, "attr", 1, "PROPN")]
    doc = _doc(rows)
    assert SC._head(doc, 0, 7).i == 1                                   # the span's head is the copula (ROOT)
    assert SC._head(doc, 0, 7, root_heads=False).i == 0                 # the anchor reading keeps the noun
    a = SC.SeatCandidate("k:d", None, 8, 10)
    SC.syntax([a], doc, 0, 0, 7, anchor_seats={"anchor_complement": "either"})
    assert a.raw[SC.SUBJECT].get("anchor_complement") == 1.0 and a.raw[SC.OBJECT].get("anchor_complement") == 1.0


def test_bug932_the_complement_test_reads_the_root_by_index():
    # "aa bbbb cc", the copula's subject aa and its attr cc: a complement of each other; the ROOT itself is not one
    rows = [("aa", 0, "nsubj", 1, "PROPN"), ("bbbb", 3, "ROOT", 1, "AUX"), ("cc", 8, "attr", 1, "NOUN")]
    doc = _doc(rows)
    assert SC._complement_of(doc[0], doc[2]) and SC._complement_of(doc[2], doc[0])
    assert not SC._complement_of(doc[1], doc[2])            # the ROOT shares its own index as head: not a sibling


def _obj(oid, surface):
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    return TypedObject(object_id=oid, markers=MarkerArray(), attributes={"surface": surface})


def test_bug933_a_resolved_self_reference_takes_the_written_span():
    from kgspin_core.flow.spine_bindings import _seat_candidates
    filer = _obj("default:varnel corporation", "Varnel Corporation")
    occ = [(100, filer), (140, filer)]
    written = {(100, filer.object_id): "we"}
    cands, _sp, _op = _seat_candidates(occ, canonical={filer.object_id: filer}, subj_types=set(), obj_types=set(),
                                       written=lambda p, o: written.get((p, o.object_id)))
    by_start = {c.start: c for c in cands}
    assert (by_start[100].start, by_start[100].end) == (100, 102)          # "we", not len("Varnel Corporation")
    assert by_start[140].end == 140 + len("Varnel Corporation")            # the name written by name keeps its own


def test_bug933_without_a_written_lookup_the_span_is_unchanged():
    from kgspin_core.flow.spine_bindings import _seat_candidates
    filer = _obj("default:varnel corporation", "Varnel Corporation")
    cands, _sp, _op = _seat_candidates([(100, filer)], canonical={filer.object_id: filer}, subj_types=set(),
                                       obj_types=set())
    assert cands[0].end == 100 + len("Varnel Corporation")


# BUG-934: the type-signature site gives the written self-reference its own token and extent.

class _Stop(Exception):
    pass


def _ts_call(monkeypatch, *, self_at, self_text):
    import kgspin_core.flow.spine_bindings as SB
    seen = {}

    def _capture(occ, **kw):
        seen["occ"], seen["kw"] = occ, kw
        raise _Stop

    monkeypatch.setattr(SB, "_seat_candidates", _capture)
    filer = _obj("default:varnel corporation", "Varnel Corporation")
    other = _obj("default:osric widget", "Osric Widget")
    sent = {"start": 1000, "text": "Our products include the Osric Widget.", "index": 3}
    try:
        SB._type_signature_pairs(None, None, None, predicate="p", sent=sent, score=None,
                                 here=[(1025, other)], canonical={filer.object_id: filer, other.object_id: other},
                                 subjects=[filer], objects=[other], subj_types=set(), obj_types=set(), seats={},
                                 by_triple={}, rels=[], module="m", protagonist=filer, self_at=self_at,
                                 self_text=self_text)
    except _Stop:
        pass
    return filer, other, seen


def test_bug934_the_type_signature_site_passes_the_written_self_reference(monkeypatch):
    filer, other, seen = _ts_call(monkeypatch, self_at=1000, self_text="our")
    kw = seen["kw"]
    assert kw["self_ref"](1000, filer) and not kw["self_ref"](1025, other)
    assert kw["written"](1000, filer) == "Our"             # the document's own characters, not the folded match
    assert kw["written"](1025, other) is None              # a named mention keeps its own surface


def test_bug934_the_flag_and_span_are_the_written_ones(monkeypatch):
    from kgspin_core.flow.spine_bindings import _seat_candidates
    filer, other, seen = _ts_call(monkeypatch, self_at=1000, self_text="our")
    monkeypatch.undo()
    kw = seen["kw"]
    cands, _sp, _op = _seat_candidates(seen["occ"], canonical=kw["canonical"], subj_types=set(), obj_types=set(),
                                       self_ref=kw["self_ref"], written=kw["written"])
    we = [c for c in cands if c.start == 1000][0]
    assert we.self_reference == {"token": "Our", "start": 1000, "end": 1003}   # not "Varnel Corporation"
    assert we.end == 1003


def test_bug934_no_self_reference_no_written_lookup(monkeypatch):
    _f, _o, seen = _ts_call(monkeypatch, self_at=None, self_text=None)
    assert seen["kw"]["written"] is None and seen["kw"]["self_ref"] is None
