"""The ``possessive`` seat vote speaks only for the trigger it is read at.

A candidate that is the possessor (``poss``) of a word casts ``possessive`` toward the predicate's declared
``formation.possessor_seat`` only where the possessed word is what the cue is about: a word of the cue, the noun a cue
word modifies, or a role holder of the cue's own verb frame. A possessor of any other word of the sentence ("<X>'s chief
said <Y> is a subsidiary of <Z>", "<X>'s chief leads a subsidiary of <Z>") casts nothing for this trigger. The test tokens behave like spaCy's (``.head`` is a fresh object on every access). Every name is
invented.
"""
from __future__ import annotations

from kgspin_core.execution import _seat_choice as SC


class _Tok:
    def __init__(self, doc, i, text, idx, dep, head_i, pos):
        self._doc, self.i, self.text, self.idx, self.dep_, self._h, self.pos_ = doc, i, text, idx, dep, head_i, pos

    @property
    def head(self):
        h = self._doc[self._h]
        return _Tok(h._doc, h.i, h.text, h.idx, h.dep_, h._h, h.pos_)

    @property
    def children(self):
        return [t for t in self._doc if t._h == self.i and t.i != self.i]


def _doc(rows):
    doc: list = []
    for i, (text, idx, dep, head_i, pos) in enumerate(rows):
        doc.append(_Tok(doc, i, text, idx, dep, head_i, pos))
    return doc


def _cand(key, start, text):
    return SC.SeatCandidate(key, None, start, start + len(text))


def _possessive(c):
    return c.raw[SC.SUBJECT].get("possessive"), c.raw[SC.OBJECT].get("possessive")


# "Orvik's chief said Castrel is a subsidiary of Darvale" - Orvik possesses "chief", the subject of "said"
UNRELATED = [("Orvik", 0, "poss", 2, "PROPN"), ("'s", 5, "case", 0, "PART"), ("chief", 8, "nsubj", 3, "NOUN"),
             ("said", 14, "ROOT", 3, "VERB"), ("Castrel", 19, "nsubj", 5, "PROPN"), ("is", 27, "ccomp", 3, "AUX"),
             ("a", 30, "det", 7, "DET"), ("subsidiary", 32, "attr", 5, "NOUN"), ("of", 43, "prep", 7, "ADP"),
             ("Darvale", 46, "pobj", 8, "PROPN")]


def test_a_possessor_of_an_unrelated_word_casts_nothing():
    doc = _doc(UNRELATED)
    orvik, castrel, darvale = _cand("o", 0, "Orvik"), _cand("c", 19, "Castrel"), _cand("d", 46, "Darvale")
    SC.syntax([orvik, castrel, darvale], doc, 0, 32, 42, possessor_seat=SC.OBJECT,
              anchor_seats={"anchor_attachment": "object", "anchor_complement": "subject",
                            "anchor_possessor": "object"})
    assert _possessive(orvik) == (None, None)
    assert "anchor_possessor" not in orvik.raw[SC.OBJECT]
    assert darvale.raw[SC.OBJECT].get("anchor_attachment") == 1.0       # the frame's own reading is untouched


# "Castrel is Orvik's subsidiary" - Orvik possesses the cue noun itself
OF_THE_CUE = [("Castrel", 0, "nsubj", 1, "PROPN"), ("is", 8, "ROOT", 1, "AUX"), ("Orvik", 11, "poss", 4, "PROPN"),
              ("'s", 16, "case", 2, "PART"), ("subsidiary", 19, "attr", 1, "NOUN")]


def test_the_possessor_of_the_cue_casts_toward_the_declared_seat():
    doc = _doc(OF_THE_CUE)
    castrel, orvik = _cand("c", 0, "Castrel"), _cand("o", 11, "Orvik")
    SC.syntax([castrel, orvik], doc, 0, 19, 29, possessor_seat=SC.OBJECT)
    assert _possessive(orvik) == (-1.0, 1.0)
    assert _possessive(castrel) == (None, None)


# "Orvik's unit acquired Harvell" - Orvik possesses "unit", the subject role holder of the cue's frame
OF_A_ROLE_HOLDER = [("Orvik", 0, "poss", 2, "PROPN"), ("'s", 5, "case", 0, "PART"), ("unit", 8, "nsubj", 3, "NOUN"),
                    ("acquired", 13, "ROOT", 3, "VERB"), ("Harvell", 22, "dobj", 3, "PROPN")]


def test_the_possessor_of_a_role_holder_of_the_frame_casts():
    doc = _doc(OF_A_ROLE_HOLDER)
    orvik, harvell = _cand("o", 0, "Orvik"), _cand("h", 22, "Harvell")
    SC.syntax([orvik, harvell], doc, 0, 13, 21, possessor_seat=SC.SUBJECT)
    assert _possessive(orvik) == (1.0, -1.0)


# "Orvik's chief said Castrel acquired Harvell" - the cue's frame is "acquired"; "chief" holds no role in it
OUTSIDE_THE_FRAME = [("Orvik", 0, "poss", 2, "PROPN"), ("'s", 5, "case", 0, "PART"),
                     ("chief", 8, "nsubj", 3, "NOUN"), ("said", 14, "ROOT", 3, "VERB"),
                     ("Castrel", 19, "nsubj", 5, "PROPN"), ("acquired", 27, "ccomp", 3, "VERB"),
                     ("Harvell", 36, "dobj", 5, "PROPN")]


def test_a_possessor_outside_the_cues_frame_casts_nothing():
    doc = _doc(OUTSIDE_THE_FRAME)
    orvik, castrel, harvell = _cand("o", 0, "Orvik"), _cand("c", 19, "Castrel"), _cand("h", 36, "Harvell")
    SC.syntax([orvik, castrel, harvell], doc, 0, 27, 35, possessor_seat=SC.SUBJECT)
    assert _possessive(orvik) == (None, None)
    assert castrel.raw[SC.SUBJECT].get("role") == 1.0


def test_no_declared_seat_casts_nothing_even_for_the_cue():
    doc = _doc(OF_THE_CUE)
    orvik = _cand("o", 11, "Orvik")
    SC.syntax([orvik], doc, 0, 19, 29, possessor_seat=None)
    assert _possessive(orvik) == (None, None)


# "Orvik's chief leads a subsidiary of Darvale" - "chief" is the subject of the verb that governs the noun cue, not a
# role holder of a frame of the cue's own
GOVERNING_VERB = [("Orvik", 0, "poss", 2, "PROPN"), ("'s", 5, "case", 0, "PART"), ("chief", 8, "nsubj", 3, "NOUN"),
                  ("leads", 14, "ROOT", 3, "VERB"), ("a", 20, "det", 5, "DET"), ("subsidiary", 22, "dobj", 3, "NOUN"),
                  ("of", 33, "prep", 5, "ADP"), ("Darvale", 36, "pobj", 6, "PROPN")]


def test_a_possessor_of_the_governing_verbs_subject_casts_nothing_for_a_noun_cue():
    doc = _doc(GOVERNING_VERB)
    orvik, darvale = _cand("o", 0, "Orvik"), _cand("d", 36, "Darvale")
    SC.syntax([orvik, darvale], doc, 0, 22, 32, possessor_seat=SC.OBJECT,
              anchor_seats={"anchor_attachment": "object"})
    assert _possessive(orvik) == (None, None)
    assert darvale.raw[SC.OBJECT].get("anchor_attachment") == 1.0


# "Orvik's majority-owned unit is Castrel" - the cue "majority-owned" modifies "unit", the word Orvik possesses
MODIFIED = [("Orvik", 0, "poss", 5, "PROPN"), ("'s", 5, "case", 0, "PART"), ("majority", 8, "npadvmod", 4, "NOUN"),
            ("-", 16, "punct", 4, "PUNCT"), ("owned", 17, "amod", 5, "VERB"), ("unit", 23, "nsubj", 6, "NOUN"),
            ("is", 28, "ROOT", 6, "AUX"), ("Castrel", 31, "attr", 6, "PROPN")]


def test_the_possessor_of_the_noun_the_cue_modifies_casts():
    doc = _doc(MODIFIED)
    orvik, castrel = _cand("o", 0, "Orvik"), _cand("c", 31, "Castrel")
    SC.syntax([orvik, castrel], doc, 0, 8, 22, possessor_seat=SC.OBJECT)
    assert _possessive(orvik) == (-1.0, 1.0)
    assert _possessive(castrel) == (None, None)


# "Orvik's rival, a subsidiary of Darvale, grew" - the cue noun is an aside to "rival"; it does not modify it, so what
# Orvik possesses is not what the cue names
ASIDE = [("Orvik", 0, "poss", 2, "PROPN"), ("'s", 5, "case", 0, "PART"), ("rival", 8, "nsubj", 9, "NOUN"),
         (",", 13, "punct", 2, "PUNCT"), ("a", 15, "det", 5, "DET"), ("subsidiary", 17, "appos", 2, "NOUN"),
         ("of", 28, "prep", 5, "ADP"), ("Darvale", 31, "pobj", 6, "PROPN"), (",", 38, "punct", 2, "PUNCT"),
         ("grew", 40, "ROOT", 9, "VERB")]


def test_a_possessor_of_a_noun_the_cue_only_stands_beside_casts_nothing():
    doc = _doc(ASIDE)
    orvik, darvale = _cand("o", 0, "Orvik"), _cand("d", 31, "Darvale")
    SC.syntax([orvik, darvale], doc, 0, 17, 27, possessor_seat=SC.OBJECT,
              anchor_seats={"anchor_attachment": "object"})
    assert _possessive(orvik) == (None, None)
    assert darvale.raw[SC.OBJECT].get("anchor_attachment") == 1.0
