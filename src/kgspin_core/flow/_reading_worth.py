"""What each reading of a relationship is worth at admission, and which of them hold it up.

A relationship carries one record per reading that formed it (:mod:`._formations`). Admission judges every reading on
what that reading itself read:

``worth = max(0, weight x confidence - what speaks against it)``

The weight is the producer's own on a summed floor and 1 on a floor per source. Seven things can speak against a reading,
each at a weight the bundle declares:

* ``denial``, ``speculation``: the sentence says that the reading is not so ("did not acquire", "failed to acquire"), or
  only that it might be ("may acquire") (:mod:`._assertion`). Asked of every reading.
* ``contrast``: the reading stands across a contrast ("rather than", "instead of"), its parts partly among the words
  the phrase introduces and partly not (:mod:`._contrast`). Asked of every reading.
* ``licensing_cue``: a declared trigger word formed the reading and does not license it: the word and both endpoints do
  not stand in one clause (:func:`licence`). In a flow with no parse, where no contrast can be read, a contrast phrase
  right before the word costs it the licence too. A reading no trigger word
  formed (a model's, an LLM's, a possessive, two types in one sentence) has no licence to lose.
* ``clause_licence``: the clause the reading stands in gives the relationship another subject, or its object to another
  statement. Read of every reading but the anchor's own, which seated its subject by that rule.
* ``contradictor``: a declared contradictor stands among the words that join the reading's names, or hangs on one of
  them (:mod:`._contradictors`). Where no parse can say so, one anywhere in the sentences of its support counts.
* ``sentence_distance``: how many sentences its support crosses.

The two licences take the reading to 0 where the bundle declares no weight for them. A list member stands where its
list's header stands (the record's ``list_cue_at``), in the header's clause and in the header's sentence.

A reading something took to 0 adds nothing and reaches no floor, a floor of 0 included.
"""

from __future__ import annotations

from typing import Any, Collection, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from kgspin_core.flow import _assertion as _AS
from kgspin_core.flow import _contradictors as _CD
from kgspin_core.flow import _contrast as _CT
from kgspin_core.flow import _formations as _FM
from kgspin_core.flow import _rel_producers as _RP

#: The elements a declared trigger word forms; only these have a licence to lose.
TRIGGER_ELEMENTS = frozenset({_FM.ANCHOR_TOKEN, _FM.CUE_TOKENS, _FM.LIST_HEADER})

DENIAL, SPECULATION = _AS.DENIAL, _AS.SPECULATION
CONTRAST = "contrast"
LICENSING = "licensing_cue"
CLAUSE_LICENCE = "clause_licence"
CONTRADICTOR = "contradictor"
#: The names a reading's ``against`` may hold.
TERMS: Tuple[str, ...] = (DENIAL, SPECULATION, CONTRAST, LICENSING, CLAUSE_LICENCE, CONTRADICTOR, _RP.DISTANCE_SIGNAL)

Span = Tuple[int, int]
SEATS = ("subject", "object")


def _sb() -> Any:
    from kgspin_core.flow import spine_bindings
    return spine_bindings


def licence(reading: Mapping[str, Any], text: str, start: int, policy: Any, contrasts_read: bool = False
            ) -> Optional[str]:
    """Why a trigger-formed reading loses its licence, or None where it keeps it (or has none to lose).

    Read at the reading's own words: its trigger and both endpoints stand in one clause of ``text`` (which starts at the
    document offset ``start``), and no inversion cue stands right before the trigger; that last test is only for a text
    whose contrasts no parse reads (``contrasts_read``: :mod:`._contrast` has judged them). An endpoint nothing wrote
    stands with the other one. One licensed trigger word is enough."""
    from kgspin_core.execution import _licensing_clause_window as W
    from kgspin_core.execution._word_edges import lower_in_place
    if not policy.enabled or reading["formation_reason"]["element"] not in TRIGGER_ELEMENTS or not text:
        return None
    clauses = W.split_clauses(text, policy)
    low = lower_in_place(text)

    def clause(at: int) -> Optional[Span]:
        return next(((a, b) for a, b in clauses if a <= at - start < b), None)
    header = reading.get(_FM.LIST_CUE_AT)
    ends = ([clause(int(header))] if header is not None else
            [clause(int(span[0])) for span in reading["endpoint_spans"].values() if span])
    if len(set(ends)) > 1 and policy.refuse_cross_clause:
        return W.CROSS_CLAUSE_REASON
    why = W.NO_LICENSING_CUE_REASON if policy.require_cue_in_clause else None
    for span in reading["element"]["spans"]:
        here = clause(int(span[0]))
        if here is None or (ends and here not in ends):
            continue
        if contrasts_read or W.is_inverted(low[here[0]:here[1]], int(span[0]) - start - here[0], policy) is None:
            return None
        why = W.INVERTED_CUE_REASON
    return why


class Text:
    """The text the readings stand in: the layout's own, and its sentences."""

    def __init__(self, state: Any, bundle: Any) -> None:
        self.state, self.bundle = state, bundle
        layout = (state.one("layout_document") if state.has("layout_document") else None) or {}
        self.text = str(layout.get("text") or "")
        self.sentences = {int(s["index"]): s for s in layout.get("sentences") or () if "end" in s}
        self._policies: Dict[str, Any] = {}

    def policy(self, predicate: str) -> Any:
        from kgspin_core.execution._licensing_clause_window import policy_from_bundle
        if predicate not in self._policies:
            self._policies[predicate] = policy_from_bundle(self.bundle, predicate)
        return self._policies[predicate]

    def sentences_of(self, reading: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        return [self.sentences[i] for i in _FM.sentences(reading["sentence_index"]) if i in self.sentences]

    def stretch(self, reading: Mapping[str, Any]) -> Span:
        """The document span of the sentences the reading's support stands in."""
        here = self.sentences_of(reading)
        return (int(here[0]["start"]), int(here[-1]["end"])) if here else (0, 0)


class Judged(NamedTuple):
    """One reading as admission judges it."""

    #: The record it judges; None for an edge that carries no records, judged on its producers' confidences.
    record: Optional[Mapping[str, Any]]
    producer: Optional[str]
    #: The confidence it is weighed at; None where the edge carries no number at all.
    confidence: Optional[float]
    basis: str
    weight: float
    #: What speaks against it: term to amount, and term to the reason or word found.
    against: Mapping[str, float]
    why: Mapping[str, Any]
    worth: Optional[float]
    #: Its own source's floor; None on a summed floor, or where the relationship declares none.
    floor: Optional[float]
    #: On a floor per source, it reached that floor; on a summed floor, it adds something.
    stands: bool

    def record_of(self) -> Dict[str, Any]:
        """The reading as an event names it."""
        return {"producer": self.producer, "confidence": self.confidence, "weight": self.weight,
                "against": dict(self.against), "worth": self.worth, "floor": self.floor, "stands": self.stands,
                **({"formation_reason": self.record["formation_reason"], "sentence_index": self.record["sentence_index"]}
                   if self.record is not None else {})}


class Judge:
    """Judges the readings of every relationship of one admission step."""

    def __init__(self, state: Any, bundle: Any, predicates: Collection[str], parses: bool = False) -> None:
        sb = _sb()
        self._sb, self.at, self.bundle, self._parses = sb, Text(state, bundle), bundle, parses
        self.floors, self.summed = sb._rel_confidence_floors(bundle), sb._rel_collapse_table(bundle)
        #: ``parses``: the flow parses its sentences, so a contrast in one can be read.
        self.contrasts = _CT.Contrasts(self.at, parses)
        self.assertions = _AS.Assertions(self.contrasts, bundle)
        self._clause = sb._clause_licence_reader(state, bundle, predicates)

    def weights_against(self, predicate: str) -> Dict[str, Optional[float]]:
        """The declared weight of each term; None for a licence the bundle gives no weight,
        which takes the reading to 0."""
        spec = self._sb._seat_spec_of(self.bundle, predicate)
        said, window = self.assertions.policy(predicate), self.at.policy(predicate)
        return {DENIAL: said.denial_weight, SPECULATION: said.speculation_weight,
                CONTRAST: window.contrast_weight, LICENSING: window.weight,
                CLAUSE_LICENCE: self._sb._clause_licence_weight(self.bundle, predicate),
                CONTRADICTOR: float(spec.weights.get(CONTRADICTOR) or 0.0) if spec is not None else 0.0,
                _RP.DISTANCE_SIGNAL: self._sb._distance_weight(self.bundle, predicate) or 0.0}

    def _found(self, rel: Mapping[str, Any], reading: Optional[Mapping[str, Any]], declared: Mapping[str, Any]
               ) -> Dict[str, Tuple[float, Any]]:
        """Term to ``(how much of it there is, the reason or word)`` for one reading."""
        predicate = str(rel.get("predicate") or "")
        out: Dict[str, Tuple[float, Any]] = {}
        text, start = str(rel.get("evidence") or ""), 0
        apart = int(rel.get(_RP.SENTENCES_APART_KEY) or 0)
        if reading is not None:
            start, end = self.at.stretch(reading)
            text = self.at.text[start:end] or text
            apart = _FM.sentences_apart(reading)
            said = self.assertions.against(rel, reading)
            if said is not None:
                out[said["kind"]] = 1, said
            across = self.contrasts.denies(rel, reading)
            if across is not None:
                out[CONTRAST] = 1, across
            why = licence(reading, self.at.text[start:end], start, self.at.policy(predicate),
                          self.contrasts.reads(reading, predicate))
            if why is not None:
                out[LICENSING] = 1, why
            if self._clause is not None and reading["formation_reason"]["element"] != _FM.ANCHOR_TOKEN:
                marked = self._clause(rel, list(_FM.sentences(reading["sentence_index"])))
                if marked is not None:
                    out[CLAUSE_LICENCE] = 1, marked
        if declared[CONTRADICTOR]:
            token = self._contradicted(reading, text, self._sb._seat_decl(self.bundle, predicate).get("contradictors") or ())
            if token is not None:
                out[CONTRADICTOR] = 1, token
        if declared[_RP.DISTANCE_SIGNAL] and apart:
            out[_RP.DISTANCE_SIGNAL] = apart, apart
        return out

    def _contradicted(self, reading: Optional[Mapping[str, Any]], text: str, tokens: Sequence[str]) -> Optional[str]:
        """The declared contradictor that counts against the reading in one of its sentences, or None. ``text`` is
        asked as it stands where the reading names no sentence."""
        sentences = self.at.sentences_of(reading) if reading is not None else []
        for sentence in sentences:
            here, s0 = str(sentence.get("text") or ""), int(sentence["start"])

            def local(spans: Any) -> List[Span]:
                return [(int(s[0]) - s0, int(s[1]) - s0) for s in spans if s and 0 <= int(s[0]) - s0 < len(here)]
            if _CD.written(here, tokens):                                      # no contradictor, no parse
                found = _CD.against(self._sb._seat_parse(here) if self._parses else None, here, tokens,
                                    local(reading["endpoint_spans"].values()),
                                    local((reading["element"] or {}).get("spans") or ()))
                if found is not None:
                    return found.token
        if sentences:
            return None
        return next((c.token for c in _CD.written(text, tokens)), None)

    def judge(self, rel: Mapping[str, Any]) -> List[Judged]:
        """Every reading of ``rel``, in the order of its records."""
        predicate = str(rel.get("predicate") or "")
        summed, cells = self.summed.get(predicate), self.floors.get(predicate)
        declared = self.weights_against(predicate)
        readings = [(f, str(f["producer"]), f["confidence"], f["confidence_basis"] == _FM.UNDECLARED)
                    for f in rel.get(_FM.FORMATIONS_KEY) or ()]
        if not readings:
            first = _RP.initial_producer(rel)
            readings = [(None, p, c, p == first and _RP.undeclared(rel)) for p, c in _RP.ensure(rel).items()] or [
                (None, None, _RP._float(rel.get("confidence")), False)]
        out = []
        for record, producer, stated, undeclared in readings:
            source = _RP.source_for(producer) if producer else None
            confidence, basis = _RP.judged_at(producer, stated)
            if summed is not None:
                weight = float(summed[0].get(producer, 0.0))
            else:
                weight = 1.0
            found = self._found(rel, record, declared)
            against = {t: (weight if declared[t] is None else round(declared[t] * much, 6))
                       for t, (much, _why) in found.items()}
            floor = None if summed is not None or cells is None else cells.get(source)
            value, cut = (None, False) if confidence is None else _RP.worth(confidence, weight, against)
            stands = (value or 0.0) > 0 if summed is not None else not cut and (
                floor is None or value is None or value >= floor)
            out.append(Judged(record, producer, confidence, basis, weight, against,
                              {t: why for t, (_much, why) in found.items()}, value, floor, stands))
        return out


def stamp(rel: Dict[str, Any], judged: Sequence[Judged]) -> None:
    """Each record of ``rel`` says what it is worth, what was taken off, and whether it holds the relationship up."""
    if any(j.record is not None for j in judged):
        rel[_FM.FORMATIONS_KEY] = [{**j.record, "worth": j.worth, "against": dict(j.against), "stands": j.stands}
                                   for j in judged]


__all__: Sequence[str] = ("CLAUSE_LICENCE", "CONTRADICTOR", "CONTRAST", "DENIAL", "LICENSING", "SPECULATION", "TERMS", "TRIGGER_ELEMENTS", "Judge", "Judged",
                          "Text", "licence", "stamp")
