"""Batch 3.5 item 1: seating a NOMINAL event trigger.

"NMS's acquisition of Brightwave", "the acquisition of Brightwave by NMS", "Brightwave's acquisition by
NMS" and "the Lumex, Quanta and Brightwave acquisitions" all say NMS acquired Brightwave. The
trigger rule seats by reading order (rightmost typed candidate before the trigger = subject,
first after = object), which is right for an ACTIVE verb and wrong for a NOUN: a name written
directly before a nominal is its patient ("the Brightwave acquisitions"), and the agent of a
nominal is its possessor or the phrase its agent marker introduces. Measured: round 8's
`acquisitions` anchor formed the acquired company `–acquired→` the acquirer on a held-out filing (a
sentence of the shape "…(Quanta) and Brightwave acquisitions, using the acquisition method … with NMS
representing the accounting acquirer…"; names invented).

THE RULE — applies to a trigger whose FIRST token the dependency parse tags a noun, on every
predicate whose two seats share a type (the agent takes the subject seat, the patient the object
seat). Where the seats take different types the types already orient the pair and the noun is a
role or a product, not the nominal of a verb — "NMS's Chief Executive Officer", "the Johnson &
Johnson Chairman" (measured: the first version refused officer edges on two filers' titles):

* **possessor** — a seat-typed candidate followed by a possessive clitic, written directly
  before the trigger (or before its pre-modifier): the AGENT ("NMS's acquisition of Y");
* **pre-modifier** — a seat-typed candidate written directly before the trigger with no clitic:
  the PATIENT ("the Brightwave acquisitions"), unless an of-phrase patient follows the trigger, in
  which case the pre-modifier is the agent ("the Globex acquisition of Medirion");
* **of-phrase patient** — the first seat-typed candidate after the trigger reached across
  FUNCTION WORDS only (the pack's ``function_words`` block — "of", "the");
* **agent marker** — a token of the pack's ``semantics.agent_markers`` block (``by``, pack
  6.4.0) written directly after the trigger or after its of-phrase patient, followed (across
  function words only) by a seat-typed candidate: the AGENT; a possessor then becomes the
  patient ("Brightwave's acquisition by NMS").

A shape that finds no possessor, no pre-modifier and no agent marker leaves the trigger to the
reading-order rule unchanged. An agent seat left empty is filled as the schema already says
(v6.3.16 ``clause_subject_precedence``: ``protagonist_role`` seats the registrant only in an
EMPTY seat — "a nominal trigger, an agentless passive").

INPUTS ARE TOKENS FROM THE COMPILED ARTIFACT. The agent markers and the function words are
read from ``identity.linguistic_pack.vocabulary``; the possessive clitic is inflection (the
same grammatical constant ``_cue_claim.possessive_after`` and ``_deictic_match`` use). Core
names no marker, no noun and no predicate. An artifact whose pack carries no ``agent_markers``
block (every pack below 6.4.0) leaves the agent-marker shapes inert and says so once per run.
The parse is read through the duck-typed token interface ``_clause_seating`` uses (``idx``,
``text``, ``pos_``), so the rule is testable with hand-built tokens and no model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "NOMINAL_SEATING",
    "NOMINAL_AGENT_EMPTY",
    "NOMINAL_AGENT_MARKERS_ABSENT",
    "NominalSeats",
    "is_nominal_trigger",
    "nominal_seats",
]

#: Mechanism name and the reason code of an applied nominal seating.
NOMINAL_SEATING = "nominal_seating"
#: Reason code: a nominal with a patient and no agent — the subject seat is empty.
NOMINAL_AGENT_EMPTY = "nominal_agent_empty"
#: Reason code: the artifact's pack carries no `agent_markers` block (the marker arm is inert).
NOMINAL_AGENT_MARKERS_ABSENT = "agent_markers_absent"

#: The possessive clitic, ASCII or typographic, closing a word — inflection, not vocabulary
#: (the same class as ``execution._cue_claim._POSSESSIVE``).
# The possessive clitic is the pack's `possessive_clitics` (``_clitic_end()`` / ``_clitic_gap()``)


def _clitics() -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="execution._nominal_seating")


def _clitic_end() -> Any:
    return _clitics().clitic_tail


def _clitic_gap() -> Any:
    return _clitics().clitic_gap
_WS = re.compile(r"\s*")
_WORD = re.compile(r"[^\W_]+(?:[’'][^\W_]+)*")

Occurrence = Tuple[int, int, Any]      # (sentence-relative start, end, object)


@dataclass(frozen=True)
class NominalSeats:
    """What the nominal says about the two seats. Offsets are sentence-relative."""

    shape: str                                   # possessor / pre_modifier / agent_marker / …
    agent: Optional[Occurrence]
    patient: Optional[Occurrence]
    possessor: Optional[Occurrence] = None
    pre_modifier: Optional[Occurrence] = None
    of_patient: Optional[Occurrence] = None
    marker: Optional[str] = None
    #: An agent IS written (possessor, marker phrase, or pre-modifier before an of-phrase),
    #: whether or not it fits the subject seat. A written agent that does not fit leaves the
    #: seat empty and REFUSED — protagonist_role fills only a seat the text leaves unwritten.
    agent_written: bool = False


def is_nominal_trigger(doc: Optional[Sequence[Any]], start: int, end: int) -> bool:
    """True when the parse tags the trigger's FIRST token a noun.

    "acquisition of" / "acquisitions" open on a noun; "completed the acquisition of" opens on a
    verb and is read by the verbal rule. No parse → False (the caller keeps reading order).
    """
    if not doc:
        return False
    for tok in doc:
        if start <= tok.idx < end and str(tok.text).strip():
            return str(getattr(tok, "pos_", "")) in _clitics().dep["noun_tags"]
    return False


def _only_function_words(gap: str, function_words: frozenset) -> bool:
    """The gap holds whitespace and pack function words only (possibly none)."""
    rest = _WORD.sub(lambda m: "" if m.group(0).lower() in function_words else "\x00", gap)
    return "\x00" not in rest and not rest.strip()


#: K (landing step 4): how many NON-NAME tokens (a lower-case word, a number) may
#: stand between a possessor's clitic and the nominal it governs.
POSSESSOR_MODIFIER_TOKENS = 2
_NON_NAME_TOKEN = re.compile(r"(?:[a-z][a-z\-]*|\d(?:[\d,.\-]*\d)?)\s*$")


def _modifier_stops(text: str, at: int, limit: int) -> List[int]:
    """``at``, then the offset before each of up to ``limit`` trailing non-name
    tokens of ``text[:at]`` (whitespace-separated; punctuation stops the walk)."""
    stops = [at]
    cur = at
    for _ in range(limit):
        head = text[:cur].rstrip()
        m = _NON_NAME_TOKEN.search(head)
        if not m or m.start() == 0 or not head[m.start() - 1].isspace():
            break
        cur = m.start()
        stops.append(cur)
    return stops


def nominal_seats(
    text: str,
    trigger: Tuple[int, int],
    occurrences: Iterable[Occurrence],
    *,
    agent_fits: Callable[[Any], bool],
    patient_fits: Callable[[Any], bool],
    same: Callable[[Any, Any], bool],
    function_words: frozenset,
    agent_markers: frozenset,
    resolve: Optional[Callable[[str], Any]] = None,
    empty_agent_on_of_patient: bool = False,
) -> Optional[NominalSeats]:
    """The nominal's seats, or None when it names no possessor, pre-modifier or agent marker.

    ``occurrences`` are every candidate occurrence in the sentence (sentence-relative, the
    trigger rule's ``occurrences_all``). ``agent_fits`` / ``patient_fits`` say whether a
    candidate is settled in the agent / patient seat's types; ``same`` compares identities;
    ``resolve`` (optional) maps a clitic-stripped possessor text to a typed candidate.
    """
    ts, te = trigger
    occ = sorted(occurrences, key=lambda t: (t[0], -(t[1] - t[0])))

    # A pre-modifier carries no clitic, so only a candidate settled in one of the seats'
    # types can be one (an untyped birth such as a capitalised determiner is not a name
    # modifying the noun). A possessor is marked by its clitic and counts as WRITTEN
    # whatever its type.
    typed_occ = [t for t in occ if agent_fits(t[2]) or patient_fits(t[2])]

    def ending_before(at: int, *, clitic: bool, pool: Optional[list] = None) -> Optional[Occurrence]:
        """The occurrence written directly before ``at`` (whitespace only between), closed by
        a possessive clitic (``clitic=True``: in the gap, or as the end of the occurrence's
        own surface) or not. The longest such occurrence wins."""
        best: Optional[Occurrence] = None
        for s, e, o in (pool if pool is not None else (occ if clitic else typed_occ)):
            if e > at:
                continue
            gap = text[e:at]
            own_clitic = bool(_clitic_end().search(text[s:e]))
            m = _clitic_gap().match(gap)
            gap_clitic = bool(m) and not gap[m.end():].strip()
            if clitic:
                if not (gap_clitic or (own_clitic and not gap.strip())):
                    continue
            elif gap.strip() or own_clitic:
                continue
            if best is None or (e - s) > (best[1] - best[0]):
                best = (s, e, o)
        return best

    def possessor_before(at: int) -> Optional[Occurrence]:
        # A seat-typed candidate ending at the clitic wins over a longer untyped birth that
        # swallowed it ("Globex" of the registrant's identity vs a born "Globex’s", measured
        # on a held-out filing); an untyped one still counts as a WRITTEN possessor.
        return ending_before(at, clitic=True, pool=typed_occ) or ending_before(at, clitic=True)

    pre_mod = ending_before(ts, clitic=False)
    possessor = possessor_before(ts)
    if possessor is None and pre_mod is not None:
        possessor = possessor_before(pre_mod[0])
    # A possessor born WITH its clitic ("Globex’s") and never resolved is the same name
    # without it: `resolve` looks the clitic-stripped text up among the typed candidates'
    # written forms (the caller owns the index and its refusals).
    if possessor is not None and resolve is not None and not agent_fits(possessor[2]):
        bare = _clitic_end().sub("", text[possessor[0]:possessor[1]]).strip()
        hit = resolve(bare)
        if hit is not None and agent_fits(hit):
            possessor = (possessor[0], possessor[1], hit)
    # the of-phrase patient: the first occurrence after the trigger reached across function words
    of_patient: Optional[Occurrence] = None
    for s, e, o in typed_occ:
        if s < te:
            continue
        if _only_function_words(text[te:s], function_words):
            of_patient = (s, e, o)
        break
    # the agent marker: directly after the trigger or after the of-phrase patient
    agent: Optional[Occurrence] = None
    marker: Optional[str] = None
    if agent_markers:
        for anchor_end in ((of_patient[1],) if of_patient else ()) + (te,):
            gap = text[anchor_end:]
            lead = _WS.match(gap).end()
            wm = _WORD.match(gap, lead)
            if not wm or wm.group(0).lower() not in agent_markers:
                continue
            after_marker = anchor_end + wm.end()
            for s, e, o in occ:
                if s < after_marker:
                    continue
                if _only_function_words(text[after_marker:s], function_words):
                    agent, marker = (s, e, o), wm.group(0)
                break
            if agent is not None:
                break

    if empty_agent_on_of_patient and possessor is None and pre_mod is None:
        # K: the possessor of the nominal, read past at most
        # POSSESSOR_MODIFIER_TOKENS non-name tokens between the clitic and the noun
        # ("<X>’s 2023 acquisition of Y", "<X>’s proposed acquisition of Y" — landing
        # step 4; the R&D branch required nothing between them). A recorded
        # occurrence closed by the clitic is read first; else a possessor WRITTEN
        # there that no detector recorded ("… against <X> in connection with <X>’s
        # acquisition of Y" — the recorded <X> is the earlier one): its
        # clitic-stripped text (the last one to four words) is looked up through the
        # caller's possessor index.
        for n_mod, at in enumerate(_modifier_stops(text, ts, POSSESSOR_MODIFIER_TOKENS)):
            found = possessor_before(at) if n_mod else None
            if found is None and resolve is not None:
                word = f"[^\\s{re.escape(_clitics().clause_ends)}]+"
                clitic = _clitic_end().search(text[:at].rstrip())
                m = clitic and re.search(rf"({word}(?:\s+{word}){{0,3}})$", text[:clitic.start()])
                if m:
                    words = m.group(1).split()
                    for n in range(len(words), 0, -1):
                        hit = resolve(" ".join(words[-n:]))
                        if hit is not None and agent_fits(hit):
                            # the n-th word from the end, at its written offset (the words may be apart by
                            # more than one space)
                            s0 = m.start(1) + [w.start() for w in re.finditer(r"\S+", m.group(1))][-n]
                            found = (s0, m.end(1), hit)
                            break
            if found is not None:
                possessor = found
                break
    if possessor is None and pre_mod is None and agent is None:
        # K (C2): "…costs related to the acquisition of
        # Y" names NO agent. With ``empty_agent_on_of_patient`` (the caller's
        # predicate reads its agent in the SUBJECT seat) the agent seat is EMPTY —
        # the registrant may fill it (protagonist_role) and nothing else may: the
        # nearest company before the noun is not its agent. When a seat-typed name
        # stands earlier in the SAME CLAUSE (none of the pack's clause ends between it and the noun)
        # the agent is unclear — written somewhere the nominal does not say — and
        # the seat is refused rather than guessed.
        if not (empty_agent_on_of_patient and of_patient is not None
                and patient_fits(of_patient[2])):
            return None
        earlier = [t for t in typed_occ if t[1] <= ts and agent_fits(t[2])
                   and not any(ch in text[t[1]:ts] for ch in _clitics().clause_ends)]
        return NominalSeats(shape="agent_unclear" if earlier else "of_patient_only",
                            agent=None, patient=of_patient, of_patient=of_patient,
                            agent_written=bool(earlier))

    def fit(o: Optional[Occurrence], ok: Callable[[Any], bool]) -> Optional[Occurrence]:
        return o if (o is not None and ok(o[2])) else None

    if agent is not None:
        shape = "agent_marker"                    # "the acquisition of Y by X" / "Y's acquisition by X"
        patient = possessor or pre_mod or of_patient
    elif possessor is not None:
        shape = "possessor"
        agent = possessor
        patient = pre_mod if (pre_mod is not None and pre_mod != possessor) else of_patient
    elif of_patient is not None:
        shape = "pre_modifier_agent"              # "the Globex acquisition of Medirion"
        agent, patient = pre_mod, of_patient
    else:
        shape = "pre_modifier"                    # "the Brightwave acquisitions"
        patient = pre_mod
    agent_written = agent is not None
    agent = fit(agent, agent_fits)
    patient = fit(patient, patient_fits)
    if agent is not None and patient is not None and same(agent[2], patient[2]):
        return None
    if agent is None and patient is None and not agent_written:
        return None
    return NominalSeats(shape=shape, agent=agent, patient=patient, possessor=possessor,
                        pre_modifier=pre_mod, of_patient=of_patient, marker=marker,
                        agent_written=agent_written)
