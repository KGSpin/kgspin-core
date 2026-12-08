"""PII-scrub preprocessor — redacts PII from context BEFORE any model call.

The resolver may pass document context to an external/learned judge tier
(a morphology service). Raw context can contain PII (SSN, email,
phone). This preprocessor redacts it at the cascade boundary so only the
``scrubbed_context`` ever crosses into a model-agnostic client call.

ReDoS safety (sprint BLOCKER A)
-------------------------------
This scrubber runs over *document-scale* input. Catastrophic-backtracking
("ReDoS") regexes — nested/overlapping quantifiers like ``(\\d+)+`` — can
hang the worker on adversarial input. We therefore use **only linear-time,
non-backtracking patterns**:

* every pattern is anchored on character classes with *bounded* repetition
  (``{n}`` / ``{n,m}``) or a single ``+`` over a non-overlapping class;
* no nested quantifiers, no overlapping alternations, no backreferences.

We deliberately do NOT pull in ``presidio-analyzer`` / ``scrubadub``: they
are heavy ML/NLP dependencies (presidio drags spaCy NER pipelines and a
multi-MB model), disproportionate for three deterministic PII shapes, and
the repo's standing posture is "no heavy new runtime dep without a strong
justification" (cf. the networkx / rapidfuzz pure-Python choices in
``pyproject.toml``). The patterns below are vetted to be linear-time; a
long-string performance test pins that property in the suite.

FP/FN note (VP-DS)
------------------
The scrubber is a classifier with false-positive and false-negative rates.
A false-positive redaction inside an entity *surface* would mutilate it and
hurt recall. Two mitigations: (1) we scrub *context*, never the surface
itself — the surface is carried separately in :class:`ResolutionRequest`;
(2) patterns are precise (digit-grouped shapes) rather than greedy, and the
:meth:`PIIScrubber.scrub` report lets callers audit what was redacted.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vetted, non-backtracking patterns. Each is linear-time: bounded repetition
# over disjoint character classes, no nested/overlapping quantifiers.
# ---------------------------------------------------------------------------

# US SSN: 3-2-4 digits, '-' or space separated. Bounded {n}, no backtracking.
_SSN: Pattern[str] = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")

# Email: linear via BOUNDED repetition (RFC-sane caps: local part <=64,
# each label <=63). The bound is the load-bearing ReDoS guard — an UNbounded
# `+` over the local-part class rescans the whole string looking for an
# absent '@' from every start position (O(n^2) on long no-'@' digit/hyphen
# runs). Capping each run makes per-start work constant -> overall linear.
_EMAIL: Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63}){1,8}\b"
)

# North-American phone: optional +1, then 3-3-4 groups with bounded optional
# separators / parens. Every quantifier is bounded ({0,1}) over a disjoint
# class — linear time.
_PHONE: Pattern[str] = re.compile(
    r"(?<!\d)"
    r"(?:\+?1[-.\s]?)?"
    r"(?:\(\d{3}\)|\d{3})"
    r"[-.\s]?\d{3}[-.\s]?\d{4}"
    r"(?!\d)"
)

# Ordered: SSN before phone (an SSN's 3-2-4 shape must not be eaten by the
# looser phone matcher).
_PATTERNS: Tuple[Tuple[str, str, Pattern[str]], ...] = (
    ("SSN", "[REDACTED_SSN]", _SSN),
    ("EMAIL", "[REDACTED_EMAIL]", _EMAIL),
    ("PHONE", "[REDACTED_PHONE]", _PHONE),
)


@dataclass
class ScrubReport:
    """Audit record of a scrub pass."""

    scrubbed_context: str
    redaction_counts: Dict[str, int] = field(default_factory=dict)
    spans: List[Tuple[str, int, int]] = field(default_factory=list)
    """(pii_type, start, end) offsets into the ORIGINAL context."""

    @property
    def total_redactions(self) -> int:
        return sum(self.redaction_counts.values())

    @property
    def had_pii(self) -> bool:
        return self.total_redactions > 0


class PIIScrubber:
    """Redacts SSN / email / phone from context using linear-time patterns.

    Stateless and thread-safe — compiled patterns are module-level.
    """

    def __init__(self, patterns: Tuple[Tuple[str, str, Pattern[str]], ...] = _PATTERNS):
        self._patterns = patterns

    def scrub(self, context: str) -> ScrubReport:
        """Return a :class:`ScrubReport` with redacted text + audit spans."""
        if not context:
            return ScrubReport(scrubbed_context=context or "")

        counts: Dict[str, int] = {}
        spans: List[Tuple[str, int, int]] = []

        # Record spans against the ORIGINAL text first (offsets stay truthful
        # for the audit even though substitution shifts the string).
        for pii_type, _placeholder, pattern in self._patterns:
            for m in pattern.finditer(context):
                spans.append((pii_type, m.start(), m.end()))

        scrubbed = context
        for pii_type, placeholder, pattern in self._patterns:
            scrubbed, n = pattern.subn(placeholder, scrubbed)
            if n:
                counts[pii_type] = counts.get(pii_type, 0) + n

        if counts:
            logger.debug("PIIScrubber redacted %s", counts)

        spans.sort(key=lambda s: s[1])
        return ScrubReport(scrubbed_context=scrubbed, redaction_counts=counts, spans=spans)

    def scrub_text(self, context: str) -> str:
        """Convenience: return only the redacted string."""
        return self.scrub(context).scrubbed_context


def scrub_context(context: str) -> str:
    """Module-level convenience using a default scrubber."""
    return PIIScrubber().scrub_text(context)
