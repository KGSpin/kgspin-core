"""Punctuation-tolerant regex compilation for self-reference coreference tokens.

Callers compile a ``\\b<token>\\b``
pattern from each ``coref_map`` key for self-ref painting. A naive
compile fails to match real source strings like ``the "Company"``
(double-quoted) or ``the 'Company'`` (apostrophe) because the inner
whitespace becomes a literal space that cannot match across an
interleaved quote / paren / curly-quote.

This helper splits multi-token phrases on whitespace and rejoins with
a permissive separator class that absorbs ASCII space/tab, single
quote, double quote, backtick, parentheses, and curly quotes
(U+2018 U+2019 U+201C U+201D). Single-token phrases (``we``, ``our``)
keep the simple ``\\b<token>\\b`` form so existing painter Pass-3
semantics are preserved unchanged for those tokens.

Callers remain responsible for case-folding (the painter and the
fan_out paint pass both lower-case both the sentence text and the
token before compile/match — this helper does NOT make the regex
case-insensitive).
"""

from __future__ import annotations

import re

# One or more of: whitespace, ASCII single/double quote, backtick,
# ASCII parens, curly single quotes (U+2018 U+2019), curly double
# quotes (U+201C U+201D). One-or-more so ``the  Company`` (double
# space) or ``the ('Company')`` (paren+quote stack) both match.
_INNER_SEP = r"[\s'\"`()‘’“”]+"

_NEVER_MATCH = re.compile(r"(?!x)x")


def _compile_self_ref_pattern(token: str) -> "re.Pattern[str]":
    """Compile a punctuation-tolerant ``\\b...\\b`` regex for ``token``.

    Behavior:
      - Single-token (``"we"``, ``"our"``) → ``r"\\bwe\\b"``: identical
        to the prior simple compile site (preserves painter Pass-3
        backward-compat for short pronoun tokens).
      - Multi-token (``"the company"``) → ``\\bthe<sep>+company\\b`` where
        ``<sep>`` is the punctuation-tolerant separator class. Matches
        ``the company``, ``the 'Company'``, ``the "Company"``,
        ``the (Company)``, ``the  Company`` (double space), and
        curly-quoted variants.
      - Empty / whitespace-only token → never-matching pattern.
    """
    parts = token.strip().split()
    if not parts:
        return _NEVER_MATCH
    if len(parts) == 1:
        return re.compile(r"\b" + re.escape(parts[0]) + r"\b")
    escaped = [re.escape(p) for p in parts]
    return re.compile(r"\b" + _INNER_SEP.join(escaped) + r"\b")


__all__ = ["_compile_self_ref_pattern"]
