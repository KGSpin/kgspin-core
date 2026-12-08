"""Unit tests for ``_compile_self_ref_pattern`` (ADR-036 hotfix).

The helper compiles a punctuation-tolerant ``\\b<token>\\b`` regex from
each ``coref_map`` key. Multi-token phrases like ``"the company"`` must
match real source text where the inner whitespace is interleaved with
quote / paren / curly-quote characters (e.g., ``the "Company"``,
``the 'Company'``, ``the (Company)``).

Tests are listed in this order:
1. ``the Company``
2. ``the 'Company'``
3. ``the "Company"``
4. ``the (Company)``
5. ``the  Company`` (double space)
6. ``the’Company`` (curly apostrophe)
7. ``the company.`` (sentence-end period after)
8. Negative: ``there company`` does NOT match
Plus pass-through tests for single-token (``we``, ``our``) compatibility.

Callers lower-case both pattern and text before matching (existing
painter Pass-3 contract). Tests follow the same convention.
"""

from kgspin_core.execution._self_ref_regex import _compile_self_ref_pattern


# ──────────────────────────────────────── multi-word punctuation tolerance


def test_matches_plain_the_company():
    """``the company`` (literal space) — baseline equivalence with the
    pre-hotfix simple ``\\b<token>\\b`` compile."""
    pat = _compile_self_ref_pattern("the company")
    text = "apple inc. (the company) filed quarterly results."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert matches == ["the company"], (
        f"Expected single 'the company' match; got {matches!r}"
    )


def test_matches_apostrophe_quoted_form():
    """``the 'Company'`` (single apostrophe) — the AAPL FP-RES-1 form.
    Pre-hotfix the literal space in ``re.escape("the company")`` would
    not match across ``'`` between ``the`` and ``Company``.

    The match boundary on the trailing side is the ``\\b`` after
    ``company`` (word→non-word transition before the closing ``'``);
    the match captures ``the 'company`` — leading apostrophe absorbed
    into the inner separator class, trailing one excluded by ``\\b``.
    The captured range is what feeds SlugSpan overlap detection, which
    is identical for any sub-range of the parenthesized phrase."""
    pat = _compile_self_ref_pattern("the company")
    text = "Apple Inc. (the 'Company') filed quarterly results."
    matches = list(pat.finditer(text.lower()))
    assert len(matches) == 1, f"Expected exactly one match; got {matches}"
    m = matches[0]
    # Match starts at 'the', includes the inner apostrophe + 'company'.
    assert m.group().startswith("the"), m.group()
    assert "company" in m.group(), m.group()
    assert "'" in m.group(), f"Inner apostrophe must be in match: {m.group()!r}"


def test_matches_double_quoted_form():
    """``the "Company"`` (double quote) — the UNH form, confirmed
    failure mode in post-EXECUTE smoke."""
    pat = _compile_self_ref_pattern("the company")
    text = 'UnitedHealth Group (the "Company") reported revenue.'
    matches = list(pat.finditer(text.lower()))
    assert len(matches) == 1, f"Expected exactly one match; got {matches}"
    m = matches[0]
    assert m.group().startswith("the"), m.group()
    assert "company" in m.group(), m.group()
    assert '"' in m.group(), f"Inner double-quote must be in match: {m.group()!r}"


def test_matches_paren_quoted_form():
    """``the (Company)`` — paren-only, no inner quote."""
    pat = _compile_self_ref_pattern("the company")
    text = "the (Company) reported strong earnings."
    matches = list(pat.finditer(text.lower()))
    assert len(matches) == 1, f"Expected exactly one match; got {matches}"
    m = matches[0]
    assert m.group().startswith("the"), m.group()
    assert "company" in m.group(), m.group()
    assert "(" in m.group(), f"Inner '(' must be in match: {m.group()!r}"


def test_matches_double_space():
    """``the  Company`` (two ASCII spaces) — defensive against
    whitespace artifacts in OCR'd or re-flowed PDFs."""
    pat = _compile_self_ref_pattern("the company")
    text = "the  company filed quarterly results."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert matches == ["the  company"], (
        f"Expected 'the  company' (double space) match; got {matches!r}"
    )


def test_matches_curly_apostrophe_form():
    """``the’Company’`` (U+2019 right single quotation mark) —
    common in re-flowed financial filings where ``'`` got smart-quoted."""
    pat = _compile_self_ref_pattern("the company")
    text = "Apple Inc. (the’Company’) filed."
    matches = list(pat.finditer(text.lower()))
    assert len(matches) == 1, f"Expected exactly one match; got {matches}"
    m = matches[0]
    assert m.group().startswith("the"), m.group()
    assert "company" in m.group(), m.group()
    assert "’" in m.group(), (
        f"Curly-apostrophe must be in match: {m.group()!r}"
    )


def test_matches_with_trailing_period():
    """``the company.`` — sentence-end period AFTER the token. The
    trailing ``\\b`` must hold against the period (period is a non-word
    char, so the boundary lands cleanly)."""
    pat = _compile_self_ref_pattern("the company")
    text = "the company."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert matches == ["the company"], (
        f"Expected 'the company' (trailing period) match; got {matches!r}"
    )


def test_does_not_match_there_company():
    """Negative case: ``there company`` must NOT match ``the company``.
    The leading ``\\b`` rejects matches that start in the middle of
    ``there``. Pre-hotfix this was already correct (the bug was the
    inner separator); this test locks the contract going forward."""
    pat = _compile_self_ref_pattern("the company")
    text = "there company is misnamed."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert matches == [], (
        f"False positive: 'the company' should not match 'there company'; "
        f"got {matches!r}"
    )


# ─────────────────────────────────── single-token backward-compat passthrough


def test_single_token_we_unchanged():
    """``we`` (single token) → ``\\bwe\\b`` — must NOT fire inside
    ``weekly``/``Wednesday``/``between``. Locks the bug fix from
    f56f32a."""
    pat = _compile_self_ref_pattern("we")
    text = "the wednesday weekly meeting between teams."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert matches == [], (
        f"Single-token 'we' must not match substrings; got {matches!r}"
    )


def test_single_token_we_matches_word():
    """``we`` matches the word ``we`` cleanly with word boundaries."""
    pat = _compile_self_ref_pattern("we")
    text = "We invest. Weekly meetings happen. we hire."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert matches == ["we", "we"], (
        f"Expected two 'we' matches; got {matches!r}"
    )


# ─────────────────────────────────────────────────── metachars and edge cases


def test_metachar_in_token_is_escaped():
    """``re.escape`` must escape regex metachars in tokens. Token
    ``u.s.`` has a literal ``.`` that must NOT act as a wildcard.

    NOTE: a trailing ``\\b`` after ``\\.`` requires a word→non-word
    transition — but ``.`` is itself non-word, so the trailing
    boundary won't fire if followed by another non-word char. This
    test asserts only the negative-case contract (the ``.`` does not
    act as a wildcard); positive matching of trailing-period tokens
    is out of scope and not relied on by any caller in this hotfix."""
    pat = _compile_self_ref_pattern("u.s.")
    # Without escape, "u.s." would match "uxsx" (period as wildcard).
    no_match = pat.findall("uxsx investments are unrelated.")
    assert no_match == [], f"'.' acted as wildcard; got {no_match!r}"


def test_empty_token_returns_never_matching_pattern():
    """Defensive: empty / whitespace-only token compiles to a pattern
    that never matches (caller may have a buggy bundle entry)."""
    pat_empty = _compile_self_ref_pattern("")
    pat_ws = _compile_self_ref_pattern("   ")
    text = "any text here even more text"
    assert pat_empty.findall(text) == []
    assert pat_ws.findall(text) == []


def test_three_token_phrase():
    """Phrases with 3+ tokens — verifies the join logic generalizes."""
    pat = _compile_self_ref_pattern("our holding company")
    text = "Earlier, our 'Holding' (Company) was renamed."
    matches = [m.group() for m in pat.finditer(text.lower())]
    assert len(matches) == 1, (
        f"Expected single 3-token match; got {matches!r}"
    )
