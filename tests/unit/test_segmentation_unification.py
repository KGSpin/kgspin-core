"""ADR-053 byte-parity tests — chunker + anchor scanner agree on segmentation.

Three layers:

1. ``canonicalize_text`` invariant — idempotent and handles dirty inputs
   (mixed `\\n` / `\\r\\n`, NBSP, NFC-equivalent codepoints, ellipsis).
2. ``segment_sentences`` invariant — for the source it produces,
   ``source[s.start:s.end] == s.text`` byte-equal at every index.
3. Cross-call-site parity — at sentence index ``N``,
   ``_text_to_sentences(text)[N]["text"]`` matches the chunker's
   ``Chunk.sentences[N]`` byte-equal AND their ``(start_offset,
   end_offset)`` tuples agree in canonical-document coordinates.

These are pure code-correctness tests: no model fit, no LLM call, no
real corpus. The fixtures are deliberately small — ADR-053's RICE
score is structural correctness, not statistical sampling.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# THIS FILE WAS SPLIT, NOT
# DELETED, and the reason is AC-6.
#
# `DocumentChunker` (execution/chunking_pipeline.py) went with the legacy
# extractor path, and with it the eleven chunker/anchor-scanner PARITY tests
# below line 150 of the original file: they asserted that the chunker's
# per-chunk segmentation is byte-exact against `nlp.segment_sentences`, and
# there is no chunker left for the claim to be about.
#
# The twelve tests that remain are the ones that exercise `kgspin_core.nlp`
# ITSELF — canonicalisation and byte-exact segmentation. `nlp/segmentation.py`
# is one of the two SIBLING UTILITIES this sprint deliberately did not delete
# (kgspin-tuner's `tuning/line_unwrap.py` imports it in production), and this
# was its only surviving coverage in the suite. Deleting the file wholesale to
# clear a collection error would have removed the only test standing behind a
# public name another repo depends on — which is the opposite of what AC-6
# asks for.
#
# Deleted with the legacy path (named, per the sprint bar):
#   test_chunker_byte_exact_per_chunk
#   test_anchor_and_chunker_text_parity
#   test_anchor_and_chunker_offset_parity
#   test_thread_a_anchor_scanner_matches_chunker_when_bundle_threaded
#   test_thread_a_pre_fix_drift_signature_without_bundle
#   test_dirty_input_chunker_anchor_parity
#   test_oversized_paragraph_table_rows_parity
#   test_oversized_paragraph_bullet_list_parity
#   test_oversized_paragraph_byte_exact_chunk_text
# ---------------------------------------------------------------------------
from kgspin_core.nlp import canonicalize_text, segment_sentences


# ---------------------------------------------------------------------------
# Layer 1: canonicalize_text
# ---------------------------------------------------------------------------


def test_canonicalize_idempotent_on_empty():
    assert canonicalize_text("") == ""


def test_canonicalize_nfc_combining_form():
    """Decomposed `e + combining acute` collapses to precomposed `é`."""
    decomposed = "Café"  # 'Cafe' + U+0301 COMBINING ACUTE ACCENT
    precomposed = "Café"  # 'Caf' + U+00E9 LATIN SMALL LETTER E WITH ACUTE
    assert canonicalize_text(decomposed) == canonicalize_text(precomposed)
    assert canonicalize_text(precomposed) == precomposed


def test_canonicalize_line_endings_unified():
    assert canonicalize_text("a\r\nb\rc\nd") == "a\nb\nc\nd"


def test_canonicalize_horizontal_whitespace_collapsed():
    """Tabs, NBSPs, multi-spaces all fold to a single ASCII space."""
    # ASCII space, tab, NBSP, narrow NBSP, multi-space
    dirty = "a \tb c d  e"
    cleaned = canonicalize_text(dirty)
    assert cleaned == "a b c d e"


def test_canonicalize_ascii_symbol_equivalents_stripped():
    """ADR-053 §2.4 — (R) (TM) (SM) removed; Unicode forms preserved."""
    assert canonicalize_text("Acme(R) widget") == "Acme widget"
    assert canonicalize_text("Acme (TM) widget") == "Acme widget"
    assert canonicalize_text("Acme(sm) widget") == "Acme widget"
    # Unicode forms survive — bundle-driven anchor rules match on them
    assert "®" in canonicalize_text("Acme® widget")
    assert "™" in canonicalize_text("Acme™ widget")


def test_canonicalize_idempotent():
    """Calling canonicalize_text twice returns the same string."""
    sample = "Caf́e (R) ran over\r\nthe lazy\tdog."
    once = canonicalize_text(sample)
    twice = canonicalize_text(once)
    assert once == twice


def test_canonicalize_ellipsis_vs_three_dots_preserved_as_emitted():
    """ADR-053 does NOT rewrite `…` to `...` (semantic-preserving)."""
    assert "…" in canonicalize_text("Lorem ipsum…")
    assert "..." in canonicalize_text("Lorem ipsum...")


# ---------------------------------------------------------------------------
# Layer 2: segment_sentences byte-exact invariant
# ---------------------------------------------------------------------------


def test_segment_byte_exact_invariant_simple():
    text = "Apple Inc. is a company. It makes phones. Tom Avelin leads it."
    canonical = canonicalize_text(text)
    sents = segment_sentences(canonical)
    for s in sents:
        assert canonical[s.start:s.end] == s.text, (
            f"byte invariant violated at offset {s.start}:{s.end}"
        )


def test_segment_byte_exact_with_unicode_input():
    """NFC-equivalent inputs produce byte-equal sentences post-canonicalize."""
    decomposed = "Café is open. The owner is André."
    precomposed = "Café is open. The owner is André."
    a = segment_sentences(canonicalize_text(decomposed))
    b = segment_sentences(canonicalize_text(precomposed))
    assert [s.text for s in a] == [s.text for s in b]
    assert [(s.start, s.end) for s in a] == [(s.start, s.end) for s in b]


def test_segment_byte_exact_with_mixed_line_endings():
    """Sentence boundaries identical for `\\n` / `\\r\\n` / `\\r` variants."""
    base = "First sentence. Second one.\nThird sentence."
    variants = [base, base.replace("\n", "\r\n"), base.replace("\n", "\r")]
    canonical_sentences = [
        [s.text for s in segment_sentences(canonicalize_text(v))]
        for v in variants
    ]
    assert canonical_sentences[0] == canonical_sentences[1]
    assert canonical_sentences[1] == canonical_sentences[2]


def test_segment_returns_empty_on_empty():
    assert segment_sentences("") == []


def test_segment_handles_nbsp_input():
    text = "First sentence here. Second sentence here."
    canonical = canonicalize_text(text)
    sents = segment_sentences(canonical)
    # After canonical state, NBSP → space, so the regex `(?<=[.!?])\s+(?=[A-Z])`
    # splits cleanly into two sentences.
    assert len(sents) == 2
    assert sents[0].text == "First sentence here."
    assert sents[1].text == "Second sentence here."


# ---------------------------------------------------------------------------
# Layer 3: chunker + anchor scanner parity
# ---------------------------------------------------------------------------


# A minimal multi-paragraph text — small enough that the chunker's
# default ``max_chunk_size=3000`` packs everything into a single chunk,
# so ``Chunk.sentences`` indexes directly comparable to the orchestrator's
# flat sentence list.
_PARITY_FIXTURE = (
    "Apple Inc. is a multinational technology company. "
    "It makes iPhones, iPads, and Mac computers.\n\n"
    "Tom Avelin serves as CEO. He took over from Stefan Jorvik in 2011. "
    "The company is headquartered in Cupertino, California.\n\n"
    "Johnson & Johnson is a pharmaceutical company. "
    "It acquired Proteologix for an undisclosed amount."
)


