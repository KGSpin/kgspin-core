"""An inversion marker before a licensing cue is matched as whole words: "not" does not fire inside "Notably"."""
from kgspin_core.execution._licensing_clause_window import LicensingWindowPolicy, is_inverted


def _policy(*markers):
    return LicensingWindowPolicy(inversion_markers=tuple(markers), inversion_lookback_tokens=4)


def test_a_marker_inside_a_longer_word_does_not_invert():
    text = "notably, lorem supplies ipsum"
    assert is_inverted(text, text.index("supplies"), _policy("not")) is None


def test_a_whole_word_marker_still_inverts():
    text = "lorem does not supply ipsum"
    assert is_inverted(text, text.index("supply"), _policy("not")) == "not"
    text = "lorem rather than ipsum supplies dolor"
    assert is_inverted(text, text.index("supplies"), _policy("rather than")) == "rather than"



def test_marker_edges_follow_its_own_characters():
    # a marker ending in punctuation is not edge-tested on that side
    text = "lorem, no.supplies ipsum"
    assert is_inverted(text, text.index("supplies"), _policy("no.")) == "no."
    # hyphenated and apostrophe forms: "-" and "'" separate words
    text = "lorem non-exclusive supplies ipsum"
    assert is_inverted(text, text.index("supplies"), _policy("non")) == "non"
    text = "lorem doesn't supply ipsum"
    assert is_inverted(text, text.index("supply"), _policy("doesn't")) == "doesn't"
    assert is_inverted(text, text.index("supply"), _policy("doesn")) == "doesn"


def test_a_longer_form_and_text_edges():
    text = "nots supplies ipsum"
    assert is_inverted(text, text.index("supplies"), _policy("not")) is None
    text = "not supplies ipsum"
    assert is_inverted(text, text.index("supplies"), _policy("not")) == "not"


def test_an_empty_marker_inverts_nothing():
    text = "lorem supplies ipsum"
    assert is_inverted(text, text.index("supplies"), _policy("")) is None
