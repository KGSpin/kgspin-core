"""A token adjudicated against a biography table row stands in a cell as a whole word, as the match it records
(word boundary) says: "director" is not in "Directorship"."""
from kgspin_core.execution.anchor_match import match_adjacent_row


def _row(text):
    return [(0, len(text))]


def test_a_token_inside_a_longer_word_is_not_in_the_row():
    text = "Lorem Ipsum\n54\nDirectorship Committee"
    assert not match_adjacent_row(text, "Lorem Ipsum", "director", rows=_row(text)).matched


def test_a_whole_word_token_is_in_the_row():
    text = "Lorem Ipsum\n54\nDirector, Chief Executive"
    assert match_adjacent_row(text, "Lorem Ipsum", "director", rows=_row(text)).matched


def _matched(cell, token):
    text = f"Lorem Ipsum\n54\n{cell}"
    return match_adjacent_row(text, "Lorem Ipsum", token, rows=_row(text)).matched


def test_token_edges_follow_its_own_characters():
    assert _matched("Sr.Vice President", "sr.")
    assert _matched("Director/Chair", "director")
    assert not _matched("Sr.Vice President", "vice pres")


def test_hyphen_apostrophe_and_underscore_separate_words():
    assert _matched("Co-Founder", "founder")
    assert _matched("Directors' Committee", "directors")
    assert _matched("director_emeritus", "director")


def test_a_plural_is_a_longer_word():
    # "director" does not stand in "Directors", for the reason it does not stand in "Directorship"
    assert not _matched("Directors", "director")


def test_unicode_unspaced_scripts_and_text_edges():
    assert _matched("Geschäftsführer", "geschäftsführer")
    assert not _matched("Geschäftsführerin", "geschäftsführer")
    assert _matched("取締役社長", "取締役")
    assert _matched("director", "director")
    assert not _matched("Director", "")
