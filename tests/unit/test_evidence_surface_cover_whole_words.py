"""The surface offsets of an evidence quote place a surface at a whole-word occurrence, never inside a longer word."""
from kgspin_core.execution._evidence_offsets import surface_cover


def test_surface_inside_a_longer_word_is_skipped():
    sentence = "Intelligent systems are sold by Intel today."
    assert surface_cover(sentence, ["Intel"]) == (32, 37)


def test_surface_only_inside_a_word_is_not_located():
    assert surface_cover("Intelligent systems.", ["Intel"]) is None


def test_whitespace_tolerant_match_keeps_word_edges():
    sentence = "The Big  Bank Corp and Big Bank Corporation."
    assert surface_cover(sentence, ["Big Bank Corp"]) == (4, 18)


def test_an_edge_that_is_not_a_word_character_is_not_tested():
    # "+", "(", ")" and "." end no word, so nothing beside them refuses the match
    assert surface_cover("Disney+Hulu bundle", ["Disney+"]) == (0, 7)
    assert surface_cover("x(Acme) sells", ["(Acme)"]) == (1, 7)
    assert surface_cover("Acme Corp.Ltd", ["Corp."]) == (5, 10)


def test_the_word_side_of_a_punctuated_surface_is_still_tested():
    assert surface_cover("xDisney+ and Disney+", ["Disney+"]) == (13, 20)
    assert surface_cover("Corp.Ltd", ["(Corp."]) is None


def test_scripts_written_without_spaces_are_matched_as_substrings():
    # no character marks a word end inside them, so the substring search stands
    assert surface_cover("トヨタ自動車は東京にある。", ["トヨタ"]) == (0, 3)
    assert surface_cover("Acme社は", ["Acme"]) == (0, 4)


def test_underscore_and_punctuation_separate_words():
    assert surface_cover("Lorem_Ipsum dolor", ["Lorem"]) == (0, 5)
    assert surface_cover("the Coca-Cola bottle", ["Coca"]) == (4, 8)
    assert surface_cover("Acme's supplier", ["Acme"]) == (0, 4)
    assert surface_cover("O'Neil said", ["O'Neil"]) == (0, 6)


def test_a_longer_form_is_a_longer_word():
    assert surface_cover("Directors met.", ["Director"]) is None
    assert surface_cover("Müllerstraße 5", ["Müller"]) is None
    assert surface_cover("Herr Müller, Berlin", ["Müller"]) == (5, 11)


def test_text_edges_and_empty_surfaces():
    assert surface_cover("Intel", ["Intel"]) == (0, 5)
    assert surface_cover("sold by Intel", ["Intel"]) == (8, 13)
    assert surface_cover("sold by Intel", ["", "  "]) is None
    assert surface_cover("", ["Intel"]) is None
