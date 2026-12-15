"""The registrant check compares whole tokens: the registrant's short name is the registrant, a run of characters
inside one of its words is not."""
from kgspin_core.flow.spine_bindings import _is_registrant_surface


def test_short_name_is_the_registrant():
    assert _is_registrant_surface("Apple", None, {"apple inc"})
    assert _is_registrant_surface("Apple Inc.", None, {"apple inc"})


def test_characters_inside_a_word_are_not_the_registrant():
    assert not _is_registrant_surface("Micro", None, {"microsoft corp"})
    assert not _is_registrant_surface("OS", None, {"macos holdings"})


def test_punctuation_hyphen_and_apostrophe_forms():
    # the surfaces are normalised first: punctuation is dropped, a hyphen becomes a space
    assert _is_registrant_surface("(Apple)", None, {"apple inc"})
    assert _is_registrant_surface("Coca", None, {"coca cola co"})
    assert _is_registrant_surface("Disney", None, {"disney+ holdings"})
    assert not _is_registrant_surface("Disn", None, {"disney+ holdings"})


def test_a_longer_form_is_not_the_registrant():
    assert not _is_registrant_surface("Director", None, {"directors guild"})
    assert not _is_registrant_surface("Müller", None, {"müllerbrot ag"})
    assert _is_registrant_surface("Müller", None, {"müller ag"})


def test_unspaced_scripts_and_underscore():
    assert _is_registrant_surface("トヨタ", None, {"トヨタ自動車"})
    assert _is_registrant_surface("Lorem", None, {"lorem_ipsum"})


def test_empty_surface_and_text_edges():
    assert not _is_registrant_surface("", None, {"apple inc"})
    assert not _is_registrant_surface("...", None, {"apple inc"})
    assert _is_registrant_surface("Inc", None, {"apple inc"})
