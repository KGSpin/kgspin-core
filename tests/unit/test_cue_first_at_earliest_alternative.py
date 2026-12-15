"""A cue declared with alternatives (``a|b``) stands at the earliest alternative written in the sentence, not at the
first one declared; it still counts once."""
from kgspin_core.execution._cue_claim import CueSet, CueToken, score_sentence


def test_the_cue_stands_at_the_earliest_alternative():
    cues = CueSet(threshold=1.0, tokens=(CueToken(token="supplies|provides", weight=1.0),))
    text = "lorem provides ipsum and supplies dolor"
    score = score_sentence(cues, text, mask=False)
    assert score.first_cue_at == text.index("provides")
    assert score.total == 1.0 and len(score.hits) == 1
