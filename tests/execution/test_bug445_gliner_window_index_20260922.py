"""BUG-445 (tuner BUG-391) — GLiNER's windowed merge wrote the KEY NAME 'char_end'
into `gliner_window` for every hit after a window's first, and detect_entities'
int() of it discarded the whole chunk (53 of AAPL's 81 chunks at 37b71c81).
Model-free: the merge is pure."""

from kgspin_core.execution.ner.gliner import _merge_windows


def test_every_hit_carries_its_window_index():
    bounds = [(0, 50, 0, 40), (30, 90, 40, 91)]
    per_window = [[{"start": 1, "end": 5, "char_start": 1, "char_end": 5},
                   {"start": 10, "end": 15, "char_start": 10, "char_end": 15}],
                  [{"start": 20, "end": 25, "char_start": 20, "char_end": 25}]]
    merged = _merge_windows(bounds, per_window)
    assert [e["gliner_window"] for e in merged] == [0, 0, 1]
    assert all(isinstance(e["gliner_window"], int) for e in merged)
    assert [(e["char_start"], e["char_end"]) for e in merged] == [(1, 5), (10, 15), (50, 55)]


def test_an_unwindowed_chunk_carries_no_window_key():
    merged = _merge_windows([(0, 99, 0, 100)], [[{"start": 1, "end": 5}, {"start": 7, "end": 9}]])
    assert all("gliner_window" not in e for e in merged) and len(merged) == 2
