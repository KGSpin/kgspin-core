"""The replay surface pre-filter applies only to plain surface strings: a changed structured entry (a ``ref`` to a
list file, a lemma, a legal form) matches text its own strings do not spell, so the pre-filter steps aside."""
from kgspin_core import replay
from kgspin_core.replay import fields as F

PATH = "relationships.supplies.anchors"
SEGS = ("relationships", "<REL_NAME>", "anchors")


def _changed(monkeypatch, old, new):
    leaves = {"base": {PATH: old}, "new": {PATH: new}}
    monkeypatch.setattr(F, "yaml_leaves", lambda compiled: leaves[compiled["which"]])
    return replay.changed_surfaces({"which": "base"}, {"which": "new"}, [F.Delta(PATH, F.VALUE, SEGS)])


def test_plain_surface_change_is_prefiltered(monkeypatch):
    assert _changed(monkeypatch, ["supplies"], ["supplies", "provides"]) == ["provides"]


def test_a_changed_ref_entry_turns_the_prefilter_off(monkeypatch):
    assert _changed(monkeypatch, [{"ref": "verbs@1.0#supply"}], [{"ref": "verbs@1.1#supply"}]) is None


def test_a_changed_lemma_entry_turns_the_prefilter_off(monkeypatch):
    assert _changed(monkeypatch, ["ships"], ["ships", {"surface": "ship", "lemma": "ship"}]) is None
