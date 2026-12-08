"""after a colon, a ";" between two runs starts a NEW list (its own list_id).

Blueprint E1621 on lorem_deep at 4b36edabc: "The Company's competitors include: Arvex Co, Fennic Co and Delvo Co for
components; Moskel Co, Kestrin Co and Ridvane Co for distribution." gave all six members ONE id
(s1:82-167:colon_list), so members of different lists shared an id. The separator path already split at ";".
"""
from kgspin_core.execution._list_unit import LIST_UNIT_COLON, find_list_units_without_cue


def _spans(text, names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names]


def test_two_runs_after_a_colon_are_two_lists():
    t = ("The Company's competitors include: Arvex Co, Fennic Co and Delvo Co for components; "
         "Moskel Co, Kestrin Co and Ridvane Co for distribution.")
    units = find_list_units_without_cue(t, _spans(t, ["Arvex Co", "Fennic Co", "Delvo Co", "Moskel Co",
                                                      "Kestrin Co", "Ridvane Co"]), ["and", "or"])
    assert [(u.kind, [m[2] for m in u.members]) for u in units] == [
        (LIST_UNIT_COLON, ["Arvex Co", "Fennic Co", "Delvo Co"]),
        (LIST_UNIT_COLON, ["Moskel Co", "Kestrin Co", "Ridvane Co"])]


def test_a_colon_list_of_single_items_split_by_semicolons_stays_one_list():
    t = "Our segments: Alpha Co; Beta Co; Gamma Co."
    units = find_list_units_without_cue(t, _spans(t, ["Alpha Co", "Beta Co", "Gamma Co"]), ["and", "or"])
    assert [[m[2] for m in u.members] for u in units] == [["Alpha Co", "Beta Co", "Gamma Co"]]
