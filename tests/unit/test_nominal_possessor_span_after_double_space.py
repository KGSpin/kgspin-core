"""A possessor written with two spaces between its words is placed at its first word, not one character late."""
from kgspin_core.execution import _nominal_seating as ns


def test_the_possessor_span_starts_at_its_first_word():
    text = "Fees were paid in connection with Globex  Corp’s acquisition of Initech."
    trigger = (text.index("acquisition"), text.index("acquisition") + len("acquisition"))
    initech = (text.index("Initech"), text.index("Initech") + 7, "Initech")
    seats = ns.nominal_seats(
        text, trigger, [initech], agent_fits=lambda o: o != "Initech", patient_fits=lambda o: True,
        same=lambda a, b: a == b, function_words=frozenset({"of", "the"}), agent_markers=frozenset({"by"}),
        resolve=lambda surface: "Globex Corp" if surface == "Globex Corp" else None,
        empty_agent_on_of_patient=True)
    assert seats is not None and seats.possessor is not None
    start, end, obj = seats.possessor
    assert obj == "Globex Corp"
    assert text[start:end] == "Globex  Corp"
