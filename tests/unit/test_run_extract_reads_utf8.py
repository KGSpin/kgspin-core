"""The runner reads its documents as UTF-8: a byte-order mark is no part of the text, and any other encoding is refused
by name before a model loads."""
from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "scripts/spec/run_extract.py"


def _texts(files):
    """The runner's own reading of its inputs, run alone (the lines that fill ``texts`` and ``unreadable``)."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and "utf-8-sig" in ast.unparse(n)
                and "unreadable" in ast.unparse(n))
    from types import SimpleNamespace as NS
    space = {"texts": {}, "unreadable": [], "args": NS(scenario_dir=None), "docs": [NS(path=f) for f in files]}
    exec(compile(ast.Module([loop], []), "run_extract", "exec"), space)
    return space["texts"], space["unreadable"]


def test_a_byte_order_mark_is_not_part_of_the_text(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"\xef\xbb\xbfOrvane Corp acquired Tellmark Inc.")
    assert _texts([f]) == ({f: "Orvane Corp acquired Tellmark Inc."}, [])


def test_a_file_in_another_encoding_is_named_and_not_read(tmp_path):
    good, bad = tmp_path / "a.txt", tmp_path / "b.txt"
    good.write_text("Caf\u00e9 Brisk Inc", encoding="utf-8")
    bad.write_bytes("Caf\u00e9 Brisk Inc".encode("cp1252"))
    texts, unreadable = _texts([good, bad])
    assert texts == {good: "Caf\u00e9 Brisk Inc"} and len(unreadable) == 1 and "b.txt" in unreadable[0]


def test_the_run_is_refused(tmp_path):
    import subprocess
    import sys
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "b.txt").write_bytes("Caf\u00e9 Brisk Inc".encode("cp1252"))
    got = subprocess.run([sys.executable, str(SOURCE), "--scenario-dir", str(tmp_path / "in"), "--no-protagonist",
                          "--native", str(tmp_path / "none.json"), "--flow", "discovery_rapid",
                          "--flow-dir", str(tmp_path), "--out", str(tmp_path / "out")], capture_output=True, text=True,
                         timeout=120, check=False)
    assert got.returncode == 2 and "b.txt" in got.stderr and "UTF-8" in got.stderr, got.stderr[-800:]
    assert not list(tmp_path.glob("out/*-output.json"))
