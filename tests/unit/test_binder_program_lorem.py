"""The binder program (``python -m kgspin_core.master_binding``) on its lorem fixtures.

- ``compose_service_mapping`` over the staged lorem snapshot equals ``expected-service-lorem.json``;
- without ``--growth``, stdout equals ``expected-output-lorem.json`` (recorded before master growth existed)
  in every field but ``binder_fingerprint``, which names the program format and ``growth=off``;
- exit codes 0 / 1 / 2, and the stderr JSON line for one refusal of each kind;
- unknown keys are refused by name: in the declaration (a left-over ``growth`` block included) and at every
  level of the service mapping.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from kgspin_core.binder_program import (
    PROGRAM_FORMAT,
    SERVICE_FILE,
    compose_service_mapping,
)
from kgspin_core.master_binding import MalformedMasterBindingService, MasterBindingService
from tests.unit._growth_lorem import (
    ARTIFACT,
    FIXTURES,
    GROWTH,
    SNAPSHOT,
    program_argv,
    run_program,
)

EXTRACT = FIXTURES / "extract-document-lorem.json"
BASE_ARGV = ["--extract-json", str(EXTRACT), "--snapshot", str(SNAPSHOT), "--artifact", str(ARTIFACT)]


def _error(err: bytes) -> dict:
    return json.loads(err.decode().strip().splitlines()[-1])


def test_compose_service_mapping_is_the_recorded_service():
    mapping, sid = compose_service_mapping(SNAPSHOT)
    assert sid == SNAPSHOT.name
    assert mapping == json.loads((FIXTURES / "expected-service-lorem.json").read_text())


def test_no_growth_output_is_the_recorded_bytes_but_the_fingerprint():
    code, out, err = run_program(BASE_ARGV)
    assert code == 0, err
    assert out.endswith(b"\n") and out.count(b"\n") == 1
    got = json.loads(out)
    want = json.loads((FIXTURES / "expected-output-lorem.json").read_text())
    fingerprint = got.pop("binder_fingerprint")
    want.pop("binder_fingerprint")
    assert got == want
    assert fingerprint.startswith(PROGRAM_FORMAT + ";")
    assert fingerprint.endswith(";growth=off;settings=none")
    assert "growth" not in got
    assert all("growth_decision" not in r for r in got["bindings"].values())


def test_no_growth_output_is_canonical_and_repeatable():
    first = run_program(BASE_ARGV)
    assert first == run_program(BASE_ARGV)
    data = json.loads(first[1])
    assert first[1] == (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                        + "\n").encode()


def test_usage_error_exits_2():
    assert run_program(["--snapshot", str(SNAPSHOT)])[0] == 2
    assert run_program(BASE_ARGV + ["--growth-settings", "x.json"])[0] == 2


@pytest.mark.parametrize("change, error", [
    (lambda tmp: ["--extract-json", str(tmp / "missing.json")], "extract_refused"),
    (lambda tmp: ["--snapshot", str(tmp)], "snapshot_refused"),
    (lambda _tmp: ["--undirected", "makes"], "artifact_refused"),
])
def test_refusals_exit_1_with_a_named_stderr_line(tmp_path, change, error):
    argv = list(BASE_ARGV)
    extra = change(tmp_path)
    if extra[0] in argv:
        argv[argv.index(extra[0]) + 1] = extra[1]
    else:
        argv += extra
    code, out, err = run_program(argv)
    assert (code, out) == (1, b"")
    line = _error(err)
    assert line["error"] == error and line["exit"] == 1 and line["message"]


@pytest.mark.parametrize("case, error", [
    ("r1-unknown-key-input", "growth_refused"),
    ("r1-unknown-key-settings", "settings_refused"),
    ("r3-genre-missing", "genre_missing"),
])
def test_growth_refusals_are_named(case, error):
    code, out, err = run_program(program_argv(GROWTH / case))
    assert (code, out) == (1, b"")
    assert _error(err)["error"] == error


def _staged_copy(tmp_path: Path) -> Path:
    target = tmp_path / "lorem" / SNAPSHOT.name
    shutil.copytree(SNAPSHOT, target)
    return target


@pytest.mark.parametrize("key", ["growth", "comment"])
def test_declaration_unknown_key_is_refused(tmp_path, key):
    staged = _staged_copy(tmp_path)
    decl = json.loads((staged / SERVICE_FILE).read_text())
    decl[key] = {"mode": "grow"}
    (staged / SERVICE_FILE).write_text(json.dumps(decl))
    meta = json.loads((staged / "snapshot.json").read_text())
    meta.pop("binding_service")
    (staged / "snapshot.json").write_text(json.dumps(meta))
    argv = list(BASE_ARGV)
    argv[argv.index("--snapshot") + 1] = str(staged)
    code, _out, err = run_program(argv)
    line = _error(err)
    assert code == 1 and line["error"] == "snapshot_refused" and repr(key) in line["message"]


SERVICE = json.loads((FIXTURES / "expected-service-lorem.json").read_text())


@pytest.mark.parametrize("path", [
    (),
    ("versions",),
    ("policy",),
    ("policy", "suffix_tiers"),
    ("coverage",),
    ("coverage", "hierarchy", 0),
    ("coverage", "types", "ORG"),
    ("coverage", "types", "ORG", "out_of_coverage", 0),
    ("coverage", "types", "ORG", "identity_attributes", 0),
    ("key_shapes",),
    ("key_shapes", "identity_kinds", "aa"),
])
def test_service_mapping_unknown_key_is_refused_at_every_level(path):
    data = copy.deepcopy(SERVICE)
    node = data
    for step in path:
        node = node[step]
    node["unread_setting"] = 1
    with pytest.raises(MalformedMasterBindingService, match="unread_setting"):
        MasterBindingService.from_mapping(data, compiled=json.loads(ARTIFACT.read_text()))


def test_the_recorded_service_has_no_unknown_key():
    MasterBindingService.from_mapping(SERVICE, compiled=json.loads(ARTIFACT.read_text()))
