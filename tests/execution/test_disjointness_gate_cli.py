"""CLI smoke tests for `kgspin validate-disjoint`.

Confirms exit-code contract (0 disjoint / 4 leak / 2 missing file) and
that text + json output render.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from kgspin_core.cli.constants import ExitCode
from kgspin_core.cli.main import main
from tests._adr110 import compiled_with_blocks


@pytest.fixture(autouse=True)
def _restore_environ(tmp_path):
    """Snapshot/restore os.environ around every test, and give ``main()`` its own config.

    ``main()`` runs the ADR-001 config bootstrap, which calls
    ``apply_settings_to_env`` and mutates process-global env vars. Without
    this guard those mutations leak into later tests (e.g. flipping the
    preprocessor-plugin registry from a test stub to a live admin fetch),
    so we keep these CLI tests hermetic.

    The bootstrap also reads ``./config.yaml`` (CWD-relative) and, when it is
    ABSENT, copies the template there and exits non-zero (ADR-001 §6). So the
    first of these tests to run in a checkout without that file failed and every
    later run passed — read as "order-dependent" (RCA-lite). The config is now the template,
    seeded in ``tmp_path`` and named by ``KGSPIN_CORE_CONFIG``: the result no
    longer depends on the checkout's state, and no test writes into the checkout.
    """
    from kgspin_core.config import CONFIG_PATH_ENV, resolve_template_path

    saved = os.environ.copy()
    config = tmp_path / "config.yaml"
    shutil.copy(resolve_template_path(), config)
    os.environ[CONFIG_PATH_ENV] = str(config)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "disjointness"
EVAL_SET = str(FIXTURES / "eval-entity-set.json")
LEAKY = str(FIXTURES / "leaky_bundle.yaml")
CLEAN = str(FIXTURES / "clean_bundle.yaml")
#: RE-PINNED (ADR-110 T12): the gate takes its legal forms from a COMPILED format-4 artifact (`--compiled-artifact`,
#: required); blueprint's contract fixture is one
_SAMPLE = Path(__file__).resolve().parents[1] / "fixtures" / "adr110" / "compiled-linguistic-packs-sample.json"
#: R12: the gate also reads the artifact's definite_determiners block; the blueprint contract fixture
#: does not carry it yet, so the CLI reads a copy with the block added from the committed pack source
_DIR = Path(tempfile.mkdtemp(prefix="kgspin-disjoint-cli-"))
(_DIR / "bundle.json").write_text(json.dumps(compiled_with_blocks(_SAMPLE, "definite_determiners")))
COMPILED = str(_DIR / "bundle.json")
CA = ["--compiled-artifact", COMPILED]


def test_cli_clean_exits_ok(capsys) -> None:
    rc = main(["validate-disjoint", CLEAN, EVAL_SET, *CA])
    assert rc == ExitCode.OK
    assert "PASS" in capsys.readouterr().out


def test_cli_leaky_exits_validation_error(capsys) -> None:
    rc = main(["validate-disjoint", LEAKY, EVAL_SET, *CA])
    assert rc == ExitCode.VALIDATION_ERROR
    err = capsys.readouterr().err
    assert "FAIL" in err
    assert "Apple Inc." in err  # an offender is named


def test_cli_missing_bundle_exits_input_not_found() -> None:
    rc = main(["validate-disjoint", "/no/such/bundle.yaml", EVAL_SET, *CA])
    assert rc == ExitCode.INPUT_NOT_FOUND


def test_cli_missing_eval_set_exits_input_not_found() -> None:
    rc = main(["validate-disjoint", CLEAN, "/no/such/eval.json", *CA])
    assert rc == ExitCode.INPUT_NOT_FOUND


def test_cli_json_format(capsys) -> None:
    rc = main(["validate-disjoint", LEAKY, EVAL_SET, *CA, "--format", "json"])
    assert rc == ExitCode.VALIDATION_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_disjoint"] is False
    assert len(payload["offenders"]) >= 1
    assert {"field_path", "field_class", "token", "matched_eval_entity",
            "eval_entity_type", "match_tier"} <= set(payload["offenders"][0])


# -- ADR-110 T12: the compiled artifact is required and every load refusal applies -------------------------------

def test_cli_without_a_compiled_artifact_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["validate-disjoint", CLEAN, EVAL_SET])
    assert exc.value.code == 2


def test_cli_missing_compiled_artifact_exits_input_not_found() -> None:
    rc = main(["validate-disjoint", CLEAN, EVAL_SET, "--compiled-artifact", "/no/such/bundle.json"])
    assert rc == ExitCode.INPUT_NOT_FOUND


def test_cli_an_old_shape_artifact_is_refused(tmp_path, caplog) -> None:
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"artifact_format": 3, "bundle_schema_version": "6.3.42",
                               "linguistic_pack": {"vocabulary": {}}}))
    with caplog.at_level("ERROR"):
        rc = main(["validate-disjoint", CLEAN, EVAL_SET, "--compiled-artifact", str(old)])
    assert rc == ExitCode.PARSE_ERROR
    assert "compiled artifact refused" in caplog.text and "linguistic_pack" in caplog.text
