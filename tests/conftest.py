"""Top-level conftest for kgspin-core tests.

Currently houses one fixture: a function-scoped autouse hook that resets
the fan-out diagnostic logger's env-cache between tests.

VP-Eng Phase-3 acceptance criterion:
the diagnostic logger caches `KGSPIN_FANOUT_DIAGNOSTIC` on first read; if
a test sets that env var, subsequent tests would see stale state. The
fixture below calls `reset_for_tests()` so each test starts with a fresh
cache regardless of prior env-var manipulation.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_fanout_diagnostic_logger():
    """Reset the diagnostic logger's env cache before every test."""
    try:
        from kgspin_core.execution._diagnostic_logger import reset_for_tests
    except Exception:
        # Logger module not importable from a given test path — skip silently.
        yield
        return
    reset_for_tests()
    yield
    reset_for_tests()


#: the data-root variables a command exports to its children, and the model-library cache variables it may set
_DATA_ROOT_ENV = ("KGSPIN_DATA_ROOT", "KGSPIN_NAMESPACE", "KGSPIN_DATA_ROOT_SOURCE",
                  "HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME", "FASTEMBED_CACHE_PATH")


@pytest.fixture(autouse=True)
def _hermetic_data_root():
    """Every test starts with no data root in the environment (a developer's own ``KGSPIN_DATA_ROOT`` must not
    steer a test), and whatever an in-process ``kgspin`` command exported is undone afterwards."""
    import os

    from kgspin_core import data_root

    saved = {k: os.environ.get(k) for k in _DATA_ROOT_ENV}
    for k in _DATA_ROOT_ENV[:3]:
        os.environ.pop(k, None)
    data_root.reset_cache()
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    data_root.reset_cache()
    data_root._set_by_kgspin.clear()


@pytest.fixture()
def no_library_cache_env(monkeypatch):
    """For a test that asserts where the model-library caches go when the user has chosen none: the developer's own
    model-library cache variables (``data_root.LIBRARY_CACHE_VARS``: ``HF_HOME``, ``SENTENCE_TRANSFORMERS_HOME``,
    ``TORCH_HOME``, ``FASTEMBED_CACHE_PATH``) are unset for that test only. Not autouse: a test that loads a real
    model still reads the cache the developer configured, and a test of a user-set variable sets its own."""
    from kgspin_core.data_root import LIBRARY_CACHE_VARS

    for k in LIBRARY_CACHE_VARS:
        monkeypatch.delenv(k, raising=False)


def _ambient_set():
    import sys
    from pathlib import Path

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from _ner_models_double import ambient_set

    return ambient_set()


@pytest.fixture(scope="session", autouse=True)
def _ambient_ner_models_session():
    """bind the tests' DECLARED en_core_web_sm
    set (``tests/_ner_models_double.py``) for the whole session — session scope, so
    module- and class-scoped fixtures that run a flow see it too. Production binds
    nothing ambient: a run's set comes from its artifact's ``ner_models`` block, and
    an artifact that declares one overrides this binding (the executor binds its own)."""
    from kgspin_core.execution.ner_models import _ACTIVE

    token = _ACTIVE.set(_ambient_set())
    yield
    _ACTIVE.reset(token)


@pytest.fixture(autouse=True)
def _ambient_ner_models(request):
    """``@pytest.mark.no_ambient_ner_models`` opts a test out: it sees what
    production sees with no declaration (nothing bound)."""
    if not request.node.get_closest_marker("no_ambient_ner_models"):
        yield
        return
    from kgspin_core.execution.ner_models import _ACTIVE

    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@pytest.fixture(scope="session", autouse=True)
def _ambient_pattern_blocks_session():
    """Held rows, set 3 · bind the round twowiki bundle's pattern blocks for the whole session, as
    the declared NER set above is bound: a test that calls a pattern reader (or a step function) directly, outside
    ``Executor.run``, reads the arm's ``proper_noun_patterns`` / ``all_capitals_patterns`` /
    ``non_terminal_period_patterns``. Production binds nothing ambient: a run binds its own artifact's pack
    (``flow.executor``), which overrides this one inside the run."""
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from kgspin_core.surface.patterns import _BOUND

    from tests._round import round_bundle
    from kgspin_core.flow.native_bundle import NativeBundle
    token = _BOUND.set(NativeBundle(round_bundle("twowiki")).lists)
    yield
    _BOUND.reset(token)


@pytest.fixture(autouse=True)
def _ambient_pattern_blocks(request):
    """``@pytest.mark.no_ambient_patterns`` opts a test out: it sees what production sees outside a run (nothing
    bound, so a pattern reader refuses by name)."""
    if not request.node.get_closest_marker("no_ambient_patterns"):
        yield
        return
    from kgspin_core.surface.patterns import _BOUND

    token = _BOUND.set(None)
    try:
        yield
    finally:
        _BOUND.reset(token)


@pytest.fixture(scope="session", autouse=True)
def _ambient_parser_facts_session():
    """Bind the English parser-facts TEST DOUBLE (``tests/_parser_facts_double.py``: the
    dependency labels, clause punctuation, clitics and word order core held as literals before c57) for the whole
    session, as the pattern blocks above are bound. Production binds nothing ambient: a run binds its own artifact's
    pack (``flow.executor``), which overrides this one inside the run."""
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from kgspin_core.surface.parser_facts import _BOUND

    from tests._parser_facts_double import english_facts
    token = _BOUND.set(english_facts())
    yield
    _BOUND.reset(token)


@pytest.fixture(autouse=True)
def _ambient_parser_facts(request):
    """``@pytest.mark.no_ambient_parser_facts`` opts a test out: nothing bound, so a parser-fact reader refuses."""
    if not request.node.get_closest_marker("no_ambient_parser_facts"):
        yield
        return
    from kgspin_core.surface.parser_facts import _BOUND

    token = _BOUND.set(None)
    try:
        yield
    finally:
        _BOUND.reset(token)


@pytest.fixture(autouse=True)
def _ambient_relation_model_backend(request, monkeypatch):
    """The suite never loads the real relation model (relex, a large download): its builder is replaced by one that
    raises, so the proposer ledgers "the relation model is unavailable" and proposes nothing, as a run with no model
    does. A test that wants proposals patches ``relation_model.BUILDERS["relex"]`` with a fake.
    ``@pytest.mark.real_relation_model_default`` opts a test out: it sees the production builder."""
    if request.node.get_closest_marker("real_relation_model_default"):
        yield
        return
    from kgspin_core.tools import relation_model

    def _not_loaded_in_tests(cfg, entity_labels):  # noqa: ARG001 — the registry's (cfg, labels) signature
        raise ImportError("the relation model is not loaded in the test suite (patch relation_model.BUILDERS)")

    monkeypatch.setattr(relation_model, "BUILDERS", {**relation_model.BUILDERS, "relex": _not_loaded_in_tests})
    yield


def pytest_addoption(parser):
    """``--record-binder-baselines``: re-record the binder program's growth case outputs
    (``tests/fixtures/binder_program/growth/<case>/``); see ``tests/wiring_check/README.md``."""
    parser.addoption("--record-binder-baselines", action="store_true", default=False,
                     help="re-record the binder growth case files instead of comparing them")
