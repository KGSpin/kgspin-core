"""Every test file in the repository is collected by a job in ``.github/workflows/ci.yml`` that fails when it fails.

What the scan reads in ``ci.yml``:

- each ``pytest`` command in a step's ``run`` script (``pytest``, ``python -m pytest``, or a path ending in
  ``/pytest``), with continuation lines joined and the script split into commands at ``&&``, ``||``, ``;`` and ``|``;
- the paths the command names and its ``--ignore`` paths, read from the folder it runs in: the step's
  ``working-directory``, else the job's, else the workflow's ``defaults.run.working-directory``, else the workspace.
  That folder is placed on the folder the job checks this repository out to (its ``actions/checkout`` step with no
  ``repository``, at that step's ``path``). A command that names no path collects the ``testpaths`` of
  ``pyproject.toml`` when it runs at the repository's root, else the folder it runs in.

A command collects nothing, so its files are reported as not collected, when:

- its job or its step has ``if: false`` (written ``false``, ``"false"`` or ``${{ false }}``) or
  ``continue-on-error: true``;
- it narrows what runs: ``-k``, ``-m``, ``--deselect``, ``--ignore-glob``, ``--collect-only`` or ``--co``, or a
  node id (``file.py::test``) in place of a path;
- it is followed by ``|| true`` (or ``|| :`` or ``|| exit 0``), so a failure does not fail the step;
- the scan cannot place it: its job does not check this repository out, it follows a ``cd`` or ``pushd`` in the same
  script, its line has an unclosed quote, or its folder or a path it names holds a ``${{ }}`` expression, a shell
  variable or a glob.

What the scan cannot tell: an ``if:`` other than a literal false (for example ``github.event_name == 'push'``) is
read as running, and a ``continue-on-error`` other than a literal true as not set; a ``||`` followed by any other
command is read as keeping the failure; tests left out by other means (``addopts``, a ``-p`` plugin, a ``conftest.py``
hook, a test that skips itself) are not seen, and a skipped test counts as collected; workflows other than ``ci.yml``
are not read.

A test file that no job runs is a test that can break unnoticed, so the list must be empty: add the file's folder
to a job, or move the file under a folder a job runs.
"""
from __future__ import annotations

import posixpath
import shlex
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
#: pytest options that take their value as the next argument (so the value is not read as a path)
_VALUED = {"-p", "-c", "-o", "-W", "--rootdir", "--junitxml", "--junit-xml", "--basetemp", "--confcutdir",
           "--maxfail", "--tb", "--durations", "--log-level", "--import-mode", "--cov", "--cov-report"}
#: options that narrow which collected tests run, or stop before running any; the value form ``--opt=value`` and,
#: for the short ones, ``-kvalue`` are matched too
_NARROWING_SHORT = ("-k", "-m")
_NARROWING_LONG = ("--deselect", "--ignore-glob", "--collect-only", "--co")
#: right-hand sides of ``||`` that throw the command's failure away
_FAILURE_DISCARDED = (["true"], [":"], ["exit", "0"])
_OPERATORS = {"&&", "||", ";", "|", "&"}
#: folders a repository walk skips: virtual environments, build output, version control, caches
_SKIP_DIRS = {"build", "dist", "node_modules", "__pycache__"}


@dataclass
class PytestCommand:
    """One pytest command: the repository paths it collects and ignores, or why it collects nothing."""
    paths: list[str] = field(default_factory=list)
    ignores: list[str] = field(default_factory=list)
    not_collected: str = ""     # empty when the command counts


def _literal_false(value) -> bool:
    return value is False or (isinstance(value, str) and value.replace(" ", "") in ("false", "${{false}}"))


def _literal_true(value) -> bool:
    return value is True or (isinstance(value, str) and value.replace(" ", "") in ("true", "${{true}}"))


def _unresolvable(text: str) -> bool:
    return any(mark in text for mark in ("${{", "$", "*", "?", "["))


def _repo_checkout_path(job: dict) -> str | None:
    """The workspace-relative folder this job checks the repository out to, or None when it does not."""
    for step in job.get("steps") or ():
        uses = str(step.get("uses") or "")
        if uses.startswith("actions/checkout@") and not (step.get("with") or {}).get("repository"):
            return posixpath.normpath(str((step.get("with") or {}).get("path") or "."))
    return None


def _is_pytest(word: str) -> bool:
    return word in ("pytest", "py.test") or word.endswith("/pytest")


def _segments(script: str) -> list[tuple[list[str], str]]:
    """``(words, operator after it)`` for each simple command of a run script, comments dropped."""
    out = []
    for line in script.replace("\\\n", " ").splitlines():
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = "#"
        words: list[str] = []
        redirect_target = False
        try:
            tokens = list(lexer)
        except ValueError:     # an unclosed quote: the line cannot be read, so a pytest on it cannot count
            out.append((["<unreadable>"] + (["pytest"] if "pytest" in line else []), ""))
            continue
        for token in tokens:
            if token in _OPERATORS:
                out.append((words, token))
                words = []
            elif set(token) <= set("<>&"):
                # a redirection (``> out.txt``, ``2>&1``): neither it, its file descriptor nor its target is a path
                if words and words[-1].isdigit():
                    words.pop()
                redirect_target = True
            elif redirect_target:
                redirect_target = False
            else:
                words.append(token)
        out.append((words, ""))
    return [(w, op) for w, op in out if w]


def _narrowing(arg: str) -> bool:
    if any(arg == o or arg.startswith(o + "=") for o in _NARROWING_LONG):
        return True
    return any(arg == o or (arg.startswith(o) and not arg.startswith("--")) for o in _NARROWING_SHORT)


def _read_command(args: list[str], cwd: str, root: str, testpaths: list[str]) -> PytestCommand:
    """Paths and ignores of one pytest command, as repository-relative paths (``cwd`` and ``root`` are
    workspace-relative)."""
    cmd = PytestCommand()

    def in_repo(path: str) -> str | None:
        full = posixpath.normpath(posixpath.join(cwd, path))
        if root == ".":
            return None if full == ".." or full.startswith("../") else full
        if full == root:
            return "."
        return full[len(root) + 1:] if full.startswith(root + "/") else None

    raw_paths, raw_ignores, i = [], [], 0
    while i < len(args):
        a = args[i]
        if _narrowing(a):
            cmd.not_collected = f"it narrows what runs ({a.split('=', 1)[0]})"
            return cmd
        if a.startswith("--ignore="):
            raw_ignores.append(a.split("=", 1)[1])
        elif a == "--ignore" and i + 1 < len(args):
            i += 1
            raw_ignores.append(args[i])
        elif a in _VALUED:
            i += 1
        elif not a.startswith("-"):
            if "::" in a:
                cmd.not_collected = f"it names a node id ({a}), which runs part of a file"
                return cmd
            raw_paths.append(a)
        i += 1
    for raw in raw_paths + raw_ignores:
        if _unresolvable(raw):
            cmd.not_collected = f"a path it names cannot be resolved ({raw})"
            return cmd
    if not raw_paths and in_repo(".") == ".":
        cmd.paths = [posixpath.normpath(p) for p in testpaths]
    else:
        cmd.paths = [p for p in (in_repo(x) for x in raw_paths or ["."]) if p is not None]
    cmd.ignores = [p for p in (in_repo(x) for x in raw_ignores) if p is not None]
    if not cmd.paths:
        cmd.not_collected = "the paths it names are outside this repository's checkout"
    return cmd


def pytest_commands(workflow: dict) -> list[PytestCommand]:
    """Every pytest command in the workflow, with the repository paths it collects or the reason it collects none."""
    testpaths = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"][
        "ini_options"].get("testpaths", [])
    wf_dir = ((workflow.get("defaults") or {}).get("run") or {}).get("working-directory")
    commands = []
    for job in (workflow.get("jobs") or {}).values():
        job_dir = ((job.get("defaults") or {}).get("run") or {}).get("working-directory") or wf_dir
        root = _repo_checkout_path(job)
        for step in job.get("steps") or ():
            run = step.get("run")
            if not isinstance(run, str):
                continue
            cwd = str(step.get("working-directory") or job_dir or ".")
            skipped = ""
            if _literal_false(job.get("if")) or _literal_false(step.get("if")):
                skipped = "its job or step has if: false"
            elif _literal_true(job.get("continue-on-error")) or _literal_true(step.get("continue-on-error")):
                skipped = "its job or step has continue-on-error: true"
            elif root is None:
                skipped = "its job does not check this repository out"
            elif _unresolvable(cwd):
                skipped = f"its working-directory cannot be resolved ({cwd})"
            moved = False
            segments = _segments(run)
            for n, (words, op) in enumerate(segments):
                if words[0] in ("cd", "pushd", "popd"):
                    moved = True
                    continue
                at = next((k for k, w in enumerate(words) if _is_pytest(w)), None)
                if at is None:
                    continue
                if skipped:
                    commands.append(PytestCommand(not_collected=skipped))
                    continue
                if words[0] == "<unreadable>":
                    commands.append(PytestCommand(not_collected="its line cannot be read (an unclosed quote)"))
                    continue
                if moved:
                    commands.append(PytestCommand(not_collected="it runs after a cd in the same script"))
                    continue
                if op == "||" and n + 1 < len(segments) and segments[n + 1][0] in _FAILURE_DISCARDED:
                    commands.append(PytestCommand(not_collected="its failure is discarded (|| true)"))
                    continue
                commands.append(_read_command(words[at + 1:], posixpath.normpath(cwd), root, testpaths))
    return commands


def _under(path: Path, top: str) -> bool:
    top_path = (REPO / top).resolve()
    return path == top_path or top_path in path.parents


def _test_files() -> list[Path]:
    found = []
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO)
        if any(part.startswith(".") or part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts[:-1]):
            continue
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            found.append(path.resolve())
    return sorted(found)


def uncollected(workflow: dict) -> list[str]:
    counted = [c for c in pytest_commands(workflow) if not c.not_collected]
    return [str(f.relative_to(REPO)) for f in _test_files()
            if not any(any(_under(f, p) for p in c.paths) and not any(_under(f, x) for x in c.ignores)
                       for c in counted)]


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_every_test_file_is_collected_by_a_ci_job():
    missing = uncollected(_workflow())
    assert not missing, (
        f"{len(missing)} test file(s) are run by no job in .github/workflows/ci.yml that fails on them; add their "
        f"folder to a pytest command there: " + ", ".join(missing))


def test_every_path_a_ci_pytest_command_names_exists():
    for command in pytest_commands(_workflow()):
        for p in command.paths + command.ignores:
            assert (REPO / p).exists(), f"ci.yml runs pytest on {p!r}, which is not in the repository"


# ── the reader itself, on small workflows ──────────────────────────────────────────────────────────────────────────

_CHECKOUT = {"uses": "actions/checkout@0000000000000000000000000000000000000000", "with": {"path": "core"}}


def _job(*steps, **job):
    return {"jobs": {"a": {"steps": [_CHECKOUT, *steps], **job}}}


def _read(*steps, **job):
    return [(c.paths, c.ignores, c.not_collected) for c in pytest_commands(_job(*steps, **job))]


def _reason(*steps, **job):
    [(_, _, reason)] = _read(*steps, **job)
    return reason


def test_the_reader_honours_paths_and_ignores():
    assert _read({"working-directory": "core",
                  "run": ".venv/bin/python -m pytest tests --ignore=tests/unit --ignore tests/install -q -rs"},
                 {"run": "echo no tests here"},
                 {"working-directory": "core", "run": "python -m pytest tests/unit \\\n  -q"}) == [
        (["tests"], ["tests/unit", "tests/install"], ""), (["tests/unit"], [], "")]


def test_the_reader_honours_the_working_directory():
    # from the workspace, the repository's tests are under core/
    assert _read({"run": "pytest core/tests/unit -q"}) == [(["tests/unit"], [], "")]
    # a job default, and a step that runs in another checkout
    assert _read({"run": "pytest tests/unit"}, defaults={"run": {"working-directory": "core"}}) == [
        (["tests/unit"], [], "")]
    assert _reason({"working-directory": "other", "run": "pytest tests"}) == \
        "the paths it names are outside this repository's checkout"
    # no path: testpaths at the repository root, the folder itself elsewhere
    assert _read({"working-directory": "core", "run": "pytest -q"}) == [(["tests"], [], "")]
    assert _read({"working-directory": "core/tests/unit", "run": "pytest -q"}) == [(["tests/unit"], [], "")]


def test_a_job_or_step_with_if_false_collects_nothing():
    run = {"working-directory": "core", "run": "pytest tests"}
    for value in (False, "false", "${{ false }}"):
        assert _reason({**run, "if": value}) == "its job or step has if: false"
        assert _reason(run, **{"if": value}) == "its job or step has if: false"
    # any other condition is read as running
    assert _reason({**run, "if": "github.event_name == 'push'"}) == ""


def test_a_job_or_step_that_continues_on_error_collects_nothing():
    run = {"working-directory": "core", "run": "pytest tests"}
    assert _reason({**run, "continue-on-error": True}) == "its job or step has continue-on-error: true"
    assert _reason(run, **{"continue-on-error": True}) == "its job or step has continue-on-error: true"
    assert _reason({**run, "continue-on-error": False}) == ""


def test_a_command_that_narrows_what_runs_collects_nothing():
    for option in ("-k 'a or b'", "-kfast", "-m slow", "--deselect tests/unit/test_x.py::test_y",
                   "--ignore-glob=*_slow.py", "--collect-only", "--co"):
        reason = _reason({"working-directory": "core", "run": f"pytest tests {option} -q"})
        assert reason.startswith("it narrows what runs"), option
    assert _reason({"working-directory": "core", "run": "pytest tests/unit/test_x.py::test_y"}).startswith(
        "it names a node id")
    # -m before pytest is python's, not pytest's
    assert _reason({"working-directory": "core", "run": "python -m pytest tests"}) == ""


def test_a_command_whose_failure_is_discarded_collects_nothing():
    for tail in ("|| true", "|| :", "|| exit 0", "||true"):
        assert _reason({"working-directory": "core", "run": f"pytest tests {tail}"}) == \
            "its failure is discarded (|| true)", tail
    # a redirection and a pipe keep the command (GitHub's bash runs with pipefail)
    assert _read({"working-directory": "core", "run": "pytest tests/unit 2>&1 | tee out.txt"}) == [
        (["tests/unit"], [], "")]
    assert _read({"working-directory": "core", "run": "pytest tests/unit > out.txt"}) == [(["tests/unit"], [], "")]
    # a || that still fails keeps the command; && and a later command do too
    assert _reason({"working-directory": "core", "run": "pytest tests || exit 1"}) == ""
    assert _read({"working-directory": "core", "run": "pytest tests/unit && pytest tests/architecture"}) == [
        (["tests/unit"], [], ""), (["tests/architecture"], [], "")]


def test_a_command_the_reader_cannot_place_collects_nothing():
    assert _reason({"working-directory": "core", "run": "cd tests\npytest unit"}) == \
        "it runs after a cd in the same script"
    assert _reason({"working-directory": "${{ matrix.dir }}", "run": "pytest tests"}).startswith(
        "its working-directory cannot be resolved")
    assert _reason({"working-directory": "core", "run": "pytest $TESTS"}).startswith("a path it names cannot")
    assert _reason({"working-directory": "core", "run": "pytest tests/*/"}).startswith("a path it names cannot")
    assert _reason({"working-directory": "core", "run": "pytest tests -k 'unclosed"}) == \
        "its line cannot be read (an unclosed quote)"
    no_checkout = {"jobs": {"a": {"steps": [{"run": "pytest tests"}]}}}
    assert [c.not_collected for c in pytest_commands(no_checkout)] == ["its job does not check this repository out"]


def test_every_ci_pytest_command_counts():
    """Each pytest command ci.yml runs today counts: none is skipped, narrowed or allowed to fail."""
    commands = pytest_commands(_workflow())
    assert commands and [c.not_collected for c in commands if c.not_collected] == []
