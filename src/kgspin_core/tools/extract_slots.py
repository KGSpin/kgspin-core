"""THE MACHINE-WIDE EXTRACT-SLOT POOL — core's implementation of the file contract
``docs/architecture/contracts/extract-slot-pool.md`` (contract 1.0.0).

Each ``scripts/spec/run_v63_extract.py`` process loads the NER models (~3.3 GB), so the
machine-memory rule caps the machine at ``RULE_MAX`` = 2 real extracts at once.
There is ONE pool, shared by every process on the machine that runs extracts, described by a
file contract that core owns. This module implements it independently — it imports
nothing from any other implementation — and
``tests/tools/test_extract_slot_pool_contract_bug551.py`` proves it interoperates with
another implementation on one fixture directory.

The contract, in short (the document is authoritative):

* directory ``KGSPIN_EXTRACT_SLOT_DIR``, default ``~/.cache/kgspin-extract-slots``. This folder
  does NOT follow the data root (``kgspin_core.data_root``): the pool limits extracts across the whole
  machine, so every process must see the same folder whatever data root it was given;
* cap ``KGSPIN_EXTRACT_MAX_CONCURRENT``, default 2, clamped to ``RULE_MAX``;
* slots ``slot-<i>.lock`` (i = 0 … cap-1), held by an exclusive ``fcntl.flock`` for the
  life of the extract — the kernel releases it however the holder ends; the holder writes
  one line ``pid= since= lane= priority= start= t=`` into it;
* a fair queue under ``queue/``: tickets ``t-<seq:012d>.json``, the counter ``queue/seq``,
  the mutex ``queue.lock`` (flock); served highest ``priority`` first, then FIFO by ``seq``;
  the waiter at rank k takes a slot only while ≥ k+1 are free, and drops its ticket in the
  same mutex hold; a ticket whose process is gone (pid dead or pid reused — start time
  differs) is reaped by whoever looks next;
* lane ``KGSPIN_EXTRACT_SLOT_LANE`` (a label, shown by ``--status``), priority
  ``KGSPIN_EXTRACT_SLOT_PRIORITY`` (int, higher first), long-wait warning
  ``KGSPIN_EXTRACT_SLOT_WARN_S`` (default 600 s, one JSON line on stderr per period).

COVERED CHILDREN. With one pool, a parent extract runner holds a slot and then launches
``run_v63_extract.py``, which asks again: two parents doing that would hold both slots in the
parents and wait forever in the children. So a process whose ANCESTOR (pid + start time)
is the recorded holder of a held slot is already covered and takes no second slot
(``acquire_extract_slot`` returns ``None`` and says so).

``python -m kgspin_core.tools.extract_slots --status [--json]`` prints the holders and the
queue, read-only (no lock taken, nothing written or reaped) — the same pool every other
implementation's ``--status`` shows.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import fcntl
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Callable, Iterator, Optional

__all__ = [
    "CONTRACT_VERSION", "RULE_MAX", "DEFAULT_MAX_CONCURRENT", "DEFAULT_SLOT_DIR",
    "slot_dir", "max_concurrent", "acquire_extract_slot", "release_extract_slot",
    "extract_slot", "covering_holder", "status", "main",
]

CONTRACT_VERSION = "1.0.0"
#: the machine's ceiling; raising it is a policy decision, not a config change
RULE_MAX = 2
DEFAULT_MAX_CONCURRENT = RULE_MAX
DEFAULT_SLOT_DIR = Path("~/.cache/kgspin-extract-slots")

ENV_DIR = "KGSPIN_EXTRACT_SLOT_DIR"
ENV_MAX = "KGSPIN_EXTRACT_MAX_CONCURRENT"
ENV_LANE = "KGSPIN_EXTRACT_SLOT_LANE"
ENV_PRIORITY = "KGSPIN_EXTRACT_SLOT_PRIORITY"
ENV_WARN_S = "KGSPIN_EXTRACT_SLOT_WARN_S"

WARN_AFTER_S = 600.0
_POLL_S = 0.1
_LOG_EVERY_S = 60.0
#: two readings of one process's start time agree within this (seconds)
_START_TOL = 0.01
#: how far up the process tree a covering holder is looked for
_ANCESTOR_DEPTH = 8


# ── configuration ─────────────────────────────────────────────────────────────

def _dir_path() -> Path:
    return Path(os.environ.get(ENV_DIR) or DEFAULT_SLOT_DIR.expanduser())


def _make_missing_dirs(path: Path) -> None:
    """``mkdir -p`` where every folder this call creates is 0700 whatever the umask; folders that already exist are
    left as they are (a pool folder someone set up to share stays shared)."""
    missing = []
    p = path
    while not p.exists():
        missing.append(p)
        if p.parent == p:
            break
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            continue
        os.chmod(d, 0o700)


def slot_dir() -> Path:
    """The pool directory (created owner-only when missing)."""
    d = _dir_path()
    _make_missing_dirs(d)
    return d


def max_concurrent() -> int:
    raw = os.environ.get(ENV_MAX, "").strip()
    try:
        n = int(raw) if raw else DEFAULT_MAX_CONCURRENT
    except ValueError:
        n = DEFAULT_MAX_CONCURRENT
    if n > RULE_MAX:
        print(f"[extract-slot] {ENV_MAX}={n} clamped to {RULE_MAX} "
              f"(machine-memory rule)", file=sys.stderr)
    return max(1, min(n, RULE_MAX))


def _env_priority() -> int:
    raw = os.environ.get(ENV_PRIORITY, "").strip()
    try:
        return int(raw) if raw else 0
    except ValueError:
        print(f"[extract-slot] {ENV_PRIORITY}={raw!r} is not an int; priority 0", file=sys.stderr)
        return 0


def _warn_after() -> float:
    raw = os.environ.get(ENV_WARN_S, "").strip()
    try:
        return float(raw) if raw else WARN_AFTER_S
    except ValueError:
        return WARN_AFTER_S


def _lane(lane: Optional[str], label: str = "") -> str:
    name = lane or os.environ.get(ENV_LANE) or label or Path(sys.argv[0] or "python").name
    return "_".join(str(name).split()) or "_"          # one token: the holder line is space-separated


# ── process identity: pid AND start time (a recycled pid is not the same process) ──

class _Timeval(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_int32)]


def _kinfo_proc(pid: int) -> Optional[bytes]:
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    mib = (ctypes.c_int * 4)(1, 14, 1, pid)            # CTL_KERN, KERN_PROC, KERN_PROC_PID, pid
    buf = ctypes.create_string_buffer(1024)
    size = ctypes.c_size_t(ctypes.sizeof(buf))
    if libc.sysctl(mib, 4, buf, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        raise OSError(ctypes.get_errno(), "sysctl(KERN_PROC_PID) failed")
    return buf.raw[:size.value] if size.value else None


def _proc_start(pid: int) -> Optional[float]:
    """Start time of `pid` on the platform clock, or None when there is no such process.
    The contract fixes the source per platform (macOS: ``kinfo_proc.p_starttime``; Linux:
    ``/proc/<pid>/stat`` field 22 / CLK_TCK) so every implementation reads the same number."""
    if sys.platform == "darwin":
        raw = _kinfo_proc(pid)
        if raw is None:
            return None
        tv = _Timeval.from_buffer_copy(raw[:ctypes.sizeof(_Timeval)])
        return tv.tv_sec + tv.tv_usec / 1e6
    stat = Path(f"/proc/{pid}/stat")
    if Path("/proc/self/stat").exists():
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            return None
        return int(fields[19]) / os.sysconf("SC_CLK_TCK")
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10)
    except OSError:                                     # no `ps` on this system
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return time.mktime(time.strptime(out.stdout.strip(), "%a %b %d %H:%M:%S %Y"))


def _alive(pid: int, start) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    now = _proc_start(pid)
    if now is None:
        return False
    if start in (None, "None", ""):
        return True
    return abs(now - float(start)) <= _START_TOL


def _my_start() -> Optional[float]:
    return _proc_start(os.getpid())


def _parent_of(pid: int) -> Optional[int]:
    if Path("/proc/self/stat").exists():                # Linux: field 4 of /proc/<pid>/stat, no `ps` needed
        try:
            return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return None
    try:
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10)
    except OSError:                                     # no `ps` on this system
        return None
    raw = out.stdout.strip()
    return int(raw) if out.returncode == 0 and raw.isdigit() else None


# ── slot files ────────────────────────────────────────────────────────────────

def _slot_locked(path: Path) -> Optional[bool]:
    """Does anyone hold an flock on `path`? Probed without taking it; None = cannot tell."""
    if not path.exists():
        return False
    if sys.platform == "darwin":                        # F_GETLK sees flock() locks on macOS
        fd = os.open(path, os.O_RDONLY)
        try:
            fmt = "qqihh"
            res = fcntl.fcntl(fd, fcntl.F_GETLK, struct.pack(fmt, 0, 0, 0, fcntl.F_WRLCK, 0))
            return struct.unpack(fmt, res)[3] != fcntl.F_UNLCK
        finally:
            os.close(fd)
    try:
        locks = Path("/proc/locks").read_text()
    except FileNotFoundError:
        return None
    ino = os.stat(path).st_ino
    return any(len(p) > 5 and p[1] == "FLOCK" and p[5].endswith(f":{ino}")
               for p in (ln.split() for ln in locks.splitlines()))


def _parse_holder(text: str) -> dict:
    return {k: v for k, _, v in (tok.partition("=") for tok in text.split()) if v}


def _holder_line(lane: str, priority: int) -> str:
    return (f"pid={os.getpid()} since={time.strftime('%Y-%m-%dT%H:%M:%S')} lane={lane} "
            f"priority={priority} start={_my_start()} t={time.time():.3f}\n")


def _held_slots(d: Path, n: int) -> list[dict]:
    rows = []
    for i in range(n):
        p = d / f"slot-{i}.lock"
        if _slot_locked(p):
            rows.append({"slot": i, **_parse_holder(p.read_text())})
    return rows


def covering_holder(d: Optional[Path] = None) -> Optional[dict]:
    """The held slot whose recorded holder is this process or one of its ancestors (pid AND
    start time), or None. Such a process is already counted against the cap."""
    d = d or _dir_path()
    if not d.exists():
        return None
    held = {}
    for row in _held_slots(d, max_concurrent()):
        if str(row.get("pid", "")).isdigit():
            held[int(row["pid"])] = row
    if not held:
        return None
    pid: Optional[int] = os.getpid()
    for _ in range(_ANCESTOR_DEPTH):
        if pid is None or pid <= 1:
            return None
        row = held.get(pid)
        if row is not None and _alive(pid, row.get("start")):
            return row
        pid = _parent_of(pid)
    return None


# ── the queue ─────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _mutex(d: Path) -> Iterator[None]:
    with open(d / "queue.lock", "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".tmp-{path.name}-{os.getpid()}-{threading.get_ident()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _next_seq(q: Path) -> int:
    """Under the mutex: the next arrival number, never below a ticket already on disk."""
    try:
        n = int((q / "seq").read_text().strip() or 0)
    except FileNotFoundError:
        n = 0
    on_disk = [int(m[2:14]) for m in os.listdir(q) if m.startswith("t-") and m[2:14].isdigit()]
    n = max([n, *on_disk]) + 1
    _atomic_write(q / "seq", str(n))
    return n


def _tickets(q: Path) -> list[dict]:
    try:
        names = sorted(m for m in os.listdir(q) if m.startswith("t-") and m.endswith(".json"))
    except FileNotFoundError:
        return []
    out = []
    for m in names:
        p = q / m
        try:
            raw = p.read_text()
        except FileNotFoundError:
            continue
        try:
            rec = json.loads(raw)
            int(rec["pid"]), int(rec["seq"])
        except (ValueError, KeyError, TypeError) as e:
            out.append({"corrupt": f"{type(e).__name__}: {e}", "path": str(p)})
            continue
        rec["path"] = str(p)
        out.append(rec)
    return out


def _service_key(t: dict) -> tuple:
    return (-int(t.get("priority", 0)), int(t["seq"]))


def _unlink(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _live_queue(q: Path) -> list[dict]:
    """Under the mutex: the queue in service order, every dead or corrupt ticket reaped."""
    live = []
    for t in _tickets(q):
        if "corrupt" in t:
            print(json.dumps({"event": "extract_slot.reaped_corrupt_ticket", **t}), file=sys.stderr)
            _unlink(t["path"])
        elif not _alive(int(t["pid"]), t.get("start")):
            _unlink(t["path"])
        else:
            live.append(t)
    return sorted(live, key=_service_key)


def _take_free(d: Path, n: int, need: int):
    """Under the mutex, for the waiter at rank need-1: take a slot only while ≥ `need` are free."""
    grabbed = []
    for i in range(n):
        fh = open(d / f"slot-{i}.lock", "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            continue
        grabbed.append((fh, i))
    keep = grabbed.pop() if len(grabbed) >= need else None
    for fh, _ in grabbed:                               # the slots of the waiters ahead, handed back
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()
    return keep


def acquire_extract_slot(label: str = "", *, lane: Optional[str] = None,
                         priority: Optional[int] = None,
                         log: Optional[Callable[[str], None]] = None,
                         poll_s: float = _POLL_S,
                         warn_after_s: Optional[float] = None) -> Optional[IO[str]]:
    """Wait for this process's turn in the pool and a free slot; return the open, locked
    slot file (keep it referenced for the life of the extract — closing it, or the process
    ending, releases the slot). Waits (logged), never fails.

    Returns ``None`` when an ancestor of this process already holds a slot (it is covered)."""
    say = log or (lambda m: print(m, file=sys.stderr, flush=True))
    d = slot_dir()
    cover = covering_holder(d)
    if cover is not None:
        say(f"[extract-slot] {label}: covered by slot {cover['slot']} held by ancestor "
            f"pid={cover.get('pid')} lane={cover.get('lane', '?')} — no second slot taken")
        return None
    n = max_concurrent()
    lane = _lane(lane, label)
    priority = _env_priority() if priority is None else int(priority)
    warn_s = _warn_after() if warn_after_s is None else float(warn_after_s)
    q = d / "queue"
    _make_missing_dirs(q)
    t0 = time.time()
    with _mutex(d):
        seq = _next_seq(q)
        ticket = q / f"t-{seq:012d}.json"
        rec = {"seq": seq, "pid": os.getpid(), "start": _my_start(), "lane": lane,
               "priority": priority, "since": t0, "thread": threading.get_ident()}
        _atomic_write(ticket, json.dumps(rec))
    got = None
    last_said: Optional[float] = None
    next_warn = t0 + warn_s
    try:
        while got is None:
            with _mutex(d):
                if not ticket.exists():                 # deleted by hand: re-file, same seq
                    _atomic_write(ticket, json.dumps(rec))
                live = _live_queue(q)
                rank = next((k for k, t in enumerate(live) if t["path"] == str(ticket)), None)
                if rank is not None and rank < n:
                    got = _take_free(d, n, rank + 1)
                    if got is not None:
                        _unlink(str(ticket))            # leave the queue in the same mutex hold
            if got is not None:
                break
            now = time.time()
            if last_said is None or now - last_said >= _LOG_EVERY_S:
                say(f"[extract-slot] {label}: all {n} extraction slot(s) under {d} are busy "
                    f"or queued ahead (lane={lane} priority={priority} rank={rank} of {len(live)}); "
                    f"waiting {now - t0:.0f}s so far")
                last_said = now
            if now >= next_warn:
                print(json.dumps({"event": "extract_slot.long_wait", "pid": os.getpid(),
                                  "lane": lane, "priority": priority,
                                  "waited_s": round(now - t0, 1), "rank": rank,
                                  "queue_len": len(live), "slot_dir": str(d)}),
                      file=sys.stderr, flush=True)
                next_warn = now + warn_s
            time.sleep(poll_s)
    except BaseException:
        if got is None:
            _unlink(str(ticket))
        else:
            release_extract_slot(got[0])
        raise
    fh, slot = got
    fh.seek(0)
    fh.truncate()
    fh.write(_holder_line(lane, priority))
    fh.flush()
    if last_said is not None:
        say(f"[extract-slot] {label}: slot {slot} of {n} acquired after waiting {time.time() - t0:.0f}s")
    return fh


def release_extract_slot(fh: Optional[IO[str]]) -> None:
    """Clear the holder record and release the slot (a no-op for a covered ``None``)."""
    if fh is None or fh.closed:
        return
    fh.seek(0)
    fh.truncate()
    fh.flush()
    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    fh.close()


@contextlib.contextmanager
def extract_slot(label: str = "", **kwargs) -> Iterator[Optional[IO[str]]]:
    fh = acquire_extract_slot(label, **kwargs)
    try:
        yield fh
    finally:
        release_extract_slot(fh)


# ── --status (read-only) ──────────────────────────────────────────────────────

def _gather(d: Path) -> dict:
    n = max_concurrent()
    now = time.time()
    slots = []
    for i in range(n):
        p = d / f"slot-{i}.lock"
        held = _slot_locked(p)
        row: dict = {"slot": i, "held": held}
        rec = _parse_holder(p.read_text()) if held is not False and p.exists() else {}
        if rec:
            row.update(pid=int(rec["pid"]) if rec.get("pid", "").isdigit() else rec.get("pid"),
                       lane=rec.get("lane", "(older module)"), since=rec.get("since"))
            if "t" in rec:
                row["held_s"] = round(now - float(rec["t"]), 1)
        slots.append(row)
    tickets = _tickets(d / "queue")
    queue = []
    for t in sorted((t for t in tickets if "corrupt" not in t), key=_service_key):
        queue.append({"pid": int(t["pid"]), "lane": t.get("lane"),
                      "priority": int(t.get("priority", 0)), "seq": int(t["seq"]),
                      "since": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t["since"])),
                      "waited_s": round(now - float(t["since"]), 1),
                      "alive": _alive(int(t["pid"]), t.get("start"))})
    waits = [w["waited_s"] for w in queue if w["alive"]]
    return {"slot_dir": str(d), "cap": n, "rule_max": RULE_MAX, "contract": CONTRACT_VERSION,
            "slots": slots, "queue": queue, "max_wait_s": max(waits) if waits else 0.0,
            "warn_after_s": _warn_after(),
            "corrupt_tickets": [t["path"] for t in tickets if "corrupt" in t]}


def status(timeout_s: float = 10.0) -> dict:
    """The holders and the queue, read-only. Raises TimeoutError past `timeout_s`."""
    d = _dir_path()
    box: dict = {}

    def work() -> None:
        try:
            box["ok"] = _gather(d)
        # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
        except BaseException as e:                      # handed to the caller
            box["err"] = e

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        raise TimeoutError(f"extract-slot status did not complete in {timeout_s}s ({d})")
    if "err" in box:
        raise box["err"]
    return box["ok"]


def _render(s: dict) -> str:
    out = [f"extract slots @ {s['slot_dir']}   cap={s['cap']} (RULE_MAX {s['rule_max']})", "HOLDERS"]
    for r in s["slots"]:
        if r["held"] is False:
            out.append(f"  slot-{r['slot']}  free")
            continue
        state = "held" if r["held"] else "held? (no lock probe on this platform)"
        held_s = f" ({r['held_s']}s)" if "held_s" in r else ""
        out.append(f"  slot-{r['slot']}  {state}  pid={r.get('pid', '?')}  lane={r.get('lane', '?')}"
                   f"  since {r.get('since', '?')}{held_s}")
    live = [w for w in s["queue"] if w["alive"]]
    out.append(f"QUEUE ({len(live)} waiting; max wait {s['max_wait_s']}s)")
    for k, w in enumerate(s["queue"], 1):
        flag = "" if w["alive"] else "  DEAD (reaped by the next waiter)"
        if w["alive"] and w["waited_s"] >= s["warn_after_s"]:
            flag = f"  WARNING waited > {s['warn_after_s']:.0f}s"
        out.append(f"  #{k}  pid={w['pid']}  lane={w['lane']}  priority={w['priority']}"
                   f"  waiting since {w['since']} ({w['waited_s']}s){flag}")
    for p in s["corrupt_tickets"]:
        out.append(f"  CORRUPT ticket {p} (reaped by the next waiter)")
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m kgspin_core.tools.extract_slots --status [--json] [--timeout S]``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["--status"]:
        print("usage: python -m kgspin_core.tools.extract_slots --status [--json] [--timeout S]",
              file=sys.stderr)
        return 2
    timeout = float(args[args.index("--timeout") + 1]) if "--timeout" in args else 10.0
    try:
        s = status(timeout)
    except TimeoutError as e:
        print(f"[extract-slot] {e}", file=sys.stderr)
        return 3
    print(json.dumps(s, indent=1) if "--json" in args else _render(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
