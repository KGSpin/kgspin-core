"""Item 0.5 — the machine-wide extraction semaphore.

Fake slow extracts (subprocesses that take a slot and sleep) against a private
slot directory: never more than KGSPIN_EXTRACT_MAX_CONCURRENT hold a slot at
once, a waiter blocks with a logged wait instead of failing, and a killed holder
frees its slot. No model is loaded.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

FAKE = r"""
import sys, time, os
from kgspin_core.tools.extract_slots import acquire_extract_slot
fh = acquire_extract_slot(sys.argv[1], poll_s=0.05)
print(f"START {time.monotonic():.4f}", flush=True)
time.sleep(float(sys.argv[2]))
print(f"END {time.monotonic():.4f}", flush=True)
"""


def _spawn(tmp_path, label, secs, limit):
    env = {**os.environ, "KGSPIN_EXTRACT_SLOT_DIR": str(tmp_path),
           "KGSPIN_EXTRACT_MAX_CONCURRENT": str(limit)}
    return subprocess.Popen([sys.executable, "-c", FAKE, label, str(secs)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _intervals(procs):
    out = []
    for p in procs:
        stdout, stderr = p.communicate(timeout=60)
        assert p.returncode == 0, stderr
        t = dict(line.split() for line in stdout.split("\n") if line.strip())
        out.append((float(t["START"]), float(t["END"]), stderr))
    return out


def test_never_more_than_the_limit_run_at_once(tmp_path):
    procs = [_spawn(tmp_path, f"fake{i}", 0.6, 2) for i in range(5)]
    spans = _intervals(procs)
    for s, _e, _ in spans:
        assert sum(1 for a, b, _x in spans if a <= s < b) <= 2
    # the three that could not start at once WAITED and said so, none failed
    assert sum(1 for *_x, err in spans if "busy" in err) >= 3


def test_a_killed_holder_frees_its_slot(tmp_path):
    holder = _spawn(tmp_path, "holder", 30, 1)
    time.sleep(1.0)
    waiter = _spawn(tmp_path, "waiter", 0.1, 1)
    time.sleep(0.5)
    assert waiter.poll() is None                  # blocked behind the holder
    holder.kill()
    holder.wait()
    out, err = waiter.communicate(timeout=30)
    assert waiter.returncode == 0 and "START" in out and "acquired after waiting" in err
