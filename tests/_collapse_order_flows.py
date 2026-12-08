"""ADR-106 Amendment 4 — the vendored v6.3 flows in the COLLAPSE ORDER (see ``tests._fixture_flows.collapse_order_text``).

``served_fixture_dir()`` serves every deterministic vendored flow in the collapse order; this module names that
directory for a reader who looks for the order by name."""
from __future__ import annotations

from pathlib import Path

from tests._fixture_flows import collapse_order_text, served_fixture_dir

__all__ = ["collapse_order_dir", "collapse_order_text"]


def collapse_order_dir() -> Path:
    return served_fixture_dir()
