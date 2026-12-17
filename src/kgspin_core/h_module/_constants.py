"""H-Module version constant — separate module to avoid import cycles.

Wave-A (2026-04-22): consolidates the three hardcoded ``"v2.0.0"``
literals (two in the former H-Module agent, one in ``execution/h_module.py``)
onto one source. Lives here rather than in ``h_module/__init__.py`` so
modules that pull the constant don't drag in ``HModuleResolver`` /
``GlobalContextResolver`` — those have heavy transitive dependencies
that would cycle with ``execution/h_module.py``.
"""

from __future__ import annotations

H_MODULE_VERSION = "v2.0.0"
