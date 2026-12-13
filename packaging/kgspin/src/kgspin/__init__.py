"""kgspin: the installable entry point to KGSpin.

``pip install kgspin`` installs the engine (kgspin-core, with kgspin-interface and kgspin-errors), kgspin-blueprint
and a bundled example; ``pip install "kgspin[loom]"`` adds kgspin-loom. ``kgspin-quickstart --allow-model-download`` runs one extraction on it; see ``kgspin.quickstart``.
The engine's own command is ``kgspin`` (from kgspin-core).
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("kgspin")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0+unknown"
