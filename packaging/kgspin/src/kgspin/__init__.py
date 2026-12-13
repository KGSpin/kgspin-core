"""kgspin: the installable entry point to KGSpin.

``pip install kgspin`` installs the engine (kgspin-core, with kgspin-interface and kgspin-errors) and a bundled
example. ``kgspin-quickstart --allow-model-download`` runs one extraction on it; see ``kgspin.quickstart``.
The engine's own command is ``kgspin`` (from kgspin-core).
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("kgspin")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0+unknown"
