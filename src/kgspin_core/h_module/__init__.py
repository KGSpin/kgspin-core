"""H-Module: System 2 - Slow, deliberate context resolution.

``HModuleResolver`` / ``SimpleHModuleResolver`` /
``GlobalContextResolver`` were built nowhere in core or the fleet and are deleted; the version constant stays.
"""

from ._constants import H_MODULE_VERSION

__all__ = ["H_MODULE_VERSION"]
