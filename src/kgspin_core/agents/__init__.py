"""Evolution layer agents for kgspin-core.

The Evolution Layer contains agents that run during "compilation time" to
produce versioned extraction artifacts. These agents use an LLM backend
(via the ``ModelBackend`` protocol) for semantic understanding but produce
deterministic outputs (fingerprints, rules, etc.) that require no LLM at
extraction runtime.

Agents:
- OntologyDiscoveryAgent: Discovers new entity/relationship types from corpus

``PatternCompilerAgent`` is gone with
``pattern_compiler.py``. It compiled ``PatternDefinition`` objects into an
the v0.2.x compiled bundle dataclass. That format, its type, and
``kgspin compile`` are all deleted this sprint; the v6.3 artifact core reads is
compiled by kgspin-blueprint's own ``scripts/v63/compile_v63.py``, which never
touched this module. ``OntologyDiscoveryAgent`` is unaffected: it proposes
types from a corpus and constructs no bundle.

``HModuleAgent`` is gone. It
was reached only from the legacy extractor path (``extractors.discovery_deep``
was its one caller in core); the v6.3 flow engine detects entities through
``flow.spine_bindings:detect_entities`` and never constructed it.
"""

#: ``OntologyDiscoveryAgent`` and its module were
#: imported on every run and called nowhere; deleted. The package keeps its backends and call-site overrides.
__all__: list = []
