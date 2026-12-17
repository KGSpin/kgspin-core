"""Maintained in this repository; a change is made here by pull request, with the loader row it maps.

The compiled-artifact key -> YAML schema path table. It lives in ONE place:
``NativeBundle``'s loader
(``flow/native_bundle.py``) restructures a compiled artifact by these rows and
every read site sees the YAML names only. Each citation names the compiler function
that emits the key.
"""

COMPILER = "kgspin-blueprint scripts/compiler/compile.py"
COMPILER_PIN = "e746b54a"

#: (compiled key path, YAML schema path, how core names it, compiler citation)
COMPILED_TO_YAML = (
    ('ontology.effective_lists.<TYPE>', 'ontology.<SPACY_TYPE>.<DOMAIN_TYPE>', 'bundle.ontology[<TYPE>].{anchors,keywords,stoplist,negation,span_completion,confidence_floor,definition}', 'scripts/compiler/compile.py:compile_instance'),
    ('ontology.children_by_parent', 'ontology.<SPACY_TYPE>', 'bundle.ontology.children_by_parent (a derived view over the parent tier)', 'scripts/compiler/compile.py:compile_instance'),
    ('ontology.suppress', 'ontology.suppress', 'bundle.ontology.suppress', 'scripts/compiler/compile.py:compile_instance'),
    ('evidence_weights.<TYPE>', 'ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights', 'bundle.ontology[<TYPE>].evidence_weights', 'scripts/compiler/compile.py:compile_instance'),
    ('artifact', 'compile_provenance.artifact', 'bundle.compile_provenance.artifact', 'scripts/compiler/compile.py:compile_instance'),
    ('artifact_format', 'compile_provenance.artifact_format', 'bundle.compile_provenance.artifact_format', 'scripts/compiler/compile.py:compile_instance'),
    ('bundle_schema_version', 'compile_provenance.bundle_schema_version', 'bundle.compile_provenance.bundle_schema_version', 'scripts/compiler/compile.py:compile_instance'),
    ('evidence_weights_basis', 'compile_provenance.evidence_weights_basis', 'bundle.compile_provenance.evidence_weights_basis', 'scripts/compiler/compile.py:compile_instance'),
    ('compile_provenance', 'compile_provenance', 'bundle.compile_provenance.{source_digest,pack_digest,note}', 'scripts/compiler/compile.py:compile_instance'),
)
