"""
Shared spaCy pipeline views for the kgspin-core extraction pipeline.

Resource Efficiency: a tokenizer view that skips the tagger,
parser, lemmatizer and NER per call. Both
views are served by ONE pinned load of the run's declared ``syntax`` model
(:mod:`kgspin_core.execution.ner_models`); there is no module singleton and no
model name here.

- get_nlp_full():      Full pipeline for DiscoveryTool dep parsing
                        (tagger + parser + lemmatizer + NER)
- get_nlp_tokenizer(): Tokenizer-only for GLiNER/GLiREL token alignment
                        (disable tagger/parser/lemmatizer/NER — ~4-10x faster)

Anti-Pattern Guard: These singletons are READ-ONLY. Do not add Doc.set_ext()
or other global state modifiers — spaCy Language objects are not thread-safe
when custom extensions are mutated.
"""

import logging

logger = logging.getLogger(__name__)

# VP guardrail: callers should pre-split text before passing to
# get_nlp_full(). If text exceeds this threshold, the caller should use
# split_sentences() + nlp.pipe() instead of nlp(full_text).
MAX_SAFE_NLP_CHARS = 50_000


def get_nlp_full():
    """The full pipeline (tokenizer + tagger + parser + lemmatizer + NER) of the
    run's declared ``syntax`` model.

    There is no model name here and no
    default. The model is the one the artifact's ``ner_models`` declares in the
    ``syntax`` role for this document's genre, loaded once, pinned and verified
    by :mod:`kgspin_core.execution.ner_models`.

    Raises:
        NerModelRefusal: no declared set is bound (``missing_block``), or the
            declared model is not installed / does not match its pin. Not an
            ``OSError``, so the parse guards do not absorb it.
    """
    from kgspin_core.execution.ner_models import VIEW_FULL, syntax_pipeline

    return syntax_pipeline(VIEW_FULL)


def get_nlp_tokenizer():
    """The tokenizer view of the SAME pinned ``syntax`` load ('s
    lightweight view: tagger/parser/lemmatizer/NER skipped per call), used by
    GLiNER/GLiREL for token alignment. Not a second load by name."""
    from kgspin_core.execution.ner_models import VIEW_TOKENIZER, syntax_pipeline

    return syntax_pipeline(VIEW_TOKENIZER)
