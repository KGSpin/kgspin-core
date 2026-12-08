"""
Discovery Tool - Structural triple extraction using spaCy dependency parsing.

Extracts (Subject, VerbPhrase, Object) triples from sentences by analyzing
dependency parse trees. This is the "Discovery Head" that captures relationships
the fingerprint keyhole misses.

The key insight: instead of embedding a full noisy sentence and comparing to
fingerprints, we extract the structural action and embed ONLY the verb phrase.
"Globex finalized the merger with Medirion" -> verb_phrase = "finalized the merger with"
This clean verb phrase matches the `acquired` fingerprint much better than the
full sentence would.

All extraction logic is purely structural (dependency labels, POS tags).
No domain-specific word lists or hardcoded relationship types.
"""

from typing import Any, Dict, List, Optional
import warnings
import logging

logger = logging.getLogger(__name__)


class DiscoveredTriple:
    """A structural (Subject, VerbPhrase, Object) triple from dependency parsing."""

    __slots__ = (
        "subject_text", "verb_phrase", "object_text",
        "subject_root_idx", "object_root_idx", "sentence_text",
    )

    def __init__(
        self,
        subject_text: str,
        verb_phrase: str,
        object_text: str,
        subject_root_idx: int,
        object_root_idx: int,
        sentence_text: str,
    ):
        self.subject_text = subject_text
        self.verb_phrase = verb_phrase
        self.object_text = object_text
        self.subject_root_idx = subject_root_idx
        self.object_root_idx = object_root_idx
        self.sentence_text = sentence_text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject_text,
            "verb_phrase": self.verb_phrase,
            "object": self.object_text,
            "sentence": self.sentence_text,
        }

    def __repr__(self) -> str:
        return (
            f"DiscoveredTriple({self.subject_text!r}, "
            f"{self.verb_phrase!r}, {self.object_text!r})"
        )


class DiscoveryTool:
    """
    Structural triple extraction tool using spaCy dependency parsing.

    The spaCy pipeline is the run's declared ``syntax`` model:
    reached through
    :func:`kgspin_core.utils.nlp.get_nlp_full`, which the pinned loader serves.
    The tool names no model and caches no pipeline of its own — a document of
    another genre (another language) may bind another syntax model.

    Extraction strategy:
    1. Parse sentence with spaCy dependency parser
    2. Find main verb(s) in the dependency tree
    3. Walk nsubj/agent edges to find subjects
    4. Walk dobj/pobj/attr edges to find objects
    5. Reconstruct verb phrase from verb + particles + prep complements
    6. Return (subject_span, verb_phrase, object_span) triples
    """

    def __init__(self):
        self._spacy_available: Optional[bool] = None

    def _check_spacy_available(self) -> bool:
        if self._spacy_available is None:
            try:
                import spacy  # noqa: F401
                self._spacy_available = True
            except ImportError:
                self._spacy_available = False
                warnings.warn("spaCy is not installed. Install with: pip install spacy")
        return self._spacy_available

    @property
    def is_available(self) -> bool:
        """Check if spaCy and the declared syntax model are available."""
        if not self._check_spacy_available():
            return False
        try:
            self._load_model()
            return True
        except OSError:
            return False

    def _load_model(self):
        if not self._check_spacy_available():
            raise ImportError("spaCy not installed. pip install spacy")
        # the run's declared syntax model (one pinned load, cached by the loader). A
        # declared-model refusal is not an OSError and propagates (Tenet 1).
        from ..utils.nlp import get_nlp_full
        try:
            return get_nlp_full()
        except OSError as exc:
            raise OSError(f"the declared syntax model could not be read: {exc}") from exc

    def extract_triples(self, sentence: str) -> List[DiscoveredTriple]:
        """
        Extract (Subject, VerbPhrase, Object) triples from a sentence.

        Returns all triples found. A single sentence may yield 0-N triples
        depending on its syntactic complexity.
        """
        if not sentence or not sentence.strip():
            return []

        nlp = self._load_model()
        doc = nlp(sentence)
        triples = []

        for sent in doc.sents:
            for token in sent:
                if token.pos_ != "VERB":
                    continue

                is_passive = any(c.dep_ == "nsubjpass" for c in token.children)
                subjects = self._find_subjects(token, is_passive)
                objects_with_prep = self._find_objects(token, is_passive)
                base_verb_phrase = self._build_verb_phrase(token)

                if not base_verb_phrase.strip():
                    continue

                for subj in subjects:
                    for obj_span, prep_text in objects_with_prep:
                        # Skip self-references
                        if subj.text.lower().strip() == obj_span.text.lower().strip():
                            continue
                        # Build verb phrase: base + prep (if object came via prep)
                        if prep_text:
                            verb_phrase = f"{base_verb_phrase} {prep_text}"
                        else:
                            verb_phrase = base_verb_phrase
                        triples.append(DiscoveredTriple(
                            subject_text=subj.text,
                            verb_phrase=verb_phrase,
                            object_text=obj_span.text,
                            subject_root_idx=subj.root.i,
                            object_root_idx=obj_span.root.i,
                            sentence_text=sentence,
                        ))

        return triples

    def _find_subjects(self, verb_token, is_passive: bool = False) -> list:
        """Find semantic subject spans for a verb token.

        In passive voice ("Medirion was acquired by Globex"):
          - agent→pobj (Globex) is the semantic subject
        In active voice ("Globex acquired Medirion"):
          - nsubj (Globex) is the subject
        """
        subjects = []
        for child in verb_token.children:
            if is_passive:
                # Passive: semantic subject comes from agent edge
                if child.dep_ == "agent":
                    for grandchild in child.children:
                        if grandchild.dep_ == "pobj":
                            span = self._get_noun_phrase_span(grandchild)
                            if span is not None:
                                subjects.append(span)
            else:
                # Active: semantic subject is nsubj
                if child.dep_ == "nsubj":
                    span = self._get_noun_phrase_span(child)
                    if span is not None:
                        subjects.append(span)
        return subjects

    def _find_objects(self, verb_token, is_passive: bool = False) -> list:
        """Find semantic object spans for a verb token.

        In passive voice ("Medirion was acquired by Globex"):
          - nsubjpass (Medirion) is the semantic object
        In active voice ("Globex acquired Medirion"):
          - dobj/pobj (Medirion) is the object

        Returns list of (span, prep_text_or_None) tuples. The prep_text
        is included so we can build per-object verb phrases like
        "competes with" vs "operates in".
        """
        objects = []
        for child in verb_token.children:
            if is_passive and child.dep_ == "nsubjpass":
                # Passive: nsubjpass is the semantic object
                span = self._get_noun_phrase_span(child)
                if span is not None:
                    objects.append((span, None))
            elif child.dep_ in ("dobj", "attr", "oprd"):
                span = self._get_noun_phrase_span(child)
                if span is not None:
                    objects.append((span, None))
            elif child.dep_ == "prep" and not (is_passive and child.dep_ == "agent"):
                prep_text = child.text
                for grandchild in child.children:
                    if grandchild.dep_ == "pobj":
                        span = self._get_noun_phrase_span(grandchild)
                        if span is not None:
                            objects.append((span, prep_text))
        return objects

    def _get_noun_phrase_span(self, token):
        """Get the full noun phrase span containing a token."""
        from ..execution.spacy_utils import get_noun_phrase_span
        return get_noun_phrase_span(token)

    def _build_verb_phrase(self, verb_token) -> str:
        """
        Reconstruct the base verb phrase (without prepositions).

        Purely structural — uses dependency labels only, no domain word lists.
        Includes: auxiliary verbs + the verb + particles.
        Prepositions are added per-object in the caller (since different
        objects may come via different preps).
        """
        parts = []

        # Include auxiliary verbs (was, has been, etc.)
        for child in verb_token.children:
            if child.dep_ == "auxpass" and child.i < verb_token.i:
                parts.append(child.text)
            elif child.dep_ == "aux" and child.i < verb_token.i:
                parts.append(child.text)

        # The verb itself
        parts.append(verb_token.text)

        # Include particles (phrasal verbs: "took over", "stepped down")
        for child in verb_token.children:
            if child.dep_ == "prt":
                parts.append(child.text)

        return " ".join(parts)

    def batch_extract_triples(
        self, sentences: List[str],
    ) -> List[List[DiscoveredTriple]]:
        """Extract triples from multiple sentences efficiently using nlp.pipe()."""
        nlp = self._load_model()
        results = []

        # Filter empty sentences
        valid = [(i, s) for i, s in enumerate(sentences) if s and s.strip()]
        if not valid:
            return [[] for _ in sentences]

        # Initialize results with empty lists
        results = [[] for _ in sentences]

        # Batch process with nlp.pipe
        indices, texts = zip(*valid) if valid else ([], [])
        docs = list(nlp.pipe(texts))

        for idx, doc in zip(indices, docs):
            sentence = sentences[idx]
            triples = []
            for sent in doc.sents:
                for token in sent:
                    if token.pos_ != "VERB":
                        continue
                    is_passive = any(c.dep_ == "nsubjpass" for c in token.children)
                    subjects = self._find_subjects(token, is_passive)
                    objects_with_prep = self._find_objects(token, is_passive)
                    base_verb_phrase = self._build_verb_phrase(token)
                    if not base_verb_phrase.strip():
                        continue
                    for subj in subjects:
                        for obj_span, prep_text in objects_with_prep:
                            if subj.text.lower().strip() == obj_span.text.lower().strip():
                                continue
                            if prep_text:
                                verb_phrase = f"{base_verb_phrase} {prep_text}"
                            else:
                                verb_phrase = base_verb_phrase
                            triples.append(DiscoveredTriple(
                                subject_text=subj.text,
                                verb_phrase=verb_phrase,
                                object_text=obj_span.text,
                                subject_root_idx=subj.root.i,
                                object_root_idx=obj_span.root.i,
                                sentence_text=sentence,
                            ))
            results[idx] = triples

        return results


# Singleton instance
_discovery_tool: Optional[DiscoveryTool] = None


def get_discovery_tool() -> DiscoveryTool:
    """Get or create the singleton DiscoveryTool (it names no model)."""
    global _discovery_tool
    if _discovery_tool is None:
        _discovery_tool = DiscoveryTool()
    return _discovery_tool


def extract_triples(sentence: str) -> List[Dict[str, Any]]:
    """
    Extract structural triples from a sentence.

    Main tool function callable by agents.

    Args:
        sentence: Text to extract triples from.

    Returns:
        List of dicts with keys: subject, verb_phrase, object, sentence.
    """
    tool = get_discovery_tool()
    triples = tool.extract_triples(sentence)
    return [t.to_dict() for t in triples]
