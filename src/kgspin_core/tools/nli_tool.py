"""
NLI Tool - Natural Language Inference verification using CrossEncoder.

Wraps sentence-transformers CrossEncoder for entailment checking.
Used as the optional "Oracle" (Filter C) in the Cleaning Sieve.

The model is lazy-loaded on first use, offline first (``model_loading.load_offline_first``): a model cached at its
revision loads with no network call, a miss is a named error. One tool per (model, revision): two callers asking for
two models in one process each score with their own.
No domain-specific logic — hypothesis templates are passed by the caller.
"""

from typing import Dict, List, Optional, Tuple
import logging
import threading

from kgspin_core.surface.parser_facts import as_read

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"
#: The hub commit the default model is loaded at. It applies to the default model only: another model is loaded at
#: the revision its caller names (none = the hub's latest).
DEFAULT_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
#: ``revision`` not given: the default model's pinned commit for the default model, none for any other
_UNSET = object()

# Label indices for the CrossEncoder NLI model
_LABEL_MAPPING = {0: "contradiction", 1: "entailment", 2: "neutral"}


def _revision_for(model_name: str, revision: object) -> Optional[str]:
    if revision is _UNSET:
        return DEFAULT_REVISION if model_name == DEFAULT_MODEL else None
    return None if revision is None else str(revision)


class NLITool:
    """
    CrossEncoder-based NLI verification tool.

    Lazy-loads the model on first call. Provides:
    - Raw entailment scoring (premise, hypothesis) -> label scores
    - Relationship verification with configurable hypothesis templates
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, revision: object = _UNSET):
        self.model_name = model_name
        self.revision: Optional[str] = _revision_for(model_name, revision)
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for NLI. "
                    "Install with: pip install sentence-transformers"
                )
            from kgspin_core.tools.model_loading import assert_no_remote_code, load_offline_first, offline_now

            def _load():
                # cached: read the cache only; never build a model that brings its own code
                assert_no_remote_code(self.model_name, self.revision)
                return CrossEncoder(self.model_name, revision=self.revision, local_files_only=offline_now())

            logger.info("Loading NLI model: %s@%s", self.model_name, self.revision or "latest")
            self._model = load_offline_first(self.model_name, _load, kind="nli", revision=self.revision)
        return self._model

    @property
    def is_loaded(self) -> bool:
        """Check if the model is currently loaded (without triggering a load)."""
        return self._model is not None

    def check_entailment(
        self, premise: str, hypothesis: str,
    ) -> Dict[str, float]:
        """
        Score entailment between premise and hypothesis.

        Args:
            premise: The evidence sentence.
            hypothesis: The claim to verify.

        Returns:
            Dict with keys "entailment", "contradiction", "neutral"
            and float scores (approximately sum to 1.0).
        """
        model = self._load_model()
        scores = model.predict([(as_read(premise), as_read(hypothesis))])[0]

        # Softmax to get probabilities
        import numpy as np
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / exp_scores.sum()

        return {
            _LABEL_MAPPING[i]: float(probs[i])
            for i in range(len(probs))
        }

    def verify_relationship(
        self,
        evidence: str,
        rel_type: str,
        subject: str,
        obj: str,
        hypothesis_template: Optional[str] = None,
    ) -> Tuple[bool, float, str]:
        """
        Verify a relationship claim against evidence.

        Args:
            evidence: The source sentence (premise).
            rel_type: Relationship type name (for logging only).
            subject: Subject entity text.
            obj: Object entity text.
            hypothesis_template: Template string with {subject} and {object}
                placeholders. Passed from the caller (bundle/demo layer).
                If None, uses a generic fallback template.

        Returns:
            (is_valid, confidence, label) tuple where:
            - is_valid: True if entailment is the top label
            - confidence: The entailment probability
            - label: The top-scoring label name
        """
        if hypothesis_template:
            hypothesis = hypothesis_template.format(
                subject=subject, object=obj,
            )
        else:
            # Generic fallback — intentionally vague, not domain-specific
            hypothesis = f"{subject} {rel_type.replace('_', ' ')} {obj}."

        scores = self.check_entailment(evidence, hypothesis)

        top_label = max(scores, key=scores.get)
        entailment_score = scores.get("entailment", 0.0)
        is_valid = top_label == "entailment"

        logger.debug(
            "NLI verify [%s]: %s -[%s]-> %s | %s (ent=%.3f)",
            "PASS" if is_valid else "FAIL",
            subject, rel_type, obj, top_label, entailment_score,
        )

        return is_valid, entailment_score, top_label

    def batch_check_entailment(
        self, pairs: List[Tuple[str, str]],
    ) -> List[Dict[str, float]]:
        """
        Batch entailment scoring for multiple (premise, hypothesis) pairs.

        Args:
            pairs: List of (premise, hypothesis) tuples.

        Returns:
            List of score dicts, one per pair.
        """
        if not pairs:
            return []

        model = self._load_model()
        all_scores = model.predict([(as_read(p), as_read(h)) for p, h in pairs])

        import numpy as np
        results = []
        for scores in all_scores:
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()
            results.append({
                _LABEL_MAPPING[i]: float(probs[i])
                for i in range(len(probs))
            })
        return results


#: One tool per (model, revision), shared by every caller that asks for it
_TOOLS: Dict[Tuple[str, Optional[str]], NLITool] = {}
_TOOLS_LOCK = threading.Lock()


def get_nli_tool(model_name: str = DEFAULT_MODEL, revision: object = _UNSET) -> NLITool:
    """The shared NLITool for ``model_name`` at ``revision`` (not given: :data:`DEFAULT_REVISION` for the default
    model, the hub's latest for any other; ``None``: the latest)."""
    key = (model_name, _revision_for(model_name, revision))
    with _TOOLS_LOCK:
        tool = _TOOLS.get(key)
        if tool is None:
            tool = _TOOLS[key] = NLITool(model_name=key[0], revision=key[1])
    return tool


def reset_nli_tools() -> None:
    """Forget every shared tool (tests)."""
    with _TOOLS_LOCK:
        _TOOLS.clear()


def check_entailment(premise: str, hypothesis: str) -> Dict[str, float]:
    """
    Check entailment between premise and hypothesis.

    Main tool function callable by agents.

    Returns:
        Dict with "entailment", "contradiction", "neutral" scores.
    """
    tool = get_nli_tool()
    return tool.check_entailment(premise, hypothesis)
