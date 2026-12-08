"""
NLI Tool - Natural Language Inference verification using CrossEncoder.

Wraps sentence-transformers CrossEncoder for entailment checking.
Used as the optional "Oracle" (Filter C) in the Cleaning Sieve.

The model is lazy-loaded on first use (~200MB download).
No domain-specific logic — hypothesis templates are passed by the caller.
"""

from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"

# Label indices for the CrossEncoder NLI model
_LABEL_MAPPING = {0: "contradiction", 1: "entailment", 2: "neutral"}


class NLITool:
    """
    CrossEncoder-based NLI verification tool.

    Lazy-loads the model on first call. Provides:
    - Raw entailment scoring (premise, hypothesis) -> label scores
    - Relationship verification with configurable hypothesis templates
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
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
            logger.info("Loading NLI model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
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
        scores = model.predict([(premise, hypothesis)])[0]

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
        all_scores = model.predict(pairs)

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


# Singleton instance
_nli_tool: Optional[NLITool] = None


def get_nli_tool(model_name: str = DEFAULT_MODEL) -> NLITool:
    """Get or create the singleton NLITool."""
    global _nli_tool
    if _nli_tool is None:
        _nli_tool = NLITool(model_name=model_name)
    return _nli_tool


def check_entailment(premise: str, hypothesis: str) -> Dict[str, float]:
    """
    Check entailment between premise and hypothesis.

    Main tool function callable by agents.

    Returns:
        Dict with "entailment", "contradiction", "neutral" scores.
    """
    tool = get_nli_tool()
    return tool.check_entailment(premise, hypothesis)
