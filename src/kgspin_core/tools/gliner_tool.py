"""
GLiNER Tool - Entity detection using GLiNER NER model.

GLiNER (Generalist Model for Named Entity Recognition) is a zero-shot NER
model that can detect arbitrary entity types without fine-tuning.

This tool wraps GLiNER as a callable function for agentic extraction.

The prior
``DEFAULT_LABELS = ["PERSON", "ORGANIZATION", "LOCATION", "DATE",
"MONEY", "PRODUCT"]`` constant was a Domain Leakage anti-pattern (sibling
to the GLiNERProducer domain-leakage fix). Bundles declaring domain-specific types (e.g.
``COMMERCIAL_OFFERING``, ``DRUG``, ``DISEASE``) had GLiNER silently
tagging entities with the generic fallback, and the rule layer dropped
them. Labels are now REQUIRED at the call site — callers derive them
from the bundle's entity-type vocabulary (the canonical
``_get_entity_types_from_bundle`` helper used by ``GLiNERProducer`` and
``_gliner_extract_entities``).
"""

from typing import Any, Dict, List, Optional
import os
import warnings
from pathlib import Path

#: The inference-substrate switch (PERF CELL). An
#: ENVIRONMENT declaration, deliberately: nothing in a flow file, the schema or
#: a bundle learns about backends. Absent = ``torch-cpu`` = the path every
#: measured number to date ran on, byte-identical (pinned by test).
BACKEND_ENV = "KGSPIN_INFERENCE_BACKEND"
BACKENDS = ("torch-cpu", "torch-mps", "onnx-int8")
ONNX_CACHE_ENV = "KGSPIN_ONNX_CACHE"


def inference_backend() -> str:
    """The declared substrate, validated. A typo fails loud, not silent-CPU."""
    value = (os.environ.get(BACKEND_ENV) or "").strip() or "torch-cpu"
    if value not in BACKENDS:
        raise ValueError(
            f"{BACKEND_ENV}={value!r} is not a declared backend; choose one of "
            f"{list(BACKENDS)}"
        )
    return value


def onnx_export_dir(model_name: str) -> Path:
    """The folder holding the ONNX export of ``model_name``.

    ``KGSPIN_ONNX_CACHE`` when set; else ``<data root>/shared/models/onnx`` (``kgspin_core.data_root``). An export
    made before the data root existed, at ``~/.cache/kgspin/onnx``, is still read until one exists at the new place;
    a new export is always written to the new place."""
    leaf = model_name.replace("/", "--")
    configured = os.environ.get(ONNX_CACHE_ENV)
    if configured:
        return Path(configured).expanduser() / leaf
    from kgspin_core.data_root import legacy_cache_root, legacy_read, shared_dir
    new = shared_dir("models") / "onnx" / leaf
    old = legacy_cache_root() / "onnx" / leaf
    marker = "model_quantized.onnx"
    if legacy_read(new / marker, old / marker) == old / marker:
        return old
    return new


class GLiNERTool:
    """
    Entity detection tool using GLiNER.

    GLiNER is loaded lazily on first use to avoid slow startup times.
    The model is cached for subsequent calls.

    Labels are NOT stored on the tool — the tool is a process-wide
    singleton (``get_gliner_tool``) whereas labels are bundle-scoped.
    Every ``detect_entities`` call MUST receive non-empty ``labels``.
    Construction
    with neither a bundle nor explicit labels at higher layers raises
    ``ValueError`` — no silent fallback.
    """

    def __init__(
        self,
        model_name: str = "urchade/gliner_medium-v2.1",
        device: Optional[str] = None,
    ):
        """
        Initialize GLiNER tool.

        Args:
            model_name: HuggingFace model name for GLiNER
            device: Device to run model on ("cpu", "cuda", etc.)
                   If None, automatically selects best available device.
        """
        self.model_name = model_name
        self.device = device
        self._model = None
        self._gliner_available = None
        #: Requested substrate (env) and what actually loaded. ``effective``
        #: is None until the model loads; a fallback is recorded here, never
        #: hidden.
        self.backend = inference_backend()
        self.effective_backend: Optional[str] = None

    def _check_gliner_available(self) -> bool:
        """Check if GLiNER is installed."""
        if self._gliner_available is None:
            import importlib.util
            if importlib.util.find_spec("gliner") is not None:
                self._gliner_available = True
            else:
                self._gliner_available = False
                warnings.warn(
                    "GLiNER is not installed. Install with: pip install gliner"
                )
        return self._gliner_available

    def _load_model(self):
        """Lazily load the GLiNER model."""
        if self._model is None:
            if not self._check_gliner_available():
                raise ImportError(
                    "GLiNER is not installed. Install with: pip install gliner"
                )

            from gliner import GLiNER

            from kgspin_core.tools.model_loading import check_before_build, load_offline_first, offline_now

            def _from_pretrained(name, **kw):
                # cached: read the cache only; never build a model that brings its own code
                check_before_build(name)
                return GLiNER.from_pretrained(name, local_files_only=offline_now(), **kw)

            if self.backend == "onnx-int8":
                # ONNX Runtime, dynamic int8, CPU. The export is produced ONCE
                # by GLiNER's own exporter into the kgspin ONNX cache and reused;
                # the exporter's quantized file is what loads. Measured
                # 2026-09-02: the int8 graph collapses span scores (max 0.245
                # vs the 0.4 threshold) — the cell records that, this code
                # does not paper over it.
                export_dir = onnx_export_dir(self.model_name)
                quantized = export_dir / "model_quantized.onnx"
                if not quantized.exists():
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*byte fallback.*")
                        torch_model = load_offline_first(
                            self.model_name,
                            lambda: _from_pretrained(self.model_name),
                            kind="gliner")
                    from kgspin_core.data_root import make_dir
                    make_dir(export_dir)
                    torch_model.export_to_onnx(str(export_dir), quantize=True)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*byte fallback.*")
                    self._model = load_offline_first(
                        str(export_dir),
                        lambda: _from_pretrained(
                            str(export_dir), load_onnx_model=True,
                            onnx_model_file=quantized.name),
                        kind="gliner-onnx")
                self.effective_backend = "onnx-int8"
                return self._model

            #  Suppress byte fallback warning from SentencePiece fast tokenizer
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*byte fallback.*")
                # Offline when cached (no network at all), bounded
                # retry with jitter otherwise, and a failure that NAMES the model
                self._model = load_offline_first(
                    self.model_name,
                    lambda: _from_pretrained(self.model_name),
                    kind="gliner")

            device = self.device
            self.effective_backend = "torch-cpu"
            if self.backend == "torch-mps" and device is None:
                import torch
                if torch.backends.mps.is_available():
                    device = "mps"
                    self.effective_backend = "torch-mps"
                else:
                    warnings.warn(
                        f"{BACKEND_ENV}=torch-mps requested but MPS is not "
                        f"available; GLiNER runs torch-cpu")
                    self.effective_backend = "torch-cpu (mps unavailable)"
            # Move to specified device
            if device:
                self._model = self._model.to(device)

        return self._model

    def detect_entities(
        self,
        text: str,
        labels: List[str],
        threshold: float = 0.5,
        flat_ner: bool = True,
        multi_label: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Detect named entities in text.

        Args:
            text: Input text to analyze
            labels: Entity types to detect — REQUIRED, non-empty. Derive
                   from the bundle's entity-type vocabulary at the call
                   site. Passing ``None`` or ``[]`` raises
                   ``ValueError``.
            threshold: Confidence threshold (0.0-1.0). Only entities with
                      confidence >= threshold are returned.
            flat_ner: If True, prevents nested entities (recommended)
            multi_label: If True, allows same span to have multiple labels

        Returns:
            List of entity dicts with keys:
            - text: The extracted entity text
            - entity_type: The entity type (label)
            - confidence: Confidence score (0.0-1.0)
            - char_start: Start character offset in input text
            - char_end: End character offset in input text

        Example:
            >>> tool = GLiNERTool()
            >>> entities = tool.detect_entities(
            ...     "Jane Doe is chief executive of Acme.",
            ...     labels=["PERSON", "ORGANIZATION"],
            ... )
            >>> print(entities)
            [
                {"text": "Jane Doe", "entity_type": "PERSON", "confidence": 0.95, ...},
                {"text": "Acme", "entity_type": "ORGANIZATION", "confidence": 0.92, ...}
            ]
        """
        if not labels:
            raise ValueError(
                "GLiNERTool.detect_entities requires non-empty `labels`. "
                "Derive labels from the bundle's entity-type vocabulary "
                "(see `_get_entity_types_from_bundle`); the legacy "
                "hardcoded default was removed because it silently "
                "masked bundles declaring domain-specific types."
            )

        if not text or not text.strip():
            return []

        model = self._load_model()

        # GLiNER predict_entities returns list of dicts with:
        # - "text": entity text
        # - "label": entity type
        # - "score": confidence score
        # - "start": start char offset
        # - "end": end char offset
        raw_entities = model.predict_entities(
            text,
            labels,
            threshold=threshold,
            flat_ner=flat_ner,
            multi_label=multi_label,
        )

        # Transform to our standard format
        entities = []
        for ent in raw_entities:
            entities.append({
                "text": ent["text"],
                "entity_type": ent["label"],
                "confidence": ent["score"],
                "char_start": ent["start"],
                "char_end": ent["end"],
            })

        return entities

    def batch_detect_entities(
        self,
        texts: List[str],
        labels: List[str],
        threshold: float = 0.5,
    ) -> List[List[Dict[str, Any]]]:
        """
        Detect entities in multiple texts efficiently.

        Args:
            texts: List of input texts
            labels: Entity types to detect — REQUIRED, non-empty (see
                   :meth:`detect_entities` for rationale).
            threshold: Confidence threshold

        Returns:
            List of entity lists, one per input text
        """
        results = []
        for text in texts:
            entities = self.detect_entities(text, labels, threshold)
            results.append(entities)
        return results


# Singleton instance for convenient access
_gliner_tool: Optional[GLiNERTool] = None


def get_gliner_tool(
    model_name: str = "urchade/gliner_medium-v2.1",
    device: Optional[str] = None,
) -> GLiNERTool:
    """
    Get or create the singleton GLiNER tool instance.

    Args:
        model_name: Model to use (only used on first call)
        device: Device to use (only used on first call)

    Returns:
        GLiNERTool instance
    """
    global _gliner_tool
    if _gliner_tool is None:
        _gliner_tool = GLiNERTool(model_name=model_name, device=device)
    return _gliner_tool


def detect_entities(
    text: str,
    labels: List[str],
    threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """
    Detect named entities in text using GLiNER.

    This is the main tool function callable by agents.

    Args:
        text: Input text to analyze
        labels: Entity types to detect — REQUIRED, non-empty. Derive
               from the bundle's entity-type vocabulary at the call site.
        threshold: Confidence threshold 0.0-1.0 (default: 0.5)

    Returns:
        List of entities with text, entity_type, confidence, and offsets

    Example:
        >>> from kgspin_core.tools import detect_entities
        >>> entities = detect_entities(
        ...     "Jane Doe is chief executive of Acme.",
        ...     labels=["PERSON", "ORGANIZATION"],
        ... )
        >>> for e in entities:
        ...     print(f"{e['text']} ({e['entity_type']}): {e['confidence']:.2f}")
        Jane Doe (PERSON): 0.95
        Acme (ORGANIZATION): 0.92
    """
    tool = get_gliner_tool()
    return tool.detect_entities(text, labels, threshold)
