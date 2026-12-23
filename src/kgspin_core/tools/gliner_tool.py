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

from typing import Any, Dict, List, Optional, Tuple
import os
import threading
import warnings
from urllib.parse import quote
from pathlib import Path

from kgspin_core.surface.parser_facts import as_read, as_written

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


#: The longest hub revision a GLiNER tool accepts (a commit sha is 40 characters).
MAX_REVISION_LENGTH = 128


def _checked_revision(revision: Optional[str]) -> Optional[str]:
    """``revision`` as given, checked: ``""`` is read as None (no revision given), and a revision holding ``@`` or a
    backslash, or longer than ``MAX_REVISION_LENGTH`` characters, is refused with ``ValueError`` before anything
    loads. ``@`` separates the model from the revision in an ONNX export folder's name, and a backslash would be read
    as a path separator there."""
    if revision is None or revision == "":
        return None
    if not isinstance(revision, str):
        raise ValueError(f"GLiNER revision {revision!r} is not a string.")
    if "@" in revision or "\\" in revision or len(revision) > MAX_REVISION_LENGTH:
        raise ValueError(
            f"GLiNER revision {revision[:40]!r}{'...' if len(revision) > 40 else ''} is refused: a revision may not "
            f"contain '@' or a backslash, or be longer than {MAX_REVISION_LENGTH} characters.")
    return revision


def _resolved_revision(model_name: str, revision: Optional[str]) -> Optional[str]:
    """The revision a tool for ``model_name`` loads: the pinned one for the default model when none is given (None
    or ``""``), else the checked revision given (see :func:`_checked_revision`)."""
    from kgspin_core.tools.model_loading import GLINER_DEFAULT_MODEL, GLINER_DEFAULT_REVISION

    revision = _checked_revision(revision)
    if revision is None and model_name == GLINER_DEFAULT_MODEL:
        return GLINER_DEFAULT_REVISION
    return revision


def onnx_export_dir(model_name: str, revision: Optional[str] = None) -> Path:
    """The folder holding the ONNX export of ``model_name`` at ``revision``.

    The folder is named by the model and, when one is given, the revision NAME (``org--model@<revision>``), so an
    export made under one revision name is never read for another; ``revision=None`` (a model loaded at the hub's
    latest) is the model name alone. The revision is percent-encoded (``urllib.parse.quote`` with no safe characters),
    so two different names never share a folder: ``refs/pr/1`` is ``refs%2Fpr%2F1`` and ``refs--pr--1`` stays as it
    is (names that differ only in letter case do share one on a file system that ignores case, as macOS does by
    default); a commit sha, letters and digits only, is written unchanged. The folder is keyed by the name, not by the
    commit it points at: a moving name such as a branch (``main``) keeps reusing the export made when it was first
    exported. ``KGSPIN_ONNX_CACHE`` when set; else ``<data root>/shared/models/onnx``
    (``kgspin_core.data_root``). An export made before the data root existed, at ``~/.cache/kgspin/onnx``, is still
    read until one exists at the new place; a new export is always written to the new place. A revision is checked
    as a tool checks it (:func:`_checked_revision`)."""
    revision = _checked_revision(revision)
    leaf = model_name.replace("/", "--")
    if revision:
        leaf = f"{leaf}@{quote(revision, safe='')}"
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

    Labels are NOT stored on the tool — the tool is shared process-wide
    (``get_gliner_tool``, one per model) whereas labels are bundle-scoped.
    Every ``detect_entities`` call MUST receive non-empty ``labels``.
    Construction
    with neither a bundle nor explicit labels at higher layers raises
    ``ValueError`` — no silent fallback.
    """

    def __init__(
        self,
        model_name: str = "urchade/gliner_medium-v2.1",
        device: Optional[str] = None,
        revision: Optional[str] = None,
    ):
        """
        Initialize GLiNER tool.

        Args:
            model_name: HuggingFace model name for GLiNER
            device: Device to run model on ("cpu", "cuda", etc.)
                   If None, automatically selects best available device.
            revision: Hub revision to load. None or "" = the pinned revision
                   for the default model (``GLINER_DEFAULT_REVISION``), the
                   hub's latest for any other model. A revision holding "@"
                   or a backslash, or longer than 128 characters, raises
                   ``ValueError`` here, before any load.
        """
        self.model_name = model_name
        self.revision = _resolved_revision(model_name, revision)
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

            def _from_pretrained(name, revision=None, **kw):
                # cached: read the cache only; never build a model that brings its own code
                check_before_build(name, revision)
                if revision is not None:
                    kw["revision"] = revision
                return GLiNER.from_pretrained(name, local_files_only=offline_now(), **kw)

            if self.backend == "onnx-int8":
                # ONNX Runtime, dynamic int8, CPU. The export is produced ONCE
                # by GLiNER's own exporter into the kgspin ONNX cache and reused;
                # the exporter's quantized file is what loads. Measured
                # 2026-09-02: the int8 graph collapses span scores (max 0.245
                # vs the 0.4 threshold) — the cell records that, this code
                # does not paper over it. The export folder is named by the
                # model and its revision: an export of another revision is
                # never read for this one.
                export_dir = onnx_export_dir(self.model_name, self.revision)
                quantized = export_dir / "model_quantized.onnx"
                if not quantized.exists():
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*byte fallback.*")
                        torch_model = load_offline_first(
                            self.model_name,
                            lambda: _from_pretrained(self.model_name, self.revision),
                            kind="gliner", revision=self.revision)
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
                    lambda: _from_pretrained(self.model_name, self.revision),
                    kind="gliner", revision=self.revision)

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
            as_read(text),
            labels,
            threshold=threshold,
            flat_ner=flat_ner,
            multi_label=multi_label,
        )

        # Transform to our standard format
        entities = []
        for ent in raw_entities:
            entities.append({
                "text": as_written(text, ent["start"], ent["end"], ent["text"]),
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


def _resolved_device(device: Optional[str]) -> Optional[str]:
    """The device a tool will run on, where that is known without loading a model (it reads the backend setting
    only). On the ``torch-cpu`` backend a tool given no device leaves the model where GLiNER loads it, on the CPU, so
    ``None`` is ``"cpu"`` there. On ``torch-mps``, ``None`` means "MPS when available", recorded as such, which a
    given ``"cpu"`` or ``"mps"`` is not; on ``onnx-int8`` the device is not read. There ``None`` stays None."""
    if device is None and inference_backend() == "torch-cpu":
        return "cpu"
    return device


#: One tool per (model name, revision, device), shared by every caller in the process that asks for it. A tool is
#: kept for the life of the process: nothing is evicted.
_GLINER_TOOLS: Dict[Tuple[str, Optional[str], Optional[str]], GLiNERTool] = {}
#: Held while a tool is looked up or created, so two callers asking at once for one key get the same tool.
_GLINER_TOOLS_LOCK = threading.Lock()
#: The tool for the default model and device, the one extraction uses; the detector placement check reads it.
_gliner_tool: Optional[GLiNERTool] = None


def get_gliner_tool(
    model_name: str = "urchade/gliner_medium-v2.1",
    device: Optional[str] = None,
    revision: Optional[str] = None,
) -> GLiNERTool:
    """
    Get or create the process-wide GLiNER tool for one model.

    Args:
        model_name: Model to use
        device: Device to use (None = chosen when the model loads; on the
                ``torch-cpu`` backend that is the CPU, so None and "cpu" are
                one tool there)
        revision: Hub revision (None or "" = the pinned revision for the
                 default model, the hub's latest for any other model)

    Returns:
        The GLiNERTool for this model name, revision and device. A request
        that differs in any of the three gets its own tool; callers asking
        at once for the same three get the same tool. One tool is kept per
        distinct (model name, revision, device) for the life of the
        process: tools are never evicted, so a process that asks for many
        models keeps each one it loaded in memory.
    """
    from kgspin_core.tools.model_loading import GLINER_DEFAULT_MODEL, GLINER_DEFAULT_REVISION

    global _gliner_tool
    key = (model_name, _resolved_revision(model_name, revision), _resolved_device(device))
    with _GLINER_TOOLS_LOCK:
        tool = _GLINER_TOOLS.get(key)
        if tool is None:
            tool = _GLINER_TOOLS[key] = GLiNERTool(model_name=model_name, device=key[2], revision=key[1])
        if key == (GLINER_DEFAULT_MODEL, GLINER_DEFAULT_REVISION, _resolved_device(None)):
            _gliner_tool = tool
    return tool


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
