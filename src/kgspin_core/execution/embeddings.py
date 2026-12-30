"""
Embedding engine for deterministic semantic similarity, over the sentence-transformers model its caller names:
- Determinism: Same input always produces same vector
- Speed: ~1ms per sentence
- Memory efficiency: Quantized weights

Scope: this module embeds text and
compares two embeddings.  It no longer compiles, loads, thresholds or classifies
against a centroid FINGERPRINT -- that mechanism was dropped on measurement.
The surviving consumers are semantic identity
resolution (``resolution_engine``), the linker tool, and the anchor/fan-out
scanners, all of which want an embedding and a cosine, not a detector.
"""

import hashlib
from typing import List, Optional, Union

import numpy as np

from kgspin_core.capabilities.model_ref import ModelRef
from kgspin_core.provenance import models_ran


class EmbeddingEngine:
    """
    Deterministic embedding engine using quantized sentence-transformers.

    Key properties:
    - Same input always produces same output (deterministic)
    - Fast inference (~1ms per sentence)
    - Versioned for reproducibility

    Usage:
        engine = EmbeddingEngine("acme/sentences", "0123abcd")
        embedding = engine.embed("Jane Doe is CEO of Company X")
        similarity = engine.cosine_similarity(embedding, other_embedding)
    """

    VERSION = "v1.0.0"

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str = "cpu",  # Force CPU for determinism
        use_quantization: bool = True,
    ):
        if not model_name or not revision:
            raise ValueError(f"no embedding model: got name {model_name!r} and revision {revision!r}")
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.use_quantization = use_quantization
        self._model = None
        self._model_hash: Optional[str] = None

    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            self._load_model()
        return self._model

    def _load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            from kgspin_core.tools.model_loading import load_offline_first, offline_now

            # Force deterministic behavior
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            # Offline-first, bounded retry, named failure
            self._model = load_offline_first(
                self.model_name,
                lambda: SentenceTransformer(self.model_name, revision=self.revision, device=self.device,
                                            local_files_only=offline_now()),
                kind="embedding", revision=self.revision)

            # Compute model hash for reproducibility tracking
            self._compute_model_hash()

        except ImportError:
            raise ImportError(
                "sentence-transformers is required. "
                "Install with: pip install sentence-transformers"
            )

    def _compute_model_hash(self) -> None:
        """Compute hash of model weights for reproducibility verification."""
        if self._model is None:
            return


        hasher = hashlib.sha256()
        for param in self._model.parameters():
            hasher.update(param.data.cpu().numpy().tobytes())
        self._model_hash = hasher.hexdigest()[:16]

    @property
    def model_hash(self) -> str:
        """Get model hash for reproducibility tracking."""
        if self._model_hash is None:
            _ = self.model  # Trigger load
        return self._model_hash or "unknown"

    def embed(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Embed text into vector space.

        Args:
            text: Single string or list of strings

        Returns:
            numpy array of shape (d,) for single text or (n, d) for list
        """
        if isinstance(text, str):
            texts = [text]
            single = True
        else:
            texts = text
            single = False

        # Encode with deterministic settings
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
            show_progress_bar=False,
        )
        models_ran.note(models_ran.EMBEDDER, ModelRef(self.model_name, self.revision),
                        library="sentence-transformers", device=self.device)

        if single:
            return embeddings[0]
        return embeddings

    def cosine_similarity(
        self, embedding1: np.ndarray, embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Since embeddings are L2-normalized, this is just the dot product.
        """
        return float(np.dot(embedding1, embedding2))
