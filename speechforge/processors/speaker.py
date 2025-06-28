"""Speaker embedding extraction for diarization/conditioning."""

import torch
import numpy as np
from typing import Optional


class SpeakerEncoder:
    """Extract speaker embeddings using pre-trained models."""

    def __init__(
        self,
        model_name: str = "speechbrain/spkrec-ecapa-voxceleb",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from speechbrain.inference.speaker import EncoderClassifier
        self._model = EncoderClassifier.from_hparams(
            source=self.model_name,
            run_opts={"device": self.device},
        )

    @torch.no_grad()
    def extract(self, waveform: torch.Tensor) -> np.ndarray:
        """Extract speaker embedding vector.

        Args:
            waveform: (1, T) or (T,) at 16kHz.

        Returns:
            Embedding array of shape (D,), typically 192-dim for ECAPA-TDNN.
        """
        self._load()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        embedding = self._model.encode_batch(waveform.to(self.device))
        return embedding.squeeze().cpu().numpy()

    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Cosine similarity between two embeddings."""
        return float(
            np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)
        )
