"""Codec-based tokenization for speech language models.

Wraps popular codecs (EnCodec, SpeechTokenizer) for token extraction.
"""

import torch
import numpy as np
from typing import Optional, List


class EncodecTokenizer:
    """Tokenize audio using Meta's EnCodec."""

    def __init__(
        self,
        bandwidth: float = 6.0,
        device: str = "cpu",
    ):
        self.bandwidth = bandwidth
        self.device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from encodec import EncodecModel
        self._model = EncodecModel.encodec_model_24khz()
        self._model.set_target_bandwidth(self.bandwidth)
        self._model.eval().to(self.device)

    @torch.no_grad()
    def tokenize(self, waveform: torch.Tensor, sr: int = 16000) -> np.ndarray:
        """Encode audio to discrete tokens.

        Args:
            waveform: (1, T) or (T,) audio.
            sr: Input sample rate (will resample to 24kHz).

        Returns:
            Token array of shape (n_codebooks, T').
        """
        self._load()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)  # (1, 1, T)

        # resample to 24kHz
        if sr != 24000:
            import torchaudio
            waveform = torchaudio.functional.resample(
                waveform.squeeze(0), sr, 24000
            ).unsqueeze(0)

        waveform = waveform.to(self.device)
        encoded = self._model.encode(waveform)
        # encoded is list of (codes, scale) tuples
        codes = encoded[0][0]  # (B, n_codebooks, T')
        return codes[0].cpu().numpy()

    @torch.no_grad()
    def detokenize(self, tokens: np.ndarray) -> torch.Tensor:
        """Decode tokens back to audio."""
        self._load()
        codes = torch.from_numpy(tokens).unsqueeze(0).to(self.device)
        # EnCodec expects list of (codes, None)
        decoded = self._model.decode([(codes, None)])
        return decoded.squeeze(0).cpu()


class HubertKmeansTokenizer:
    """Extract discrete tokens using HuBERT + k-means."""

    def __init__(
        self,
        hubert_name: str = "facebook/hubert-base-ls960",
        kmeans_path: Optional[str] = None,
        n_clusters: int = 500,
        layer: int = 6,
        device: str = "cpu",
    ):
        self.hubert_name = hubert_name
        self.kmeans_path = kmeans_path
        self.n_clusters = n_clusters
        self.layer = layer
        self.device = device
        self._model = None
        self._kmeans = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import HubertModel, Wav2Vec2FeatureExtractor
        self._processor = Wav2Vec2FeatureExtractor.from_pretrained(self.hubert_name)
        self._model = HubertModel.from_pretrained(self.hubert_name)
        self._model.eval().to(self.device)

        if self.kmeans_path is not None:
            import joblib
            self._kmeans = joblib.load(self.kmeans_path)

    @torch.no_grad()
    def tokenize(self, waveform: torch.Tensor) -> np.ndarray:
        """Extract discrete tokens from audio.

        Returns:
            Token array of shape (T',) if kmeans available, else features.
        """
        self._load()
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        inputs = self._processor(
            waveform.numpy(), sampling_rate=16000, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self._model(**inputs, output_hidden_states=True)
        features = outputs.hidden_states[self.layer]  # (1, T', D)
        features = features.squeeze(0).cpu().numpy()

        if self._kmeans is not None:
            tokens = self._kmeans.predict(features)
            return tokens
        else:
            # return continuous features if no kmeans
            return features
