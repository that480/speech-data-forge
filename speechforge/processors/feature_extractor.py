"""Feature extraction from pre-trained speech models.

Supports: Mel spectrogram, HuBERT, Whisper encoder, WavLM.
"""

import torch
import torch.nn as nn
import torchaudio
import numpy as np
from typing import Dict, List, Optional, Union
from pathlib import Path


class MelExtractor:
    """Extract log-mel spectrograms."""

    def __init__(
        self,
        sr: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: Optional[float] = 8000.0,
    ):
        self.sr = sr
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )

    @torch.no_grad()
    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract log-mel spectrogram.

        Returns:
            Tensor of shape (1, n_mels, T).
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.transform(waveform)
        log_mel = torch.log(mel.clamp(min=1e-5))
        return log_mel


class HubertExtractor:
    """Extract features from HuBERT model."""

    def __init__(
        self,
        model_name: str = "facebook/hubert-base-ls960",
        layer: int = -1,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.layer = layer
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import HubertModel, Wav2Vec2FeatureExtractor
        self._processor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
        self._model = HubertModel.from_pretrained(self.model_name)
        self._model.eval().to(self.device)

    @torch.no_grad()
    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract HuBERT features.

        Args:
            waveform: (1, T) or (T,) tensor at 16kHz.

        Returns:
            Feature tensor of shape (1, T', D) where D=768 for base.
        """
        self._load()
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        inputs = self._processor(
            waveform.numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self._model(**inputs, output_hidden_states=True)
        if self.layer == -1:
            features = outputs.last_hidden_state
        else:
            features = outputs.hidden_states[self.layer]

        return features


class WhisperExtractor:
    """Extract encoder features from Whisper."""

    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        layer: int = -1,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.layer = layer
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import WhisperModel, WhisperFeatureExtractor
        self._processor = WhisperFeatureExtractor.from_pretrained(self.model_name)
        self._model = WhisperModel.from_pretrained(self.model_name)
        self._model.eval().to(self.device)

    @torch.no_grad()
    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract Whisper encoder features."""
        self._load()
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        inputs = self._processor(
            waveform.numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        enc_out = self._model.encoder(
            inputs["input_features"],
            output_hidden_states=True,
        )

        if self.layer == -1:
            features = enc_out.last_hidden_state
        else:
            features = enc_out.hidden_states[self.layer]

        return features


# TODO: add WavLM extractor
# TODO: add data2vec extractor


def create_extractor(name: str, **kwargs):
    """Factory for feature extractors."""
    extractors = {
        "mel": MelExtractor,
        "hubert": HubertExtractor,
        "whisper": WhisperExtractor,
        "wavlm": WavLMExtractor,
    }
    if name not in extractors:
        raise ValueError(f"Unknown extractor: {name}. Choose from {list(extractors.keys())}")
    return extractors[name](**kwargs)


class WavLMExtractor:
    """Extract features from WavLM model."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        layer: int = -1,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.layer = layer
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import WavLMModel, Wav2Vec2FeatureExtractor
        self._processor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
        self._model = WavLMModel.from_pretrained(self.model_name)
        self._model.eval().to(self.device)

    @torch.no_grad()
    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract WavLM features."""
        self._load()
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        inputs = self._processor(
            waveform.numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self._model(**inputs, output_hidden_states=True)
        if self.layer == -1:
            return outputs.last_hidden_state
        return outputs.hidden_states[self.layer]
