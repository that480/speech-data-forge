"""Audio normalization and filtering."""

import torch
import torchaudio
import numpy as np
from typing import Optional


class AudioNormalizer:
    """Normalize and filter audio for codec training."""

    def __init__(
        self,
        target_sr: int = 16000,
        target_db: float = -23.0,
        highpass_freq: Optional[float] = 70.0,
        lowpass_freq: Optional[float] = None,
    ):
        self.target_sr = target_sr
        self.target_db = target_db
        self.highpass_freq = highpass_freq
        self.lowpass_freq = lowpass_freq

    def normalize(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Apply full normalization pipeline."""
        # resample
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)

        # mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # highpass filter to remove DC offset / rumble
        if self.highpass_freq is not None:
            waveform = torchaudio.functional.highpass_biquad(
                waveform, self.target_sr, self.highpass_freq
            )

        # loudness normalization
        waveform = self._normalize_loudness(waveform)

        return waveform

    def _normalize_loudness(self, waveform: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(waveform ** 2))
        if rms < 1e-8:
            return waveform
        current_db = 20 * torch.log10(rms + 1e-8)
        gain = 10 ** ((self.target_db - current_db) / 20)
        out = waveform * gain
        peak = out.abs().max()
        if peak > 0.99:
            out = out * (0.99 / peak)
        return out


class AudioFilter:
    """Filter audio samples based on quality criteria."""

    def __init__(
        self,
        min_duration: float = 1.0,
        max_duration: float = 30.0,
        min_rms: float = 0.001,
        max_rms: float = 0.99,
        sr: int = 16000,
    ):
        self.min_samples = int(min_duration * sr)
        self.max_samples = int(max_duration * sr)
        self.min_rms = min_rms
        self.max_rms = max_rms

    def is_valid(self, waveform: torch.Tensor) -> bool:
        """Check if audio meets quality criteria."""
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        n = waveform.shape[0]
        if n < self.min_samples or n > self.max_samples:
            return False

        rms = float(torch.sqrt(torch.mean(waveform ** 2)))
        if rms < self.min_rms or rms > self.max_rms:
            return False

        # check for clipping
        clip_ratio = float((waveform.abs() > 0.99).sum()) / n
        if clip_ratio > 0.01:
            return False

        return True
