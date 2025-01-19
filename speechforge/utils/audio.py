"""Audio I/O and basic processing utilities."""

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio


def load_audio(
    path: Union[str, Path],
    sr: int = 16000,
    mono: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Load audio file and resample if needed.

    Args:
        path: Path to audio file.
        sr: Target sample rate.
        mono: If True, convert to mono.

    Returns:
        Tuple of (waveform, sample_rate).
    """
    waveform, orig_sr = torchaudio.load(str(path))

    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if orig_sr != sr:
        resampler = torchaudio.transforms.Resample(orig_sr, sr)
        waveform = resampler(waveform)

    return waveform, sr


def save_audio(
    waveform: Union[torch.Tensor, np.ndarray],
    path: Union[str, Path],
    sr: int = 16000,
):
    """Save waveform to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(waveform, torch.Tensor):
        waveform = waveform.cpu()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        torchaudio.save(str(path), waveform, sr)
    else:
        if waveform.ndim == 1:
            waveform = waveform[np.newaxis, :]
        sf.write(str(path), waveform.T, sr)


def get_duration(path: Union[str, Path]) -> float:
    """Get audio duration in seconds without loading full file."""
    info = torchaudio.info(str(path))
    return info.num_frames / info.sample_rate


def compute_rms(waveform: torch.Tensor) -> float:
    """Compute RMS energy of waveform."""
    return float(torch.sqrt(torch.mean(waveform ** 2)))


def normalize_loudness(
    waveform: torch.Tensor,
    target_db: float = -23.0,
) -> torch.Tensor:
    """Normalize audio loudness to target dBFS (simplified LUFS-like)."""
    rms = compute_rms(waveform)
    if rms < 1e-8:
        return waveform
    current_db = 20 * np.log10(rms + 1e-8)
    gain = 10 ** ((target_db - current_db) / 20)
    normalized = waveform * gain
    # prevent clipping
    peak = normalized.abs().max()
    if peak > 0.99:
        normalized = normalized * (0.99 / peak)
    return normalized
