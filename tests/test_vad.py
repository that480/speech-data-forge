"""Tests for VAD module."""

import torch
import numpy as np
import pytest
from speechforge.processors.vad import EnergyVAD, VadSegment


def _make_signal(duration_sec=3.0, sr=16000, freq=440.0):
    """Generate a simple sine wave."""
    t = torch.linspace(0, duration_sec, int(duration_sec * sr))
    return torch.sin(2 * np.pi * freq * t).unsqueeze(0)


def _make_signal_with_silence(sr=16000):
    """Signal: 1s silence, 2s speech, 0.5s silence, 1s speech, 1s silence."""
    silence1 = torch.zeros(1, sr)
    speech1 = torch.sin(2 * np.pi * 300 * torch.linspace(0, 2, 2 * sr)).unsqueeze(0) * 0.3
    silence2 = torch.zeros(1, int(0.5 * sr))
    speech2 = torch.sin(2 * np.pi * 500 * torch.linspace(0, 1, sr)).unsqueeze(0) * 0.4
    silence3 = torch.zeros(1, sr)
    return torch.cat([silence1, speech1, silence2, speech2, silence3], dim=1)


def test_energy_vad_pure_silence():
    vad = EnergyVAD(sr=16000, energy_threshold=0.01)
    silence = torch.zeros(1, 32000)
    segments = vad.detect(silence)
    assert len(segments) == 0


def test_energy_vad_continuous_speech():
    vad = EnergyVAD(sr=16000, energy_threshold=0.01, min_speech_ms=100)
    signal = _make_signal(duration_sec=2.0)
    segments = vad.detect(signal)
    assert len(segments) >= 1
    total_dur = sum(s.duration for s in segments)
    assert total_dur > 1.0


def test_energy_vad_mixed():
    vad = EnergyVAD(
        sr=16000,
        energy_threshold=0.02,
        min_speech_ms=200,
        min_silence_ms=400,
    )
    signal = _make_signal_with_silence()
    segments = vad.detect(signal)
    # should detect at least 1 speech region
    assert len(segments) >= 1


def test_vad_segment_duration():
    seg = VadSegment(start=1.0, end=3.5)
    assert abs(seg.duration - 2.5) < 1e-6
