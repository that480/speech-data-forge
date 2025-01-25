"""Voice Activity Detection processor.

Uses energy-based VAD with optional Silero VAD model support.
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class VadSegment:
    start: float   # seconds
    end: float     # seconds
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


class EnergyVAD:
    """Simple energy-threshold VAD."""

    def __init__(
        self,
        sr: int = 16000,
        frame_ms: int = 30,
        energy_threshold: float = 0.01,
        min_speech_ms: int = 250,
        min_silence_ms: int = 300,
        padding_ms: int = 50,
    ):
        self.sr = sr
        self.frame_size = int(sr * frame_ms / 1000)
        self.energy_threshold = energy_threshold
        self.min_speech_frames = int(min_speech_ms / frame_ms)
        self.min_silence_frames = int(min_silence_ms / frame_ms)
        self.padding_frames = int(padding_ms / frame_ms)
        self.frame_ms = frame_ms

    def _compute_frame_energy(self, waveform: torch.Tensor) -> np.ndarray:
        """Compute per-frame RMS energy."""
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)
        wav = waveform.numpy()
        n_frames = len(wav) // self.frame_size
        frames = wav[:n_frames * self.frame_size].reshape(n_frames, self.frame_size)
        energy = np.sqrt(np.mean(frames ** 2, axis=1))
        return energy

    def detect(self, waveform: torch.Tensor) -> List[VadSegment]:
        """Detect speech segments in waveform."""
        energy = self._compute_frame_energy(waveform)
        is_speech = energy > self.energy_threshold

        # smooth: require min consecutive speech frames
        segments = []
        in_speech = False
        start_frame = 0
        silence_count = 0

        for i, s in enumerate(is_speech):
            if s:
                if not in_speech:
                    start_frame = i
                    in_speech = True
                silence_count = 0
            else:
                if in_speech:
                    silence_count += 1
                    if silence_count >= self.min_silence_frames:
                        end_frame = i - silence_count
                        if end_frame - start_frame >= self.min_speech_frames:
                            # add padding
                            s_padded = max(0, start_frame - self.padding_frames)
                            e_padded = min(len(is_speech), end_frame + self.padding_frames)
                            segments.append(VadSegment(
                                start=s_padded * self.frame_ms / 1000,
                                end=e_padded * self.frame_ms / 1000,
                            ))
                        in_speech = False
                        silence_count = 0

        # handle trailing speech
        if in_speech:
            end_frame = len(is_speech)
            if end_frame - start_frame >= self.min_speech_frames:
                s_padded = max(0, start_frame - self.padding_frames)
                segments.append(VadSegment(
                    start=s_padded * self.frame_ms / 1000,
                    end=end_frame * self.frame_ms / 1000,
                ))

        return segments


class SileroVAD:
    """Wrapper around Silero VAD model."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
        sr: int = 16000,
    ):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self.sr = sr
        self._model = None

    def _load_model(self):
        if self._model is None:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
            )
            self._model = model
            self._get_speech_timestamps = utils[0]

    def detect(self, waveform: torch.Tensor) -> List[VadSegment]:
        """Detect speech segments using Silero VAD."""
        self._load_model()

        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        speech_timestamps = self._get_speech_timestamps(
            waveform,
            self._model,
            threshold=self.threshold,
            sampling_rate=self.sr,
            min_speech_duration_ms=self.min_speech_ms,
            min_silence_duration_ms=self.min_silence_ms,
        )

        segments = []
        for ts in speech_timestamps:
            segments.append(VadSegment(
                start=ts["start"] / self.sr,
                end=ts["end"] / self.sr,
            ))

        return segments


def create_vad(method: str = "energy", **kwargs):
    """Factory function for VAD."""
    if method == "energy":
        return EnergyVAD(**kwargs)
    elif method == "silero":
        return SileroVAD(**kwargs)
    else:
        raise ValueError(f"Unknown VAD method: {method}")
