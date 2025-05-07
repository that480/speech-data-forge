"""Audio segmentation with various strategies."""

import torch
import torchaudio
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path

from .vad import VadSegment, create_vad


@dataclass
class AudioSegment:
    waveform: torch.Tensor
    sr: int
    start_time: float
    end_time: float
    source_path: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def num_samples(self) -> int:
        return self.waveform.shape[-1]


class FixedLengthSegmenter:
    """Split audio into fixed-length chunks with optional overlap."""

    def __init__(
        self,
        segment_sec: float = 10.0,
        overlap_sec: float = 0.0,
        min_segment_sec: float = 1.0,
        sr: int = 16000,
    ):
        self.segment_samples = int(segment_sec * sr)
        self.overlap_samples = int(overlap_sec * sr)
        self.min_samples = int(min_segment_sec * sr)
        self.hop = self.segment_samples - self.overlap_samples
        self.sr = sr

    def segment(
        self, waveform: torch.Tensor, source_path: str = ""
    ) -> List[AudioSegment]:
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        total = waveform.shape[0]
        segments = []
        pos = 0

        while pos < total:
            end = min(pos + self.segment_samples, total)
            chunk = waveform[pos:end]

            if chunk.shape[0] >= self.min_samples:
                segments.append(AudioSegment(
                    waveform=chunk.unsqueeze(0),
                    sr=self.sr,
                    start_time=pos / self.sr,
                    end_time=end / self.sr,
                    source_path=source_path,
                ))

            pos += self.hop

        return segments


class VADSegmenter:
    """Segment audio based on VAD boundaries."""

    def __init__(
        self,
        vad_method: str = "energy",
        max_segment_sec: float = 30.0,
        min_segment_sec: float = 1.0,
        sr: int = 16000,
        vad_kwargs: dict = None,
    ):
        vad_kwargs = vad_kwargs or {}
        self.vad = create_vad(vad_method, sr=sr, **vad_kwargs)
        self.max_samples = int(max_segment_sec * sr)
        self.min_samples = int(min_segment_sec * sr)
        self.sr = sr

    def segment(
        self, waveform: torch.Tensor, source_path: str = ""
    ) -> List[AudioSegment]:
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)

        vad_segs = self.vad.detect(waveform.unsqueeze(0))
        segments = []

        for vs in vad_segs:
            start_sample = int(vs.start * self.sr)
            end_sample = int(vs.end * self.sr)
            end_sample = min(end_sample, waveform.shape[0])

            chunk = waveform[start_sample:end_sample]

            # split if too long
            if chunk.shape[0] > self.max_samples:
                sub_segmenter = FixedLengthSegmenter(
                    segment_sec=self.max_samples / self.sr,
                    sr=self.sr,
                    min_segment_sec=self.min_samples / self.sr,
                )
                for sub_seg in sub_segmenter.segment(chunk, source_path):
                    sub_seg.start_time += vs.start
                    sub_seg.end_time += vs.start
                    segments.append(sub_seg)
            elif chunk.shape[0] >= self.min_samples:
                segments.append(AudioSegment(
                    waveform=chunk.unsqueeze(0),
                    sr=self.sr,
                    start_time=vs.start,
                    end_time=vs.end,
                    source_path=source_path,
                ))

        return segments


def create_segmenter(method: str = "fixed", **kwargs):
    if method == "fixed":
        return FixedLengthSegmenter(**kwargs)
    elif method == "vad":
        return VADSegmenter(**kwargs)
    else:
        raise ValueError(f"Unknown segmenter: {method}")
