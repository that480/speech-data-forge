"""Tests for segmentation module."""

import torch
from speechforge.processors.segmenter import FixedLengthSegmenter


def test_fixed_segmenter_basic():
    seg = FixedLengthSegmenter(segment_sec=1.0, sr=16000)
    waveform = torch.randn(1, 48000)  # 3 seconds
    segments = seg.segment(waveform, source_path="test.wav")
    assert len(segments) == 3
    for s in segments:
        assert s.num_samples == 16000


def test_fixed_segmenter_overlap():
    seg = FixedLengthSegmenter(segment_sec=2.0, overlap_sec=1.0, sr=16000)
    waveform = torch.randn(1, 64000)  # 4 seconds
    segments = seg.segment(waveform)
    # hop = 1s, so we get segments at 0-2, 1-3, 2-4
    assert len(segments) == 3


def test_fixed_segmenter_short_tail():
    seg = FixedLengthSegmenter(
        segment_sec=2.0, sr=16000, min_segment_sec=0.5,
    )
    waveform = torch.randn(1, 40000)  # 2.5s
    segments = seg.segment(waveform)
    assert len(segments) == 2  # one full + one short (0.5s >= min)
