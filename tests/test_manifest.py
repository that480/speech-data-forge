"""Tests for manifest I/O."""

import tempfile
import os
from speechforge.io.manifest import read_manifest, write_manifest, merge_manifests


def test_jsonl_roundtrip():
    entries = [
        {"id": "a001", "duration": 3.5, "path": "/data/a001.wav"},
        {"id": "a002", "duration": 5.1, "path": "/data/a002.wav"},
    ]

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w") as f:
        path = f.name

    try:
        write_manifest(entries, path, format="jsonl")
        loaded = read_manifest(path)
        assert len(loaded) == 2
        assert loaded[0]["id"] == "a001"
        assert loaded[1]["duration"] == 5.1
    finally:
        os.unlink(path)


def test_tsv_roundtrip():
    entries = [
        {"id": "seg1", "audio_path": "a.wav", "duration": "2.0", "n_samples": "32000"},
        {"id": "seg2", "audio_path": "b.wav", "duration": "3.0", "n_samples": "48000"},
    ]

    with tempfile.NamedTemporaryFile(suffix=".tsv", delete=False) as f:
        path = f.name

    try:
        write_manifest(entries, path, format="tsv")
        loaded = read_manifest(path)
        assert len(loaded) == 2
        assert loaded[0]["id"] == "seg1"
    finally:
        os.unlink(path)


def test_merge():
    entries_a = [{"id": "1", "val": "a"}]
    entries_b = [{"id": "2", "val": "b"}, {"id": "3", "val": "c"}]

    with tempfile.TemporaryDirectory() as tmpdir:
        pa = os.path.join(tmpdir, "a.jsonl")
        pb = os.path.join(tmpdir, "b.jsonl")
        out = os.path.join(tmpdir, "merged.jsonl")

        write_manifest(entries_a, pa)
        write_manifest(entries_b, pb)
        merge_manifests([pa, pb], out)

        merged = read_manifest(out)
        assert len(merged) == 3
