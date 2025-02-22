"""WebDataset-compatible shard writer for large-scale training."""

import io
import json
import tarfile
import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Any


class ShardWriter:
    """Write audio segments into tar shards for webdataset."""

    def __init__(
        self,
        output_dir: str,
        shard_size: int = 1000,
        prefix: str = "shard",
        sr: int = 16000,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.prefix = prefix
        self.sr = sr

        self._current_tar = None
        self._current_shard = 0
        self._current_count = 0
        self._total_written = 0

    def _open_shard(self):
        if self._current_tar is not None:
            self._current_tar.close()
        shard_name = f"{self.prefix}-{self._current_shard:06d}.tar"
        shard_path = self.output_dir / shard_name
        self._current_tar = tarfile.open(str(shard_path), "w")
        self._current_count = 0

    def write(
        self,
        key: str,
        waveform: torch.Tensor,
        metadata: Optional[Dict[str, Any]] = None,
        features: Optional[Dict[str, np.ndarray]] = None,
    ):
        """Write a sample to current shard.

        Args:
            key: Unique sample key.
            waveform: Audio tensor.
            metadata: Optional metadata dict (saved as .json).
            features: Optional feature arrays (saved as .npy).
        """
        if self._current_tar is None or self._current_count >= self.shard_size:
            if self._current_tar is not None:
                self._current_shard += 1
            self._open_shard()

        # write audio as flac
        audio_buf = io.BytesIO()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        torchaudio.save(audio_buf, waveform, self.sr, format="flac")
        audio_buf.seek(0)
        self._add_to_tar(f"{key}.flac", audio_buf.read())

        # write metadata
        if metadata is not None:
            meta_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
            self._add_to_tar(f"{key}.json", meta_bytes)

        # write features
        if features is not None:
            for feat_name, feat_array in features.items():
                feat_buf = io.BytesIO()
                np.save(feat_buf, feat_array)
                feat_buf.seek(0)
                self._add_to_tar(f"{key}.{feat_name}.npy", feat_buf.read())

        self._current_count += 1
        self._total_written += 1

    def _add_to_tar(self, name: str, data: bytes):
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        self._current_tar.addfile(info, io.BytesIO(data))

    def close(self):
        if self._current_tar is not None:
            self._current_tar.close()
            self._current_tar = None

    @property
    def total_written(self) -> int:
        return self._total_written

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
