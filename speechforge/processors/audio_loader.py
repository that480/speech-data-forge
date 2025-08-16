"""Lazy audio loading for large datasets."""

import os
from pathlib import Path
from typing import Iterator, List, Optional, Tuple
import torch


class AudioFileScanner:
    """Scan directories for audio files with filtering."""

    AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}

    def __init__(
        self,
        root_dir: str,
        extensions: Optional[List[str]] = None,
        min_size_bytes: int = 1000,
        recursive: bool = True,
    ):
        self.root = Path(root_dir)
        self.extensions = set(extensions) if extensions else self.AUDIO_EXTENSIONS
        self.min_size = min_size_bytes
        self.recursive = recursive

    def scan(self) -> List[Path]:
        """Return sorted list of audio file paths."""
        files = []
        pattern = "**/*" if self.recursive else "*"
        for p in self.root.glob(pattern):
            if p.suffix.lower() in self.extensions and p.stat().st_size >= self.min_size:
                files.append(p)
        return sorted(files)

    def __iter__(self) -> Iterator[Path]:
        return iter(self.scan())

    def __len__(self) -> int:
        return len(self.scan())


class LazyAudioDataset:
    """Lazy-loading audio dataset for memory-efficient processing."""

    def __init__(
        self,
        file_list: List[str],
        sr: int = 16000,
    ):
        self.files = file_list
        self.sr = sr

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, int, str]:
        from ..utils.audio import load_audio
        path = self.files[idx]
        wav, sr = load_audio(path, sr=self.sr)
        return wav, sr, path
