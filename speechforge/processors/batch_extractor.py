"""Batch feature extraction with GPU support.

Processes multiple audio files efficiently using batched inference.
"""

import logging
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm

from ..utils.audio import load_audio

logger = logging.getLogger(__name__)


class BatchFeatureExtractor:
    """GPU-accelerated batch feature extraction."""

    def __init__(
        self,
        extractor_name: str = "hubert",
        batch_size: int = 16,
        max_length_sec: float = 30.0,
        sr: int = 16000,
        device: str = "cuda",
        **extractor_kwargs,
    ):
        from .feature_extractor import create_extractor
        self.extractor = create_extractor(
            extractor_name, device=device, **extractor_kwargs
        )
        self.batch_size = batch_size
        self.max_length = int(max_length_sec * sr)
        self.sr = sr
        self.device = device

    def _pad_batch(self, waveforms: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad waveforms to same length within batch."""
        lengths = [w.shape[-1] for w in waveforms]
        max_len = min(max(lengths), self.max_length)

        padded = torch.zeros(len(waveforms), max_len)
        mask = torch.zeros(len(waveforms), max_len)

        for i, w in enumerate(waveforms):
            if w.dim() > 1:
                w = w.squeeze(0)
            length = min(w.shape[0], max_len)
            padded[i, :length] = w[:length]
            mask[i, :length] = 1.0

        return padded, mask

    def extract_files(
        self,
        audio_paths: List[str],
        output_dir: str,
        output_format: str = "npy",
    ) -> Dict[str, str]:
        """Extract features from list of audio files.

        Args:
            audio_paths: Paths to audio files.
            output_dir: Directory to save features.
            output_format: 'npy' or 'pt'.

        Returns:
            Dict mapping audio path to feature path.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        result_map = {}
        n_batches = (len(audio_paths) + self.batch_size - 1) // self.batch_size

        for batch_idx in tqdm(range(n_batches), desc="Batch extraction"):
            start = batch_idx * self.batch_size
            end = min(start + self.batch_size, len(audio_paths))
            batch_paths = audio_paths[start:end]

            # load audio
            waveforms = []
            valid_indices = []
            for i, path in enumerate(batch_paths):
                try:
                    wav, _ = load_audio(path, sr=self.sr)
                    waveforms.append(wav)
                    valid_indices.append(i)
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")

            if not waveforms:
                continue

            # extract per-sample (some extractors don't support true batching)
            for idx, wav in zip(valid_indices, waveforms):
                path = batch_paths[idx]
                feat = self.extractor.extract(wav)

                if isinstance(feat, torch.Tensor):
                    feat_np = feat.cpu().numpy()
                else:
                    feat_np = feat

                # save
                stem = Path(path).stem
                if output_format == "npy":
                    out_path = output_path / f"{stem}.npy"
                    np.save(str(out_path), feat_np)
                else:
                    out_path = output_path / f"{stem}.pt"
                    torch.save(torch.from_numpy(feat_np), str(out_path))

                result_map[path] = str(out_path)

        logger.info(f"Extracted features for {len(result_map)} files")
        return result_map
