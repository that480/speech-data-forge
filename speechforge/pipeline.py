"""Main data processing pipeline."""

import logging
import torch
from pathlib import Path
from typing import List, Optional, Dict
from tqdm import tqdm

from .utils.audio import load_audio, save_audio, compute_rms
from .utils.config import Config
from .processors.segmenter import create_segmenter, AudioSegment
from .processors.normalizer import AudioNormalizer, AudioFilter
from .processors.feature_extractor import create_extractor
from .processors.metadata import MetadataCollector, SegmentMeta
from .io.shard_writer import ShardWriter
from .io.manifest import write_manifest
from .processors.parallel import parallel_map

import numpy as np

logger = logging.getLogger(__name__)


class ForgeDataPipeline:
    """End-to-end data processing pipeline for speech codec training."""

    def __init__(self, config: Config):
        self.config = config
        self.sr = config.get("sample_rate", 16000)

        # init components
        seg_cfg = config.get("segmenter", Config({"method": "fixed", "segment_sec": 10.0}))
        self.segmenter = create_segmenter(
            method=seg_cfg.get("method", "fixed"),
            sr=self.sr,
            segment_sec=seg_cfg.get("segment_sec", 10.0),
            overlap_sec=seg_cfg.get("overlap_sec", 0.0),
            min_segment_sec=seg_cfg.get("min_segment_sec", 1.0),
        )

        norm_cfg = config.get("normalizer", Config({}))
        self.normalizer = AudioNormalizer(
            target_sr=self.sr,
            target_db=norm_cfg.get("target_db", -23.0),
            highpass_freq=norm_cfg.get("highpass_freq", 70.0),
        )

        filter_cfg = config.get("filter", Config({}))
        self.audio_filter = AudioFilter(
            min_duration=filter_cfg.get("min_duration", 1.0),
            max_duration=filter_cfg.get("max_duration", 30.0),
            sr=self.sr,
        )

        # feature extractors
        self.extractors = {}
        feat_cfg = config.get("features", None)
        if feat_cfg:
            feat_dict = feat_cfg.to_dict() if isinstance(feat_cfg, Config) else feat_cfg
            for name, params in feat_dict.items():
                if isinstance(params, Config):
                    params = params.to_dict()
                self.extractors[name] = create_extractor(name, **params)

        self.metadata = MetadataCollector()

    def process_file(self, audio_path: str) -> List[AudioSegment]:
        """Process single audio file through pipeline."""
        waveform, sr = load_audio(audio_path, sr=self.sr)
        waveform = self.normalizer.normalize(waveform, sr)

        segments = self.segmenter.segment(waveform, source_path=audio_path)

        valid_segments = []
        for seg in segments:
            if self.audio_filter.is_valid(seg.waveform):
                valid_segments.append(seg)

        return valid_segments

    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        extensions: List[str] = None,
        use_shards: bool = True,
        shard_size: int = 1000,
        num_workers: int = 1,
    ):
        """Process all audio files in a directory."""
        if extensions is None:
            extensions = [".wav", ".flac", ".mp3", ".ogg"]

        input_path = Path(input_dir)
        audio_files = []
        for ext in extensions:
            audio_files.extend(input_path.rglob(f"*{ext}"))
        audio_files = sorted(audio_files)

        logger.info(f"Found {len(audio_files)} audio files in {input_dir}")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # setup writer
        writer = None
        if use_shards:
            writer = ShardWriter(
                output_dir=str(output_path / "shards"),
                shard_size=shard_size,
                sr=self.sr,
            )

        segment_dir = output_path / "segments"
        total_segments = 0
        skipped = 0

        for audio_file in tqdm(audio_files, desc="Processing"):
            try:
                segments = self.process_file(str(audio_file))
            except Exception as e:
                logger.warning(f"Failed to process {audio_file}: {e}")
                skipped += 1
                continue

            for seg in segments:
                seg_id = MetadataCollector.generate_id(
                    str(audio_file), seg.start_time, seg.end_time
                )

                # extract features
                features = {}
                feat_arrays = {}
                for feat_name, extractor in self.extractors.items():
                    feat = extractor.extract(seg.waveform)
                    if isinstance(feat, torch.Tensor):
                        feat = feat.cpu().numpy()
                    feat_arrays[feat_name] = feat

                # compute rms
                rms = compute_rms(seg.waveform)
                rms_db = float(20 * np.log10(rms + 1e-8))

                meta = SegmentMeta(
                    segment_id=seg_id,
                    source_file=str(audio_file.relative_to(input_path)),
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    duration=seg.duration,
                    sr=self.sr,
                    num_samples=seg.num_samples,
                    rms_db=rms_db,
                    features=None,
                )

                if writer is not None:
                    writer.write(
                        key=seg_id,
                        waveform=seg.waveform,
                        metadata=meta.to_dict(),
                        features=feat_arrays if feat_arrays else None,
                    )
                else:
                    # save individual files
                    seg_path = segment_dir / f"{seg_id}.flac"
                    save_audio(seg.waveform, seg_path, self.sr)
                    meta.features = {"audio": str(seg_path)}

                self.metadata.add(meta)
                total_segments += 1

        if writer is not None:
            writer.close()

        # save metadata
        self.metadata.save_jsonl(str(output_path / "metadata.jsonl"))
        self.metadata.save_manifest(str(output_path / "manifest.tsv"))

        logger.info(
            f"Done: {total_segments} segments from {len(audio_files)} files "
            f"({skipped} skipped)"
        )

        return {
            "total_files": len(audio_files),
            "total_segments": total_segments,
            "skipped_files": skipped,
        }
