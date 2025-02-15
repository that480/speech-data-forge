"""Metadata generation for processed audio segments."""

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class SegmentMeta:
    """Metadata for a single audio segment."""
    segment_id: str
    source_file: str
    start_time: float
    end_time: float
    duration: float
    sr: int
    num_samples: int
    rms_db: float
    features: Dict[str, str] = None  # feature_name -> path

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class MetadataCollector:
    """Collect and manage metadata for processed segments."""

    def __init__(self):
        self.entries: List[SegmentMeta] = []

    def add(self, meta: SegmentMeta):
        self.entries.append(meta)

    def __len__(self):
        return len(self.entries)

    def save_jsonl(self, path: str):
        """Save metadata as JSONL file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for entry in self.entries:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def save_manifest(self, path: str):
        """Save as tab-separated manifest (compatible with fairseq)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            # header
            f.write("id\taudio_path\tduration\tn_samples\n")
            for entry in self.entries:
                audio_path = entry.features.get("audio", entry.source_file) if entry.features else entry.source_file
                f.write(f"{entry.segment_id}\t{audio_path}\t{entry.duration:.4f}\t{entry.num_samples}\n")

    @staticmethod
    def generate_id(source: str, start: float, end: float) -> str:
        """Generate deterministic segment ID."""
        raw = f"{source}:{start:.6f}:{end:.6f}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]
