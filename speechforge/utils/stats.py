"""Dataset statistics computation."""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from collections import Counter


def compute_dataset_stats(manifest_path: str) -> Dict[str, Any]:
    """Compute comprehensive statistics from a manifest file."""
    from ..io.manifest import read_manifest

    entries = read_manifest(manifest_path)
    if not entries:
        return {"error": "empty manifest"}

    durations = [float(e.get("duration", 0)) for e in entries]
    rms_values = [float(e.get("rms_db", 0)) for e in entries if "rms_db" in e]

    stats = {
        "num_segments": len(entries),
        "total_duration_sec": sum(durations),
        "total_duration_hours": sum(durations) / 3600,
        "duration": {
            "mean": float(np.mean(durations)),
            "std": float(np.std(durations)),
            "min": float(np.min(durations)),
            "max": float(np.max(durations)),
            "median": float(np.median(durations)),
            "p5": float(np.percentile(durations, 5)),
            "p95": float(np.percentile(durations, 95)),
        },
    }

    if rms_values:
        stats["rms_db"] = {
            "mean": float(np.mean(rms_values)),
            "std": float(np.std(rms_values)),
            "min": float(np.min(rms_values)),
            "max": float(np.max(rms_values)),
        }

    # source file distribution
    sources = [e.get("source_file", "") for e in entries]
    stats["num_source_files"] = len(set(sources))

    # duration histogram bins
    bins = [0, 2, 5, 10, 15, 20, 30, 60]
    hist, _ = np.histogram(durations, bins=bins)
    stats["duration_histogram"] = {
        f"{bins[i]}-{bins[i+1]}s": int(hist[i]) for i in range(len(hist))
    }

    return stats


def print_stats(stats: Dict[str, Any]):
    """Pretty print dataset statistics."""
    print(f"\nDataset Statistics")
    print(f"{'='*50}")
    print(f"  Segments:      {stats['num_segments']:,}")
    print(f"  Source files:  {stats.get('num_source_files', 'N/A'):,}")
    print(f"  Total duration: {stats['total_duration_hours']:.2f} hours")
    print()

    d = stats["duration"]
    print(f"  Duration (sec):")
    print(f"    mean={d['mean']:.2f}  std={d['std']:.2f}")
    print(f"    min={d['min']:.2f}  max={d['max']:.2f}  median={d['median']:.2f}")
    print(f"    p5={d['p5']:.2f}  p95={d['p95']:.2f}")

    if "rms_db" in stats:
        r = stats["rms_db"]
        print(f"\n  RMS dB: mean={r['mean']:.1f}  std={r['std']:.1f}")

    if "duration_histogram" in stats:
        print(f"\n  Duration distribution:")
        for bucket, count in stats["duration_histogram"].items():
            bar = "#" * min(count, 50)
            print(f"    {bucket:>10s}: {count:5d} {bar}")
