"""Manifest file I/O for various speech data formats."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Any


def read_manifest(path: str) -> List[Dict[str, Any]]:
    """Read manifest file. Supports JSONL and TSV formats."""
    path = Path(path)
    entries = []

    if path.suffix == ".jsonl" or path.suffix == ".json":
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    elif path.suffix in (".tsv", ".csv"):
        delimiter = "\t" if path.suffix == ".tsv" else ","
        with open(path) as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                # try to parse numeric fields
                parsed = {}
                for k, v in row.items():
                    try:
                        parsed[k] = float(v)
                        if parsed[k] == int(parsed[k]):
                            parsed[k] = int(parsed[k])
                    except (ValueError, TypeError):
                        parsed[k] = v
                entries.append(parsed)
    else:
        # assume whitespace-separated with header
        with open(path) as f:
            header = f.readline().strip().split()
            for line in f:
                vals = line.strip().split(maxsplit=len(header) - 1)
                if len(vals) == len(header):
                    entries.append(dict(zip(header, vals)))

    return entries


def write_manifest(
    entries: List[Dict[str, Any]],
    path: str,
    format: str = "jsonl",
):
    """Write manifest file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "jsonl":
        with open(path, "w") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    elif format == "tsv":
        if not entries:
            return
        keys = list(entries[0].keys())
        with open(path, "w") as f:
            f.write("\t".join(keys) + "\n")
            for e in entries:
                vals = [str(e.get(k, "")) for k in keys]
                f.write("\t".join(vals) + "\n")
    else:
        raise ValueError(f"Unsupported format: {format}")


def merge_manifests(paths: List[str], output: str, format: str = "jsonl"):
    """Merge multiple manifest files into one."""
    all_entries = []
    for p in paths:
        all_entries.extend(read_manifest(p))
    write_manifest(all_entries, output, format)
