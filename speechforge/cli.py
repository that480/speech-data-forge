"""Command-line interface for SpeechDataForge."""

import argparse
import logging
import sys

from .utils.config import load_config
from .pipeline import ForgeDataPipeline


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="SpeechDataForge - data preprocessing for speech codec training"
    )
    subparsers = parser.add_subparsers(dest="command")

    # process command
    proc = subparsers.add_parser("process", help="Process audio directory")
    proc.add_argument("input_dir", help="Input audio directory")
    proc.add_argument("output_dir", help="Output directory")
    proc.add_argument("-c", "--config", help="Config YAML file")
    proc.add_argument("--sr", type=int, default=16000, help="Sample rate")
    proc.add_argument("--no-shards", action="store_true", help="Save individual files")
    proc.add_argument("--shard-size", type=int, default=1000)
    proc.add_argument("-v", "--verbose", action="store_true")

    # info command
    info = subparsers.add_parser("info", help="Show manifest info")
    info.add_argument("manifest", help="Path to manifest file")

    # stats command
    stats_parser = subparsers.add_parser("stats", help="Compute dataset statistics")
    stats_parser.add_argument("manifest", help="Path to manifest file")
    stats_parser.add_argument("-o", "--output", help="Save stats to JSON file")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "process":
        setup_logging(args.verbose)
        if args.config:
            config = load_config(args.config)
        else:
            from .utils.config import Config
            config = Config({"sample_rate": args.sr})

        pipeline = ForgeDataPipeline(config)
        stats = pipeline.process_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            use_shards=not args.no_shards,
            shard_size=args.shard_size,
        )
        print(f"\nProcessing complete:")
        print(f"  Files processed: {stats['total_files']}")
        print(f"  Segments created: {stats['total_segments']}")
        print(f"  Files skipped:    {stats['skipped_files']}")

    elif args.command == "stats":
        from .utils.stats import compute_dataset_stats, print_stats
        import json
        stats = compute_dataset_stats(args.manifest)
        print_stats(stats)
        if args.output:
            with open(args.output, "w") as f:
                json.dump(stats, f, indent=2)
            print(f"\nStats saved to {args.output}")

    elif args.command == "info":
        from .io.manifest import read_manifest
        entries = read_manifest(args.manifest)
        total_dur = sum(float(e.get("duration", 0)) for e in entries)
        print(f"Manifest: {args.manifest}")
        print(f"  Entries: {len(entries)}")
        print(f"  Total duration: {total_dur:.1f}s ({total_dur/3600:.2f}h)")
        if entries:
            durations = [float(e.get("duration", 0)) for e in entries]
            print(f"  Avg duration: {sum(durations)/len(durations):.2f}s")
            print(f"  Min: {min(durations):.2f}s  Max: {max(durations):.2f}s")


if __name__ == "__main__":
    main()
