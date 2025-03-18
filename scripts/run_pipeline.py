#!/usr/bin/env python3
"""Example script: process a dataset with SpeechDataForge."""

import argparse
import logging
from pathlib import Path

from speechforge.utils.config import load_config
from speechforge.pipeline import ForgeDataPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input audio dir")
    parser.add_argument("--output", required=True, help="Output dir")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--shard-size", type=int, default=500)
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = ForgeDataPipeline(config)

    logger.info(f"Input: {args.input}")
    logger.info(f"Output: {args.output}")

    stats = pipeline.process_directory(
        input_dir=args.input,
        output_dir=args.output,
        shard_size=args.shard_size,
    )

    print(f"\n{'='*40}")
    print(f"Processing Summary")
    print(f"{'='*40}")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
