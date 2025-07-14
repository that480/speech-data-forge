#!/bin/bash
# Prepare LibriSpeech for codec training
# Downloads, extracts, and processes with SpeechDataForge

set -e

DATA_ROOT="${1:-./data}"
OUTPUT_DIR="${2:-./processed/librispeech}"

echo "=== LibriSpeech Preparation ==="
echo "Data root: $DATA_ROOT"
echo "Output: $OUTPUT_DIR"

# Download (train-clean-100 subset)
if [ ! -d "$DATA_ROOT/LibriSpeech" ]; then
    echo "Downloading LibriSpeech train-clean-100..."
    mkdir -p "$DATA_ROOT"
    wget -P "$DATA_ROOT" https://www.openslr.org/resources/12/train-clean-100.tar.gz
    tar -xzf "$DATA_ROOT/train-clean-100.tar.gz" -C "$DATA_ROOT"
fi

# Process
echo "Processing with SpeechDataForge..."
python -m speechforge.cli process \
    "$DATA_ROOT/LibriSpeech/train-clean-100" \
    "$OUTPUT_DIR" \
    --config configs/librispeech.yaml \
    --shard-size 500

# Stats
echo ""
echo "Computing statistics..."
python -m speechforge.cli stats "$OUTPUT_DIR/metadata.jsonl"

echo ""
echo "Done! Output in $OUTPUT_DIR"
