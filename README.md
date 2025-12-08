# SpeechDataForge 🔧 — data prep for speech codec training

Preprocessing toolkit for building training datasets for speech codecs and speech language models. Handles the tedious parts: segmentation, VAD, normalization, feature extraction, and sharding into WebDataset format.

## Why?

Training speech codecs (EnCodec, SpeechTokenizer, etc.) or speech LMs (VALL-E, SoundStorm) requires carefully prepared audio data. Most projects cobble together ad-hoc scripts for this. SpeechDataForge provides a unified, config-driven pipeline so you can focus on the model instead.

## Install & Run

```bash
pip install -e .

# Process a dataset
speechforge process /path/to/audio /path/to/output --config configs/default.yaml

# Check stats
speechforge stats /path/to/output/metadata.jsonl
```

## Configuration

All processing is controlled by YAML configs. See `configs/` for examples.

```yaml
sample_rate: 16000

segmenter:
  method: vad          # "fixed" or "vad"
  vad_method: silero   # "energy" or "silero"
  max_segment_sec: 20.0
  min_segment_sec: 2.0

normalizer:
  target_db: -23.0
  highpass_freq: 70.0

filter:
  min_duration: 2.0
  max_duration: 20.0

features:
  mel:
    n_fft: 400
    hop_length: 160
    n_mels: 80
  hubert:
    model_name: facebook/hubert-base-ls960
    layer: -1
```

Pre-built configs: `default.yaml`, `librispeech.yaml`, `aishell.yaml`, `wenetspeech.yaml`.

## Features

- **Segmentation**: Fixed-length or VAD-based (energy / Silero VAD)
- **Normalization**: Loudness normalization, high-pass filtering, clipping detection
- **Feature extraction**: Mel, HuBERT, WavLM, Whisper encoder features
- **Codec tokenization**: EnCodec tokens, HuBERT + k-means discrete units
- **Speaker embeddings**: ECAPA-TDNN speaker vectors
- **Output formats**: WebDataset tar shards, individual files, JSONL/TSV manifests
- **Parallel processing**: Multi-worker processing with thread/process pools
- **Batch GPU extraction**: Efficient GPU-accelerated feature extraction

## Examples

Process LibriSpeech:
```bash
bash scripts/prepare_librispeech.sh ./data ./processed/librispeech
```

Custom pipeline in Python:
```python
from speechforge import ForgeDataPipeline, load_config

config = load_config("configs/default.yaml")
pipeline = ForgeDataPipeline(config)

stats = pipeline.process_directory(
    input_dir="./my_audio",
    output_dir="./processed",
    shard_size=500,
)
print(f"Created {stats['total_segments']} segments")
```

Extract features in batch:
```python
from speechforge.processors.batch_extractor import BatchFeatureExtractor

extractor = BatchFeatureExtractor(
    extractor_name="hubert",
    batch_size=32,
    device="cuda",
)
extractor.extract_files(audio_paths, output_dir="./features")
```

## Output Structure

```
output/
├── shards/
│   ├── shard-000000.tar
│   ├── shard-000001.tar
│   └── ...
├── metadata.jsonl
└── manifest.tsv
```

Each tar shard contains:
- `{id}.flac` — audio segment
- `{id}.json` — metadata
- `{id}.mel.npy` — mel features (if configured)
- `{id}.hubert.npy` — HuBERT features (if configured)

## License

MIT
