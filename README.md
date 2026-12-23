<img src="assets/icon.svg" width="64" height="64" alt="">

# cohere-asr-mlx

Minimal-dependency native Apple Silicon (MLX + custom Metal kernels) inference engine and unified CLI for **Cohere Transcribe 2.0** (`nano` 456M and `2.0` 2.1B).

## Highlights

- **Ultra-minimal distribution (2 direct dependencies)**: requires only `mlx` and `numpy` (4 packages total in a fresh venv: `cohere-asr-mlx`, `mlx`, `mlx-metal`, `numpy`). Zero `torch`, `transformers`, `tokenizers`, `scipy`, `soundfile`, or `librosa` at runtime.
- **Any audio format on macOS**: fast zero-subprocess stdlib `wave` path for 16 kHz PCM WAV + native macOS `/usr/bin/afconvert` fallback for `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.mp4`, and arbitrary sample rates.
- **Unified engine & single CLI**: one command (`cohere-asr`) with automatic model presets (`nano`, `nano-q8`, `2.0`, `2.0-bf16`, `2.0-q8`, `2.0-q8-q4`, `2.0-q4`), automatic pre-quantized safetensors caching (`~0.10s` warm reload), and offline Hugging Face cache resolution.
- **Smart sentence-boundary segmentation + automatic batched GPU decoding**: audio `> 30s` is automatically segmented via pure-NumPy adaptive-noise DP pause detection (zero mid-sentence cuts) and decoded concurrently across GPU micro-batches (`B <= 8` for `2.0`, `B <= 12` for `nano`).

## Install & Distribution

```bash
# Install directly as a standalone CLI tool (only mlx + numpy)
uv tool install .
# or build a distributable wheel
uv build --wheel --out-dir dist
pip install dist/cohere_asr_mlx-0.2.0-py3-none-any.whl
```

## Usage

```bash
# List presets
cohere-asr --list-presets

# Recommended default: Cohere Transcribe 2.0 (2.1B, q8-q6, ~91x short / ~145x long audio, 2.2 GB RAM)
cohere-asr --preset 2.0 recording.m4a --language auto --stats

# Max speed 2.0 (q8-q4, ~101x short / ~152x long audio) or ultra-compact 1.28 GB RAM (q4)
cohere-asr --preset 2.0-q8-q4 podcast.mp3 --language zh --json
cohere-asr --preset 2.0-q4 meeting.wav --language en

# Fast lightweight nano (456M BF16, ~135x short / ~400x long audio, <1.5 GB RAM)
cohere-asr --preset nano clip.wav --language en --mode clean
```

## Benchmarks (Apple M5, 240 Bilingual FLEURS Utterances)

See [sre/REPORT.md](sre/REPORT.md) and [sre/COMPARISON_REPORT.md](sre/COMPARISON_REPORT.md) for full Speed-of-Light analysis, experiment ledger, quantization sweep, and long-audio concurrent benchmarks.
