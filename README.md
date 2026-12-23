<div align="center">

# `cohere-asr-mlx`

**Ultra-fast, zero-bloat Apple Silicon (MLX + Metal) speech recognition engine for Cohere Transcribe 2.0 (`nano` & `2.0`)**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report](REPORT.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/Runtime%20Deps-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`cohere-asr-mlx` is a unified, native Apple Silicon inference engine and single-command CLI (`cohere-asr`) for both **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (456M) and **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** (2.1B).

Built directly on Apple MLX and five custom Metal compute kernels—with **zero PyTorch, Transformers, SciPy, or FFmpeg runtime dependencies**—it delivers up to **135x real-time** (`nano` BF16), **91x–101x real-time** (`2.0` quantized), and **140x–400x real-time** on long-form audio via automatic sentence-boundary segmentation and batched GPU decoding.

<p align="center">
  <img src="assets/figures/pareto_frontier.png" alt="Speed-Accuracy Pareto Frontier and Bilingual Recognition Fidelity on Apple M5" width="100%" />
</p>

## Highlights

- **2 Runtime Dependencies Only**: Installs just `mlx` and `numpy` (4 packages total in a clean virtual environment: `cohere-asr-mlx`, `mlx`, `mlx-metal`, `numpy`). No PyTorch, Transformers, Torchaudio, Tokenizers, or FFmpeg required.
- **One Engine, One CLI, Preset Switching**: Switch between `nano` (456M) and `2.0` (2.1B) across BF16 / Q8 / Q8-Q6 / Q8-Q4 / Q4 presets with a single `--preset` flag.
- **Custom Apple Metal Acceleration**: 5 hand-tuned Metal kernels (fused FastConformer subsampler, tiled GLU+DWConv1d, batched cross-KV norm, and fused GPU Mel-STFT) + lean 2D compiled GQA decoder, reaching **73.3% of Apple M5's BF16 Speed-of-Light**.
- **Lossless-Quality Quantized `2.0`**: Mixed-precision `q8-q6` (`--preset 2.0`, default for 2.1B) delivers **2.14x** speedup over HF MPS (**91.2x RTFx**, **779 tok/s**), cuts memory from 4.4 GB to **2.23 GB**, preserves **100.0% top-1 logit agreement** with BF16, and warm-loads from a local pre-quantized safetensors cache in **0.10 s**.
- **Transparent Long-Audio Processing**: Pass any audio file (`.wav`, `.m4a`, `.mp3`, `.flac`, `.aac`, `.mp4` via native macOS `afconvert` / stdlib `wave`). Clips `≤ 30 s` take a zero-overhead single-utterance fast path; longer recordings are automatically split at clean inter-sentence pauses using adaptive-noise dynamic programming (0 mid-sentence cuts) and decoded concurrently on the GPU (**139x–401x RTFx**).

---

## Quick Start

### Requirements

- **Hardware**: Apple Silicon Mac (M1 / M2 / M3 / M4 / M5)
- **OS**: macOS 14+ (uses built-in `/usr/bin/afconvert` for non-WAV formats)
- **Python**: 3.11+

### Installation

Install directly as a standalone CLI tool with [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
uv tool install git+https://github.com/ninehills/cohere-transcribe-2-0-nano
```

Or install with `pip`:

```bash
pip install git+https://github.com/ninehills/cohere-transcribe-2-0-nano
```

For local development:

```bash
git clone https://github.com/ninehills/cohere-transcribe-2-0-nano.git
cd cohere-transcribe-2-0-nano
uv tool install .
```

> Model weights are downloaded automatically from Hugging Face on first run (reusing `~/.cache/huggingface/hub` if already cached, or saving to `~/.cache/cohere-asr/models` via stdlib `urllib`). Set `HF_ENDPOINT` or `HF_TOKEN` if needed.

---

## CLI Usage

```bash
# Default: Cohere Transcribe 2.0 Nano (456M BF16, 135x real-time)
cohere-asr recording.wav

# Highest bilingual accuracy: Cohere Transcribe 2.0 (2.1B Q8-Q6 default, 91x real-time, 2.2 GB RAM)
cohere-asr --preset 2.0 meeting.m4a --stats

# Specify language (en, zh, ja, fr, ...) or omit / pass 'auto' for auto-detection
cohere-asr --preset 2.0 --language zh lecture.mp3 --stats

# Clean transcript (removes filler disfluencies) + structured JSONL output
cohere-asr --preset 2.0 --mode clean --json clip1.wav clip2.m4a

# Long audio (podcasts, interviews, meetings): auto-segments at pauses & auto-batches on GPU
cohere-asr --preset 2.0 podcast_1hr.mp3 --stats

# List all available model presets and aliases
cohere-asr --list-presets
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `audio ...` | *(required)* | One or more audio files (`.wav`, `.m4a`, `.mp3`, `.flac`, `.aac`, `.mp4`). |
| `--preset` | `nano` | Preset name (`nano`, `nano-q8`, `2.0`, `2.0-bf16`, `2.0-q8`, `2.0-q8-q4`, `2.0-q4`) or local snapshot directory. |
| `--quant` | *(preset)* | Override quantization mode: `bf16`, `q8`, `q8-q6`, `q8-q4`, or `q4`. |
| `--language` | `auto` | ISO language code (`en`, `zh`, `ja`, etc.) or `auto` for automatic language detection. |
| `--mode` | `verbatim` | Transcript style: `verbatim` (exact speech) or `clean` (disfluencies removed). |
| `--max-new-tokens` | `256` | Maximum generated tokens per audio chunk. |
| `--json` | `false` | Emit structured JSON Lines (text, duration, stage timings, RTFx, chunk count). |
| `--stats` | `false` | Print load time, wall time, RTFx, and chunk count summary to `stderr`. |

---

## Model Presets

| Preset | Model | Quantization | Active RAM | Warm Load | Single-Utt RTFx | EN WER | ZH CER | Recommended Use |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nano` *(default)* | `2.0-nano` (456M) | BF16 (lossless) | 0.89 GB | 0.08 s | **135.2x** | 3.99% | 8.37% | Ultra-low-latency short/long audio |
| `nano-q8` | `2.0-nano` (456M) | Q8 | ~0.50 GB | 0.06 s | — | — | — | Minimal memory footprint |
| **`2.0`** *(recommended)* | `2.0` (2.1B) | **Q8-Q6** (`Enc Q8 + Dec Q6`) | 2.23 GB | 0.10 s | **91.2x** | **3.31%** | **5.95%** | **Best quality-speed sweet spot** (`top-1 = 1.0`) |
| `2.0-bf16` | `2.0` (2.1B) | BF16 (lossless) | 4.26 GB | 0.38 s | 55.2x | 3.27% | 5.86% | Exact reference precision |
| `2.0-q8` | `2.0` (2.1B) | Q8 (`Enc Q8 + Dec Q8`) | 2.27 GB | 0.10 s | 81.0x | **3.23%** | 5.93% | Conservative near-lossless quantization |
| `2.0-q8-q4` | `2.0` (2.1B) | Q8-Q4 (`Enc Q8 + Dec Q4`) | 2.20 GB | 0.10 s | **101.4x** | 3.35% | 6.06% | Fastest 2.1B decoding (1,024 tok/s) |
| `2.0-q4` | `2.0` (2.1B) | Q4 (`Enc Q4 + Dec Q4`) | **1.28 GB** | **0.07 s** | 100.4x | 3.39% | 6.02% | 8 GB / 16 GB Macs with tight RAM |

> Quantized weights are automatically quantized once on first use and cached atomically as safetensors under `~/.cache/cohere-asr/quantized/` for ~0.1 s subsequent startups.

---

## Python API

```python
from cohere_asr_opt import CohereTranscribeEngine

# Load any preset ("nano", "2.0", "2.0-q8", "2.0-q8-q4", "2.0-q4", "2.0-bf16")
engine = CohereTranscribeEngine(preset="2.0")

# Transcribe any short or long audio file (WAV, M4A, MP3, FLAC, ...)
result, duration_s = engine.transcribe_file("meeting.m4a", language="auto")
print(result.text)
print(f"Duration: {duration_s:.1f}s | Wall: {result.total_ms:.1f}ms | Chunks: {result.num_chunks}")

# Or transcribe an in-memory 16kHz float32 mono NumPy waveform
# result = engine.transcribe_waveform(waveform_f32, language="en", transcript_mode="verbatim")
```

---

## Architecture & Performance

<p align="center">
  <img src="assets/figures/architecture.png" alt="Unified Apple Silicon MLX and Metal Inference Architecture" width="100%" />
</p>

<p align="center">
  <img src="assets/figures/sol_and_scaling.png" alt="Stage-Level Wall-Time Decomposition and Long-Audio Auto-Batching Scaling" width="100%" />
</p>

### Benchmarks on Apple M5 (10-Core GPU, 32 GB Unified Memory)

Evaluated on **240 duration-stratified utterances** from Google FLEURS (`120 en_us` + `120 cmn_hans_cn`, 43.4 minutes of audio, greedy `verbatim` decoding, single-concurrency `B=1`):

| Model / Backend | EN WER | ZH CER | 16-Sample `top-1` | Active Mem | RTFx | Decode tok/s | Speedup vs HF MPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nano` HF Transformers MPS `bf16` | 3.95% | 8.40% | ref | ~1.00 GB | 93.85x | 490 | 1.00x |
| **`nano` MLX `bf16`** *(this repo)* | **3.99%** | **8.37%** | **1.0000** | 0.89 GB | **135.20x** | **678** | **1.44x** |
| `2.0` HF Transformers MPS `bf16` | 3.31% | 5.86% | ref | ~4.40 GB | 42.66x | 285 | 1.00x |
| `2.0-bf16` MLX `bf16` | 3.27% | 5.86% | 1.0000 | 4.26 GB | 55.22x | 361 | 1.29x |
| `2.0-q8` MLX (`Enc Q8 + Dec Q8`) | **3.23%** | 5.93% | 1.0000 | 2.27 GB | 81.02x | 634 | 1.90x |
| **`2.0` MLX `q8-q6`** *(default)* | **3.31%** | **5.95%** | **1.0000** | 2.23 GB | **91.16x** | **779** | **2.14x** |
| `2.0-q8-q4` MLX (`Enc Q8 + Dec Q4`) | 3.35% | 6.06% | 0.9971 | 2.20 GB | **101.40x** | **1,024** | **2.38x** |
| `2.0-q4` MLX (`Enc Q4 + Dec Q4`) | 3.39% | 6.02% | 0.9928 | **1.28 GB** | 100.42x | 1,025 | 2.35x |

### Long-Audio Auto-Segmentation & Batched GPU Decoding

On stitched multi-sentence FLEURS streams (**149.5 s EN** → 7 chunks; **205.8 s ZH** → 8 chunks), the pure-NumPy adaptive-noise DP segmenter runs in `< 3 ms` per 10 minutes of audio, places **100% of cuts inside real inter-sentence pauses** (0 mid-sentence cuts, even under `-40 dB` continuous background noise), and automatically batches decoder chunks on GPU (`B ≤ 8` for `2.0`, `B ≤ 12` for `nano`) with **8/8 exact token parity** vs sequential decoding:

| Preset | Stream | Sequential Chunks | Auto-Batched GPU | E2E / Decoder Speedup | Error Rate (Long Stream) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`2.0` (`q8-q6`)** | EN 149.5 s (7 chunks) | 102.4x (1.46 s) | **145.9x (1.03 s)** | **1.42x / 3.38x** | **1.80%–2.10%** WER |
| **`2.0` (`q8-q6`)** | ZH 205.8 s (8 chunks) | 92.4x (2.23 s) | **138.6x (1.49 s)** | **1.50x / 3.28x** | **4.54%–4.88%** CER |
| `2.0-q8-q4` | EN 149.5 s (7 chunks) | 113.1x (1.32 s) | **152.3x (0.98 s)** | **1.35x / 3.03x** | **1.50%** WER |
| **`nano` (`bf16`)** | EN 149.5 s (7 chunks) | 147.6x (1.01 s) | **400.6x (0.37 s)** | **2.71x / 5.14x** | 3.90% WER |
| **`nano` (`bf16`)** | ZH 205.8 s (8 chunks) | 128.5x (1.60 s) | **360.5x (0.57 s)** | **2.81x / 4.45x** | 7.91% CER |

For full Speed-of-Light derivations, Apple M5 hardware microbenchmarks, per-iteration ablations, and verified dead ends, see the **[Technical Report (`REPORT.md`)](REPORT.md)**.

---

## Reproducing Benchmarks

Install the optional evaluation dependencies (`transformers`, `torch`, `jiwer`, `soundfile`, etc.) to run the frozen verification and benchmarking suite:

```bash
uv sync --extra eval
.venv/bin/python sre/check/verify.py --skip-full-asr   # Fast 16-sample teacher-forced logit parity check
.venv/bin/python sre/check/verify.py                   # Full 240-utterance EN WER + ZH CER verification
.venv/bin/python sre/bench/run.py --repeats 5          # Authoritative 5-run benchmark
```

---

## Acknowledgments & License

- **Code License**: Released under the [MIT License](LICENSE).
- **Model Weights**: [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) are developed by **Cohere Labs** and distributed under the Apache 2.0 License.
- **Framework**: Powered by [Apple MLX](https://github.com/ml-explore/mlx).
