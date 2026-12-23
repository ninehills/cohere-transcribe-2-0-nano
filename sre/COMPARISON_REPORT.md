# Unified Engine & Model Comparison: `cohere-transcribe-2.0-nano` vs `cohere-transcribe-2.0`

## 1. Unified Inference Engine & Single CLI

Both `CohereLabs/cohere-transcribe-2.0-nano` (456M) and `CohereLabs/cohere-transcribe-2.0` (2.1B) share a single, zero-PyTorch native Apple MLX BF16 inference engine (`src/cohere_asr_opt/`) with config-driven custom Apple Metal kernels and preset loading:

- **Single CLI**: `./bin/cohere-asr` (or `PYTHONPATH=src .venv/bin/python -m cohere_asr_opt`)
- **Presets (`src/cohere_asr_opt/presets.py`)**:
  - `--preset nano` -> `CohereLabs/cohere-transcribe-2.0-nano` (24L×768 FastConformer + 4L×1024 GQA Decoder, 512 MB Metal cache cap)
  - `--preset 2.0` -> `CohereLabs/cohere-transcribe-2.0` (48L×1280 FastConformer + 8L×1024 GQA Decoder, 512 MB Metal cache cap)

### Quick Usage Examples

```bash
# List presets
./bin/cohere-asr --list-presets

# Transcribe with nano (fastest, ~135x real-time)
./bin/cohere-asr --preset nano data/eval_bilingual/audio/fleurs_zh_000.wav --language zh --stats

# Transcribe with 2.0 (highest accuracy, ~56x real-time)
./bin/cohere-asr --preset 2.0 data/eval_bilingual/audio/fleurs_en_000.wav --language auto --mode clean --json
```

## 2. Side-by-Side Comparison on Apple M5 (240 Bilingual FLEURS Utterances, 2,606.66s Audio, `batch_size=1`, BF16)

### Accuracy & Numerical Fidelity

| Metric | `2.0-nano` (HF MPS) | `2.0-nano` (Unified MLX) | `2.0` (HF MPS) | `2.0` (Unified MLX) | `2.0` vs `nano` Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active ASR Params | 442.5 M | 442.5 M | 2,124.3 M | 2,124.3 M | 4.80x |
| **English WER** (120 utts, 2,659 words) | 3.949% | **3.986%** (`+0.037`) | 3.310% | **3.272%** (`-0.038`) | **-0.714 pts (-17.9% rel.)** |
| **Chinese CER** (120 utts, 4,538 chars) | 8.396% | **8.374%** (`-0.022`) | 5.862% | **5.862%** (`0.000`) | **-2.512 pts (-30.0% rel.)** |
| **Bilingual Avg Error** | 6.172% | **6.180%** | 4.586% | **4.567%** | **-1.613 pts (-26.1% rel.)** |
| Teacher-Forced `mean_kl` (16 clips) | 0.0 (ref) | **2.54e-4** | 0.0 (ref) | **8.10e-5** | — |
| Teacher-Forced `top1_agreement` | 1.0000 | **1.0000** (709/709) | 1.0000 | **1.0000** (692/692) | — |

### Single-Concurrency Performance (`batch_size=1`, Apple M5 10-Core GPU, 32 GB Unified Memory)

| Metric | `2.0-nano` HF MPS | `2.0-nano` Unified MLX | `2.0` HF MPS | `2.0` Unified MLX |
| --- | ---: | ---: | ---: | ---: |
| **Throughput (RTFx, median)** | 93.851x | **135.199x** (**+44.1%**) | 42.662x | **55.223x** (Run 1: **56.222x**, **+31.8%**) |
| **Achievable BF16 SOL (RTFx)** | 184.49x | 184.49x | 82.14x | 82.14x |
| **% of Achievable BF16 SOL** | 50.9% | **73.3%** | 51.9% | **67.2% (68.4% cool)** |
| Total Wall Time (240 utts / 43.4 min audio) | 27.775 s | **19.280 s** | 61.101 s | **47.202 s** (Run 1: **46.364 s**) |
| Utterance Latency (mean / p50 / p99) | 115.7 / 107.3 / 275.6 ms | **80.3 / 74.3 / 198.3 ms** | 254.6 / 237.4 / 562.2 ms | **193.2 / 178.8 / 439.8 ms** |
| Stage: Preprocessing (`prep_s`) | 0.887 s | **0.168 s** (**5.3x**) | 0.905 s | **0.150 s** (**6.0x**) |
| Stage: Encoder + Cross-KV (`enc_s`) | 7.028 s | **4.343 s** (**1.62x**) | 24.108 s | **17.832 s** (**1.35x**) |
| Stage: Decoder (`dec_s` / `tok/s`) | 20.977 s (`490 tok/s`) | **15.157 s (`678 tok/s`)** | 35.997 s (`285 tok/s`) | **28.443 s (`361 tok/s`)** |
| Cold Model Load Time | ~2.5 s | **~0.25 s** | 4.745 s | **0.459 s** (**10.3x**) |
| Active Unified Memory (+ Cache) | ~1.0 GB | **~0.9 GB (+0.5 GB cap)** | ~4.4 GB | **~4.3 GB (+0.5 GB cap)** |
| Runtime Dependencies | PyTorch + Transformers | **MLX + NumPy + Tokenizers** | PyTorch + Transformers | **MLX + NumPy + Tokenizers** |

## 3. Practical Tradeoff Takeaway

- **Choose `--preset nano`** when latency or power/memory budget dominates: **2.45x faster** than `2.0` (`135.2x` vs `55.2x` RTFx, `74 ms` p50 per ~10s clip, `< 1.5 GB` total memory) with strong English accuracy (`3.99%` WER).
- **Choose `--preset 2.0`** when transcription accuracy (especially **Mandarin Chinese**, punctuation, and foreign proper nouns) matters most: cuts Chinese CER by **30.0% relative** (`8.37% -> 5.86%`) and English WER by **17.9% relative** (`3.99% -> 3.27%`), while still running at **56x real-time** (`179 ms` p50 per ~10s clip) with `0.46s` cold startup on Apple M5!
