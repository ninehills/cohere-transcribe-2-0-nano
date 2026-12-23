# Unified Engine & Model Comparison: `cohere-transcribe-2.0-nano` vs `cohere-transcribe-2.0`

## 1. Distribution & Unified CLI (`cohere-asr-mlx`)

- **Runtime dependencies**: **`mlx` + `numpy` ONLY** (4 packages total in an isolated venv: `cohere-asr-mlx`, `mlx`, `mlx-metal`, `numpy`).
- **Audio & Tokenizer**: stdlib `wave` + macOS `/usr/bin/afconvert` (`.wav/.m4a/.mp3/.aac/.flac/.mp4`) and pure-Python `SimpleTokenizer` (`240/240` exact decode parity vs HF `tokenizers` on both models).
- **Automatic Long-Audio Pipeline**: `<= 30s` uses zero-overhead `B=1` fast path; `> 30s` runs pure-NumPy adaptive-noise DP pause segmentation (`2.76 ms` for 10 min audio, 0 mid-sentence cuts) + automatic batched concurrent GPU decoding (`B <= 8` for `2.0`, `B <= 12` for `nano`) with exact `cross_mask` (`8/8` exact token parity vs sequential `B=1`).

## 2. Single-Concurrency Comparison (Apple M5, 240 EN+ZH FLEURS Utterances, 2,606.66s Audio)

| Model / Mode | EN WER | ZH CER | Avg Err | 16-samp `top1` | Active Mem | Warm Load | RTFx | Pure Dec tok/s | vs HF MPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nano` HF MPS `bf16` (Baseline) | 3.949% | 8.396% | 6.172% | ref | ~1.0 GB | ~2.5 s | 93.85x | 490 | 1.00x |
| **`nano` MLX `bf16`** (default preset) | **3.986%** | **8.374%** | **6.180%** | **1.0000** | 0.89 GB | **0.08 s** | **135.20x** | **678** | **1.44x** |
| `2.0` HF MPS `bf16` (Baseline) | 3.310% | 5.862% | 4.586% | ref | ~4.4 GB | 4.75 s | 42.66x | 285 | 1.00x |
| `2.0-bf16` MLX `bf16` | 3.272% | 5.862% | 4.567% | 1.0000 | 4.26 GB | 0.38 s | 55.22x | 361 | 1.29x |
| **`2.0-q8`** MLX (`Enc Q8 + Dec Q8`) | **3.234%** | **5.928%** | **4.581%** | **1.0000** | 2.27 GB | **0.10 s** | **81.02x** | 634 | **1.90x** |
| **`2.0`** MLX **`q8-q6`** (default preset) | **3.310%** | **5.950%** | **4.630%** | **1.0000** | 2.23 GB | **0.10 s** | **91.16x** | **779** | **2.14x** |
| **`2.0-q8-q4`** MLX (`Enc Q8 + Dec Q4`) | 3.347% | 6.060% | 4.704% | 0.9971 | 2.20 GB | **0.10 s** | **101.40x** | **1,024** | **2.38x** |
| **`2.0-q4`** MLX (`Enc Q4 + Dec Q4`) | 3.385% | 6.016% | 4.700% | 0.9928 | **1.28 GB** | **0.07 s** | **100.42x** | **1,025** | **2.35x** |

*(Quantized single-utt RTFx measured unthrottled on identical 48-utterance 524s slice matching BF16 `55.22x`; EN WER, ZH CER, and 16-sample logits measured on full 240 utterances.)*

## 3. Long-Audio Smart Segmentation & Auto-Batched Concurrent Recognition

Stitched real FLEURS multi-sentence streams (**EN 149.5s / 16 sentences -> 7 chunks**; **ZH 205.8s / 16 sentences -> 8 chunks**):
- **Cut Accuracy**: **100%** of DP cut points landed cleanly inside real inter-sentence pauses (`>= 380 ms`, **0 mid-sentence cuts**), both on clean pauses and with `-40 dB` continuous background noise.
- **Batched vs Sequential Parity**: **8/8** exact token & text match across all tested presets (`nano`, `2.0`, `2.0-bf16`, `2.0-q8-q4`).

| Preset | Stream | Seq Chunks RTFx | Auto-Batched RTFx | E2E / Dec Speedup | Indiv Err -> Long Err |
| --- | --- | ---: | ---: | ---: | --- |
| **`2.0` (`q8-q6`)** | EN 149.5s (7 chunks) | 102.4x (1.46s) | **145.9x (1.03s)** | **1.42x / 3.38x** | 2.70% -> **1.80–2.10%** |
| **`2.0` (`q8-q6`)** | ZH 205.8s (8 chunks) | 92.4x (2.23s) | **138.6x (1.49s)** | **1.50x / 3.28x** | 4.54% -> **4.54–4.88%** |
| **`2.0-q8-q4`** | EN 149.5s (7 chunks) | 113.1x (1.32s) | **152.3x (0.98s)** | **1.35x / 3.03x** | 2.10% -> **1.50%** |
| **`2.0-q8-q4`** | ZH 205.8s (8 chunks) | 104.5x (1.97s) | **144.0x (1.43s)** | **1.38x / 2.78x** | 4.54% -> **4.88%** |
| **`nano` (`bf16`)** | EN 149.5s (7 chunks) | 147.6x (1.01s) | **400.6x (0.37s)** | **2.71x / 5.14x** | 3.60% -> **3.90%** |
| **`nano` (`bf16`)** | ZH 205.8s (8 chunks) | 128.5x (1.60s) | **360.5x (0.57s)** | **2.81x / 4.45x** | 7.58% -> **7.91%** |
