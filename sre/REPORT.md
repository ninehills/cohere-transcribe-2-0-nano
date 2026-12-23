# SRE Optimization Report: `CohereLabs/cohere-transcribe-2.0-nano` on Apple M5

## 1. Executive Summary

- **Target Model**: `CohereLabs/cohere-transcribe-2.0-nano` (`d99838e261282b5198596c33d7a106ca66230ff0`, 455.95M total / 442.50M active ASR params, BF16)
- **Hardware**: Apple M5 (10-core CPU, 10-core GPU with Metal 4 Neural Accelerators, 32 GB Unified Memory, macOS 27.2.1)
- **Workload**: Single-concurrency (`batch_size=1`), greedy decoding (`verbatim`), Google FLEURS bilingual 240-utterance eval set (`120 en_us` + `120 cmn_hans_cn`, 2,606.66s total audio, ~10,280 generated tokens)
- **Measured Achievable BF16 SOL**: **184.49x RTFx** (`14.13 s`: Encoder `1.82 s` [12.9%] + Decoder `12.31 s` [87.1%, `835.3 tok/s`]; based on measured `128.43 GB/s` unified memory bandwidth and `14.02 TFLOP/s` BF16 dense GEMM)
- **Result**: End-to-end single-concurrency throughput improved from **93.851x RTFx** (`27.775 s`, HF Transformers MPS BF16 baseline) to **135.199x RTFx** (`19.280 s`, native MLX BF16 + custom Metal kernels, **+44.06% / 1.441x speedup**, **73.3% of Achievable BF16 SOL**, `0.85%` 5-run spread), with **zero PyTorch/Transformers/SciPy runtime dependencies** and lossless accuracy (`EN WER 3.986%` vs `3.949%`, `ZH CER 8.374%` vs `8.396%`, `mean_kl = 2.54e-4`, `top1_agreement = 1.0000`).

## 2. Experiment Ledger (`sre/ledger.jsonl`)

| # | Commit | Label | Target | 5-Run Median RTFx | Wall (s) | % Achievable SOL | Step Gain | Cumul. Gain | EN WER | ZH CER | Mean KL | Top-1 | Verdict |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `7dbf919` | `baseline-hf-mps-bf16` | baseline | **93.851x** | 27.775 | 50.9% | — | — | 3.949% | 8.396% | 0.0 | 1.0000 | baseline |
| 2 | `75589e1` | `mlx-bf16-port` | runtime+dec | **105.522x** | 24.703 | 57.2% | +12.44% | +12.44% | 3.949% | 8.440% | 8.32e-5 | 1.0000 | accept |
| 3 | `40056d6` | `compile-full-enc-and-cache-512mb` | enc+cache | **121.852x** | 21.392 | 66.0% | +15.48% | +29.84% | 3.949% | 8.440% | 8.32e-5 | 1.0000 | accept |
| 4 | `2961135` | `lean-decoder-slice-update-addmm-prefill` | decoder | **128.972x** | 20.211 | 69.9% | +5.84% | +37.42% | 3.949% | 8.440% | 8.32e-5 | 1.0000 | accept |
| 5 | `0573496` | `encoder-metal-kernels-and-nn-layout` | encoder | **131.567x** | 19.812 | 71.3% | +2.01% | +40.19% | 3.949% | 8.440% | 6.35e-5 | 1.0000 | accept |
| 6 | `51f0251` | `native-mlx-mel-stft-zero-pytorch` | preprocess | **135.199x** | 19.280 | 73.3% | +2.76% | **+44.06%** | 3.986% | 8.374% | 2.54e-4 | 1.0000 | accept |

## 3. Stage Breakdown & Remaining Gap Waterfall

| Stage | Baseline (`7dbf919`) | Optimized (`51f0251`) | Speedup | Achievable BF16 SOL | Share of Final Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Preprocessing (`prep_s`) | 0.887 s | **0.168 s** (staged; ~0.04 s pipelined) | **5.27x** | ~0.0 s | 0.9% |
| Encoder + Cross-KV (`enc_s`) | 7.028 s | **4.343 s** | **1.62x** | 1.820 s | 22.1% |
| Decoder (`dec_s`) | 20.977 s (`490.2 tok/s`) | **15.157 s** (`678.1 tok/s`) | **1.38x** | 12.310 s (`835.3 tok/s`) | 77.0% |
| Detokenize / Other (`other_s`) | 0.088 s | **0.018 s** | **4.92x** | ~0.0 s | 0.1% |
| **Non-staged 5-run Median Total** | **27.775 s (`93.85x`)** | **19.280 s (`135.20x`)** | **1.441x** | **14.129 s (`184.49x`)** | **100%** |
| Utterance Latency (mean / p50 / p99) | 115.7 / 107.3 / 275.6 ms | **80.3 / 74.3 / 198.3 ms** | **1.44x** | 58.9 ms mean | — |

## 4. Key Engineering Wins & Negative Results (Dead Ends)

### Accepted Mechanisms
1. **Native Apple MLX BF16 Engine (`75589e1`)**: Direct `model.safetensors` loading, folded `BatchNorm1d` into `depthwise_conv`, precomputed `encoder_bridge` + cross-attention K/V once per utterance (fixing HF's per-step projector recomputation), compiled shapeless decode step, and 1-token `mx.async_eval` pipelining.
2. **Full-Encoder Compilation & Metal Buffer Pool Hygiene (`40056d6`)**: Compiled all 24 Conformer layers + bridge + cross-KV into a single `shapeless=True` graph, folded `0.5` FFN residual scale into weights, and capped MLX Metal cache at 512 MB (cutting cache bloat from 7.63 GB to 0.54 GB).
3. **Lean 2D Decoder (`2961135`)**: Replaced 8x `mx.where` full-KV copies and 20x `mx.take` gathers with `mx.slice_update`, 2D `mx.addmm` residual GEMVs, zero `T=1` transposes, compiled 4-layer prefill, and growing KV cache (`80 -> 264`). Reached `1.389 ms/tok` (**86%** of M5's `1.192 ms/tok` pure-GEMV floor).
4. **5 Custom Apple Metal Encoder Kernels (`0573496`)**: Fused subsampler `conv0+SiLU+conv2+bias` (5.2x faster), `conv3_bias+SiLU+conv5+bias` (5.0x faster), `conv6_bias+SiLU+transpose`, tiled `pw1_bias+GLU+dwconv1d(K=9)+bias+SiLU`, and batched simdgroup `cross_kv_norm_tr`, plus 2D contiguous NN encoder weights. Improved `mean_kl` to `6.35e-5`.
5. **Zero-PyTorch Native MLX Mel-STFT (`51f0251`)**: Fused `dither+preemphasis+Hann` Metal kernel + `mx.fft.rfft` + compiled post-RFFT + direct `tokenizers.Tokenizer` + `>35s` energy chunking, cutting CPU SoC heat and eliminating thermal throttling across all 5 runs (`0.85%` spread).

### Verified Dead Ends (Not Adopted)
- **Built-in `aux_ctc.heads.8` CTC speculative drafting**: Verified on HF reference to be a Bayes-Risk forced-alignment head whose argmax collapses to a single class (`8834`) without forced-alignment targets.
- **FP16 weights/compute on Apple M5**: Native BF16 matches checkpoint dtype and slightly outperformed FP16 GEMVs (`0.2639ms` vs `0.2695ms`).
- **Encoder `T_enc` multiple-of-16/32/64 masked padding**: 3D/2D encoder GEMMs already hit M5 Steel fast paths; extra padded frames regressed by `+21..58 ms`.
- **Multi-step decode chunking (`sync_k >= 2`)**: `sync_k=1` overlaps its single post-EOS step with next-utterance work; `sync_k >= 2` regressed `-0.7%` to `-5.2%`.

## 5. Contract Boundary & Quantified Next Frontier

In strict lossless BF16, single-concurrency decoding is fundamentally bounded by streaming **151 MB** of active decoder + LM-head weights per token at Apple M5's `128.43 GB/s` unified memory bandwidth (`87.1%` of BF16 SOL). Further 2x–3x acceleration requires stepping across the precision contract boundary:
- **INT8 Weights (`Q8`) Achievable SOL**: **325.83x RTFx** (`8.00 s` total, `1,641 tok/s` decode — **+77% above BF16 SOL**)
- **INT4 Weights (`Q4`) Achievable SOL**: **523.65x RTFx** (`4.98 s` total, `3,171 tok/s` decode — **+184% above BF16 SOL**)
