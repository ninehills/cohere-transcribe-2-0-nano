# Speed-of-Light (SOL) Analysis: `CohereLabs/cohere-transcribe-2.0-nano` on Apple M5

## 1. Frozen Contract & Hardware Summary

- **Model**: `CohereLabs/cohere-transcribe-2.0-nano` (`d99838e261282b5198596c33d7a106ca66230ff0`), 455.95M total params (442.50M active ASR params: 357.81M FastConformer encoder + 0.79M projector + 83.90M 4-layer GQA Transformer decoder; 13.45M alignment head unused in standard transcription).
- **Hardware**: Apple M5 (10-core CPU, 10-core GPU with Metal 4 Neural Accelerators, 32 GB Unified Memory, macOS 27.2.1).
- **Measured Achievable Peak** (`sre/hardware_measured.json`):
  - Unified Memory Bandwidth: **128.43 GB/s** (83.6% of 153.6 GB/s theoretical LPDDR5X-9600 peak)
  - BF16 Dense Tensor Compute: **14.02 TFLOP/s** (MPS) / **13.64 TFLOP/s** (MLX)
  - Ridge Point (`I* = P / BW`): **109.1 FLOP/Byte**
- **Workload**: 240 duration-stratified bilingual utterances from Google FLEURS (`120 en_us` + `120 cmn_hans_cn`, 2,606.66s total audio, 10,282 generated tokens), single-concurrency (`batch_size=1`), greedy decoding, `verbatim` mode, BF16 precision.

## 2. First-Principles SOL Breakdown (BF16, Single-Concurrency `B=1`)

| Regime | BW (GB/s) | Compute (TFLOP/s) | Enc+CrossKV SOL (s) | Decode SOL (s) | Total Wall SOL (s) | Decode SOL (tok/s) | End-to-End RTFx SOL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Theoretical BF16 Peak | 153.60 | 16.00 | 1.578 | 10.292 | 11.870 | 999.0 | **219.60x** |
| **Achievable BF16 SOL (Target Denominator)** | **128.43** | **14.02** | **1.820** (12.9%) | **12.310** (87.1%) | **14.129** | **835.3** | **184.49x** |
| *What-if INT8 Weights (requires contract update)* | 128.43 | 14.02 | 1.735 (21.7%) | 6.265 (78.3%) | 8.000 | 1641.1 | *325.83x* |
| *What-if INT4 Weights (requires contract update)* | 128.43 | 14.02 | 1.735 (34.8%) | 3.243 (65.2%) | 4.978 | 3170.5 | *523.65x* |

### Key Physics Insights
1. **Decoder is strictly Memory-Bandwidth-Bound (`I ≈ 1 << 109.1`)** and accounts for **87.1%** of achievable BF16 SOL (`12.31 s` of `14.13 s`): each generated token reads `75.50M × 2 B = 151.0 MB` of active decoder + LM-head weights (plus ~2.1 MB cross-KV cache) -> `~1.19 ms/tok` (`835.3 tok/s`).
2. **Encoder straddles the Ridge Point (`I ≈ T_enc ≈ 56..298 FLOP/B` vs `I* = 109.1`)**: short clips (`< 8.7s`) are memory-bandwidth-bound (`734 MB / 128.43 GB/s = 5.71 ms`); longer clips (`> 8.7s`) are compute-bound (`2 * 366.5M * T_enc / 14.02 TFLOP/s`). Total encoder SOL across all 240 clips is only **1.82 s** (`12.9%` of SOL).
3. **Standard Single-Sentence Baseline Conclusion**:

> 在 `BF16、单并发 B=1、贪心解码、Google FLEURS 中英双语 240 句（2606.66s 音频 / 10282 Token）` 契约配置下，`CohereLabs/cohere-transcribe-2.0-nano` 运行于 `Apple M5 (10-core GPU, 32GB Unified Memory)` 整体受限于**解码器显存带宽（占可达 SOL 的 87.1%）**；理论 BF16 SOL 为 **219.60x RTFx**（解码 999 tok/s），微基准实测可达 BF16 SOL 为 **184.49x RTFx**（解码 835.3 tok/s，总耗时 14.13s）；当前 HF Transformers MPS 基线实测 **89.95x RTFx**（28.98s，达可达 SOL 的 **48.8%**），当前最大差距项为 **Decoder 推理开销（8.67s，占总差距 58.4%）**。
