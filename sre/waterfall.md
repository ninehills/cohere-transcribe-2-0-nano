# Gap Waterfall (`sre/waterfall.md`)

Target: `CohereLabs/cohere-transcribe-2.0-nano` (BF16, `B=1`, 240 EN+ZH FLEURS utterances, 2606.66s audio, 10,280 tokens).

## Progress Ledger Summary
- **Iter 0 — Baseline (`hf-transformers-mps-bf16`, `7dbf919`)**: **93.851x RTFx** (`27.775 s`, `50.9%` of SOL)
- **Iter 1 — MLX BF16 Port (`mlx-bf16`, `75589e1`)**: **105.522x RTFx** (`24.703 s`, `57.2%` of SOL, `+12.44%`)
- **Iter 2 — Full Compiled Encoder + 512MB Cache Cap (`40056d6`)**: **121.852x RTFx** (`21.392 s`, `66.0%` of SOL, `+15.48%`)
- **Iter 3 — Lean Decoder (`slice_update` + 2D `mx.addmm` + Compiled Prefill + KV 80->264, `2961135`)**: **128.972x RTFx** median / **129.906x** peak (`20.211 s` / `20.066 s`, **`69.9%` of SOL**, `+5.84%` vs Iter 2, **`+37.42%` vs Baseline**)

## Current Gap Waterfall (`20.066 s` steady-state vs Achievable BF16 SOL `14.129 s`)

```text
Achievable BF16 SOL (Encoder 1.820s + Decoder 12.310s)       14.129 s  (184.49x RTFx)
+ Encoder overhead gap (~4.65s - 1.82s)                      +2.830 s  (47.7% of remaining gap)  [MAX BOTTLENECK]
    - 48x FFN & 24x Conv still run separate gate/up and pw1_a/pw1_b matmuls + separate bias/residual adds
    - 24x generic mx.conv1d(groups=768, K=9) + bias + silu (~0.68s)
    - Subsampler generic mx.conv2d(groups=256, 3x3, s=2) + Python im2col patch stack (~0.31s)
+ Decoder overhead gap (~14.76s - 12.31s)                    +2.450 s  (41.3% of remaining gap)
    - Already at 1.389 ms/tok = 86% of M5 BF16 pure-GEMV floor (1.192 ms/tok); close to BF16 hardware wall
+ Preprocessing overhead (PyTorch CPU STFT -> MLX)           +0.641 s  (10.8% of remaining gap)
+ Other / detokenization                                     +0.016 s  ( 0.3% of remaining gap)
= Observed Iteration 3 Steady-State Wall Time                20.066 s  (129.91x RTFx, 70.4% of SOL)
```

## Known Dead Ends
- `aux_ctc.heads.8` greedy CTC speculative drafting: Bayes-Risk forced-alignment head only (argmax collapses to class 8834).
- `T_enc` masked multiple-of-16/32/64 alignment padding in encoder: `+21..58ms` slower on 40 utts.
- Pre-transposed contiguous `W.T`: `+2..5%` slower than MLX native `a @ w.T`.
- `FP16` weights/compute on M5: slightly slower than native `BF16` GEMV (`0.2695ms` vs `0.2639ms`) and matches native BF16 checkpoint.
- `sync_k >= 2` multi-step decode chunking: wastes post-EOS steps while `sync_k=1` already hides its single post-EOS step inside next utterance's CPU prep.

## Next Single-Hypothesis Iterations
- **H4 (Task 004)**: Encoder Custom Metal Kernels & Projection Fusion (custom Metal `dwconv1d_k9_bias_silu`, `split_swiglu_bias` / `split_glu_bias` enabling fused `[4608, 768]` & `[1536, 768]` projections inside compiled encoder, `mx.addmm` residual GEMMs, custom Metal subsampler depthwise conv2d). Expected: `enc_s: 4.65s -> ~3.3–3.7s` (`+5–7%` end-to-end -> `~136–139x RTFx`).
- **H5 (Task 005)**: Native MLX GPU Mel-STFT Audio Preprocessing (eliminating CPU PyTorch `CohereAsrFeatureExtractor` completely). Expected: `prep_s: 0.64s -> ~0.18s` (`+2–3%` end-to-end -> `~139–143x RTFx`, crossing our **75% Achievable BF16 SOL target `138.37x`!!**).
