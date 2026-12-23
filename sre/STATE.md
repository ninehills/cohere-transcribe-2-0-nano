# SRE Optimization State (`sre/STATE.md`)

- **Base commit**: `2961135` (`lean-decoder-slice-update-addmm-prefill`, accepted Iteration 3)
- **Metric**: `rtfx` (`total_audio_s / wall_s`, higher is better)
- **Achievable BF16 1-Token SOL**: `184.49x` (Theoretical: `219.60x`)
- **Target**: `>= 75%` of Achievable SOL (`>= 138.37x RTFx`)
- **Current Best**: `128.972x RTFx` 5-run median (`129.906x` peak steady-state; `69.9%` of SOL, `+37.42%` vs baseline `93.851x`; EN WER `3.949%`, ZH CER `8.440%`, `mean_kl = 8.32e-5`, `top1 = 1.0000`)
- **Noise Floor**: `0.8%` (`3x = 2.4%` acceptance threshold)
- **Active Hypothesis**: Task 004 — Encoder Custom Metal Kernels (`dwconv1d_k9_bias_silu`, fused `gate_up`/`pw1` epilogues, `mx.addmm` residual GEMMs, subsampler kernel)
- **Known Dead Ends**:
  - `aux_ctc.heads.8` greedy CTC speculative drafting (forced-alignment head only).
  - `T_enc` masked multiple-of-16/32/64 padding in encoder.
  - Pre-transposed contiguous `W.T` (`+2..5%` slower).
  - `FP16` weights/compute (no gain over native `BF16` on Apple M5 Metal 4).
  - `sync_k >= 2` decode chunking (`-0.7%` to `-5.2%`).
  - Bucketed `shapeless=False` decoder with `cross_mask` (`-0.6%` vs `shapeless=True`).
