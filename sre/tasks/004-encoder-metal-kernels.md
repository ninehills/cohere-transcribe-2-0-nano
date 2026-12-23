# Task 004: Encoder Custom Metal Kernels, Fused Projections, and `mx.addmm` Residual GEMMs

You are implementing ONE optimization in a performance-critical ASR inference engine.
Follow AGENTS.md. The supervisor will independently verify your work with a frozen benchmark and correctness check.

## Candidate
- Worktree: `/tmp/sre-cohere-cand-004`
- Base commit: `2961135`

## Kind
optimization

## Speed-of-light context
- Workload: `CohereLabs/cohere-transcribe-2.0-nano`, Apple M5 (10-core GPU, 32GB Unified Memory), BF16, `B=1`, 240 EN+ZH FLEURS utterances (2606.66s audio, 10,275 tokens).
- Achievable BF16 SOL: `184.49x RTFx` (`14.13 s`: Encoder `1.82 s` + Decoder `12.31 s`).
- Current best (`2961135`): `128.972x RTFx` 5-run median (`129.906x` steady-state, `20.07 s` = `70.4%` of SOL).
- Decoder is now at `1.389 ms/tok` (**86%** of M5 BF16 pure-GEMV floor).
- **Encoder (`~4.65 s` vs `1.82 s` SOL = `+2.83 s`, 47.7% of remaining gap)** is now the **#1 remaining bottleneck**!

## Hypothesis
Inside the 24-layer FastConformer encoder (`_encode_all` in `src/cohere_asr_opt/mlx_model.py`), significant overhead remains from:
1. **Unfused encoder FFN & Conv projections + separate bias/residual adds**: 48 FFNs run separate `gate` and `up` matmuls (96 GEMMs), 24 conv modules run separate `pw1_a` and `pw1_b` matmuls (48 GEMMs), 24 self-attention blocks run separate `q`, `k`, `v` matmuls (72 GEMMs), and all 96 residual projections do separate `out @ w.T + b` then `x + ...` instead of `mx.addmm`!
2. **Generic `mx.conv1d(..., groups=768, K=9, pad=4)` + `+ dwb` + `silu` (24 layers, `~680 ms` on 240 utts)**: A custom Metal kernel (`mx.fast.metal_kernel`) computing `depthwise_conv1d(K=9, pad=4) + bias + silu` in a single fused pass (each thread handles one `(t, c)` or tiled temporal strip with direct register accumulation in float32!) eliminates 2 intermediate memory roundtrips per layer and avoids MLX's generic grouped-conv dispatch overhead.
3. **Custom Metal epilogues for fused `gate_up` (`[1, T, 4608] -> [1, T, 2304]`) and fused `pw1` (`[1, T, 1536] -> [1, T, 768]`)**: In Task 002, `mx.split` failed in `mx.compile(..., shapeless=True)` and `take_along_axis` was slow. A tiny custom Metal kernel (`fused_bias_swiglu` / `fused_bias_glu`) works on ANY dynamic `T_enc` with zero `mx.split`/`mx.take`, enabling fused `[4608, 768]` and `[1536, 768]` GEMMs (plus `mx.addmm` on `down_proj`, `sa_out`, `conv_pw2`!).
4. **Subsampler (`~306 ms` on 240 utts)**: Generic `mx.conv2d(..., groups=256, K=3, stride=2)` (twice!) + Python im2col patch stack (`conv0`) can be replaced with fast custom Metal kernels (e.g., fused `conv2d_dw3x3_s2_bias` + fused `im2col_or_conv0_silu`!).

Cutting `enc_s` by `~20–30%` (`4.65s -> ~3.3–3.7s`, saving `1.0–1.3s` across 240 utterances) should lift end-to-end throughput by **`+5% to +7%`** (`129x -> ~136–138x RTFx`).

**Predicted gain:** `+5.5%` RTFx (from `128.97x` to `~136x RTFx`).

## Scope
- You MAY edit: `src/cohere_asr_opt/mlx_model.py` (and optionally create `src/cohere_asr_opt/metal_kernels.py` if cleaner).
- You MUST NOT edit: any protected path in `sre/protected.txt`, or rewrite audio preprocessing (reserved for Task 005).
- Stay strictly in `mx.bfloat16` (with `float32` accumulation inside custom Metal kernels where appropriate for exact parity!).

## Technical Guidance & Ablation Discipline
1. **Test and ablate EACH encoder kernel / fusion independently on 40 utterances (interleaved A/B to cancel M5 Air thermal drift!)**:
   - **E1 (`mx.addmm` residual/bias fusion in encoder)**: Use 2D `(T_enc, D)` throughout the 24 encoder layers (since `B=1`!) so `mx.addmm(bias, h, w.T)` and `mx.addmm(x + bias, h, w.T)` (or fused `bias_add` + `addmm`) work natively! Check exact speed vs `h @ w.T + b`!
   - **E2 (Custom Metal `dwconv1d_k9_bias_silu`)**: Write a clean `mx.fast.metal_kernel` for `(T, 768)` BF16 input, `(768, 9)` BF16 weight, `(768,)` BF16 bias -> `(T, 768)` BF16 output (`pad=4`, `float32` accumulate, `silu(acc)`). Note: check if `mx.fast.metal_kernel` can be called inside `mx.compile` OR if calling it between compiled sub-blocks or uncompiled loop is faster — benchmark BOTH!
   - **E3 (Fused `gate_up` + custom Metal `fused_bias_swiglu` AND fused `conv_pw1` + `fused_bias_glu`, plus fused `sa_qkv`)**: Benchmark fused `[T, 768] @ [768, 4608]` + custom Metal `fused_bias_swiglu` vs separate `gate`/`up` on real 24-layer encoder across the 40 utterances! (Remember: on 2D `(T, 768)` check for the M5 BF16 2D cliff we saw earlier — if 3D `(1, T, 768)` is faster for MLX GEMM, keep 3D for matmuls and compare!)
   - **E4 (Subsampler custom Metal `dwconv2d_3x3_s2_bias` + fused `conv0_3x3_s2_bias_silu`)**: Test replacing `mx.conv2d(..., groups=256)` (`conv2`, `conv5`) and/or `conv0` im2col stack with custom Metal kernels!
   - **E5 (Check encoder `self_attn` RoPE + QK-norm + SDPA)**: Can we also fuse `q_norm + rope` / `k_norm + rope` or remove redundant transposes in encoder attention?
2. **Keep ONLY the sub-changes that demonstrably beat `2961135` in interleaved A/B** with exact quality (`mean_kl < 2e-4`, `top1_agreement == 1.0`, identical 40-utt WER/CER!).
3. Note: If `mx.fast.metal_kernel` cannot be traced by `mx.compile(..., shapeless=True)`, test both (a) calling custom Metal kernels outside `mx.compile` (with compiled sub-blocks around them) vs (b) keeping pure-MLX ops inside `_encode_all` — pick whichever is empirically faster on full 40-utt interleaved A/B!

## Commands
- Quick logit check:
  `cd /tmp/sre-cohere-cand-004 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/check/verify.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --ref-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/sre/check/ref_cache --skip-full-asr`
- Quick 40-utt benchmark:
  `cd /tmp/sre-cohere-cand-004 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 3`
  `cd /tmp/sre-cohere-cand-004 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 1 --measure-stages`

## Acceptance criteria
1. `verify.py --skip-full-asr` passes (`mean_kl < 5e-3`, `top1 >= 0.985`, ideally `mean_kl < 2e-4`, `top1 == 1.0`).
2. Interleaved A/B against `2961135` on 40 utterances proves a clear, reproducible `enc_s` and end-to-end RTFx win.
3. Commit ONLY `src/cohere_asr_opt/**` on detached HEAD in `/tmp/sre-cohere-cand-004` with clean git status.
4. Report in standard AGENTS.md format.
