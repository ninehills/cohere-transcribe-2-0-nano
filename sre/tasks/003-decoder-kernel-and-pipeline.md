# Task 003: Lean Compiled Decoder (Eliminate `mx.where`/`mx.take`, Compile Prefill, Tune KV & Async Pipeline)

You are implementing ONE optimization in a performance-critical ASR inference engine.
Follow AGENTS.md. The supervisor will independently verify your work with a frozen benchmark and correctness check.

## Candidate
- Worktree: `/tmp/sre-cohere-cand-003`
- Base commit: `40056d6`

## Kind
optimization

## Speed-of-light context
- Workload: `CohereLabs/cohere-transcribe-2.0-nano`, Apple M5 (10-core GPU, 32GB Unified Memory), BF16, `B=1`, 240 EN+ZH FLEURS utterances (2606.66s audio, 10,280 tokens).
- Binding resource: Decoder memory bandwidth (75% of current wall time, 87.1% of Achievable SOL).
- Achievable BF16 SOL: `184.49x RTFx` (`14.13 s`: Encoder `1.82 s` + Decoder `12.31 s`, `835.3 tok/s`).
- Current best (`40056d6`): `121.852x RTFx` 5-run median (`125.351x` cool Run 1, `20.80 s` = `67.9%` of SOL).
- This task attacks: **Decoder overhead (`~15.50 s` vs `12.31 s` SOL = `+3.19 s`, 48% of remaining gap)**.

## Hypothesis
In `src/cohere_asr_opt/mlx_model.py`, the decoder currently pays four avoidable overheads on every utterance / step:
1. Inside `_dec_step`, 8 `mx.where(eq, k/v, kcs[i])` calls read and rewrite the entire `264`-slot KV cache (`2.16 MB` read + `2.16 MB` written = `4.32 MB` per step) AND 20 `mx.take` gather ops split `qkv` and `gu`. Microbenchmarking on this M5 showed replacing `mx.where` + `mx.take` with `mx.slice_update(..., axes=[2])` and direct slicing drops pure `_dec_step` time from `1.526 ms/tok` to `1.471 ms/tok` (`-3.6%`), and reducing `cache_len` from `264` to `96/128` cuts KV attention/update cost further.
2. Decoder prefill (`_decoder_prefill_layer` over 4 layers on the fixed 6-token prompt) runs uncompiled in a Python loop + allocates 8 fresh `mx.zeros((1, 4, 264, 128))` tensors per utterance. Compiling the 4-layer prefill + first-token argmax into a single `mx.compile(..., shapeless=True)` graph eliminates ~50 eager Metal dispatches per utterance.
3. Single-token async pipelining (`next_tok.item()` every step) pays a host-GPU sync roundtrip on every token (`10,280` syncs). Testing multi-step chunked async decoding (`sync_k ∈ {2, 3, 4}` with async overlap, cleanly discarding any post-EOS tokens in the chunk without changing greedy output!) may further reduce Metal command-buffer submission overhead while bounding average post-EOS wasted work to `(sync_k - 1)/2` steps.
4. Also test whether `mx.where` vs `mx.slice_update` + separate `self_q/k/v` & `ffn_gate/up` in `shapeless=True` beats bucketed non-shapeless `mx.compile` (with `T_enc` buckets `{128, 256, 320}` + `cross_mask`)!

**Predicted gain:** `+8% to +12%` RTFx (pushing cool throughput from `125.35x` toward `~136–140x RTFx`, crossing `>= 73–75%` of Achievable BF16 SOL).

## Scope
- You MAY edit: `src/cohere_asr_opt/mlx_model.py`, `src/cohere_asr_opt/engine.py` ONLY.
- You MUST NOT edit: any protected path in `sre/protected.txt`.
- Stay strictly in `mx.bfloat16` (do NOT switch to `fp16` or rewrite audio preprocessing in this task).

## Technical Guidance & Ablation Discipline
1. **Ablate each decoder improvement cleanly on a 40-utterance slice (interleaved A/B to cancel M5 Air thermal drift!)**:
   - **A**: Compiled 4-layer decoder prefill + first-token logits/argmax (`mx.compile(..., shapeless=True)`) returning `(next_tok, kc0..3, vc0..3)` directly!
   - **B**: Inside `_dec_step`, compare:
     - (B1) `shapeless=True` + `mx.slice_update(kcs[i], k, offset, axes=[2])` + `mx.unflatten` or separate `q/k/v` & `gate/up` (NO `mx.take`, NO `mx.where`, NO `cross_mask`!)
     - (B2) non-shapeless `mx.compile` with `T_enc` padded to buckets `{128, 192, 256, 320}` + additive/boolean `cross_mask` + fused `qkv` / `gu` + `mx.slice_update`
     - (B3) tighter `cache_len` growth: start at `cache_len = 96` (covers ~90% of utterances!) and seamlessly expand (`mx.pad` / copy into `264`) only when `offset == 96`!
   - **C**: Multi-step chunked async decode (`sync_k = 1` vs `2` vs `3` vs `4`) — remember: on average utterance length `43`, `sync_k = 4` wastes ~1.5 extra steps at EOS (~2.2 ms), so ONLY keep `sync_k > 1` if interleaved A/B on 40 utterances proves a clear net wall-time win!
   - **D**: Check `mx.fast.scaled_dot_product_attention` self-attn mask: does additive float mask (`0` / `-inf` bf16) vs boolean mask (`p_row <= offset`) differ in speed on MLX Metal? Quick 2-second test!
2. Keep ONLY the sub-changes that demonstrably win in interleaved A/B with zero accuracy loss (`mean_kl < 2e-4`, `top1_agreement == 1.0`, identical WER/CER on 40-utt slice!).

## Commands
- Quick logit check:
  `cd /tmp/sre-cohere-cand-003 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/check/verify.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --ref-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/sre/check/ref_cache --skip-full-asr`
- Quick 40-utterance non-staged + staged benchmark:
  `cd /tmp/sre-cohere-cand-003 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 3`
  `cd /tmp/sre-cohere-cand-003 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 1 --measure-stages`

## Acceptance criteria
1. `verify.py --skip-full-asr` passes (`mean_kl < 5e-3`, `top1 >= 0.985`, ideally `top1 == 1.0`).
2. Interleaved A/B against `40056d6` on 40 utterances shows clear, reproducible end-to-end & `dec_s` speedup.
3. Commit ONLY `src/cohere_asr_opt/**` on detached HEAD in `/tmp/sre-cohere-cand-003` with clean git status.
4. Report in standard AGENTS.md format.
