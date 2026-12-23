# Task 002: Fuse Encoder FFN/Conv Projections, Compile Encoder Blocks, and Fix Metal Cache/Sync Overhead

You are implementing ONE optimization in a performance-critical ASR inference engine.
Follow AGENTS.md. The supervisor will independently verify your work with a frozen benchmark and correctness check.

## Candidate
- Worktree: `/tmp/sre-cohere-cand-002`
- Base commit: `75589e1`

## Kind
optimization

## Speed-of-light context
- Workload: `CohereLabs/cohere-transcribe-2.0-nano`, Apple M5 (10-core GPU, 32GB Unified Memory), BF16, `B=1`, 240 EN+ZH FLEURS utterances.
- Achievable BF16 SOL: `184.49x RTFx` (`14.13 s`: Encoder `1.82 s` + Decoder `12.31 s`).
- Current best (`75589e1`): `105.522x RTFx` (`24.703 s` = `57.2%` of SOL; staged `122.63x` / `21.256 s`: `prep 0.641s`, `enc 4.780s`, `dec 15.824s`).
- This task attacks TWO directly related encoder/runtime bottlenecks observed in our M5 microbenchmark & 40-utt diagnostic:
  1. **Encoder BF16 M5 NAX GEMM cliff (`enc_s = 4.780s` vs `1.820s` SOL)**:
     - Measured on this M5: separate BF16 `gate_proj` + `up_proj` (`2 x [125x768x2304]`) takes `2 x 0.1863 = 0.3726 ms` (`2.37 TF/s`), whereas a single fused `gate_up` (`[125x768x4608]`) takes `0.1448 ms` (`6.11 TF/s`, **2.57x faster**!), and `[128x768x4608]` takes `0.0888 ms` (`10.20 TF/s`, **4.20x faster**!).
     - Similarly, `conv_pw1` currently splits into two separate `[768, 768]` matmuls instead of one fused `[1536, 768]` matmul!
     - Also encoder self-attention runs uncompiled in a Python loop across 24 layers.
  2. **Non-staged Metal buffer cache bloat & un-drained async step (`+3.45s` gap between staged `21.26s` and non-staged `24.70s`)**:
     - Across 240 variable-length utterances, `mx.get_cache_memory()` bloated to **3.31 GB**, degrading non-staged throughput from `122.6x` to `105.5x` with 11% run-to-run spread!
     - Setting `mx.set_cache_limit(256 * 1024 * 1024)` + clean `cross_kv` materialization / draining the dangling EOS speculative step eliminates the cache bloat and restores full steady-state throughput.

## Hypothesis
Fusing `gate_proj + up_proj` into a single `[4608, 768]` projection (48 encoder FFNs) and `conv_pw1` into a single `[1536, 768]` projection (24 conv modules), compiling the full encoder self-attention / block (with `shapeless=True`), capping MLX Metal buffer cache to 256 MB, and cleanly materializing `cross_kv` / draining async decode steps (strictly in `mx.bfloat16`) will cut `enc_s` from `4.78s` to `~2.6–3.0s` and eliminate the `3.45s` non-staged cache/sync penalty.

**Predicted gain:** `+25%` RTFx (from `105.52x` to `~132x RTFx`, wall `~19.7s`).

## Scope
- You MAY edit: `src/cohere_asr_opt/mlx_model.py`, `src/cohere_asr_opt/engine.py` ONLY.
- You MUST NOT edit: any protected path in `sre/protected.txt`.
- Keep changes focused strictly on THIS hypothesis (stay in strict `mx.bfloat16` — do NOT switch to `fp16` or rewrite audio preprocessing yet; those are separate hypotheses!).

## Technical Notes
1. **Fused Encoder FFN (`gate_up`)**:
   - Concatenate `[gate_w, up_w]` along axis 0 -> `gu_w` shape `(4608, 768)` and `[gate_b, up_b]` -> `gu_b` shape `(4608,)`.
   - In `_enc_ff`: `gu = (h @ gu_w.T + gu_b).reshape(1, -1, 2, 2304)` (or `mx.split(..., 2, axis=-1)` — test which works cleanest with `mx.compile(..., shapeless=True)`!).
   - Also check `conv_pw1`: keep full `pw1_w` `(1536, 768)` and `pw1_b` `(1536,)`, compute `pw1 = h @ pw1_w.T + pw1_b`, split into `a, b` for GLU (`a * mx.sigmoid(b)`).
2. **Compile Full Encoder Block (or Self-Attention + FFN + Conv)**:
   - Test compiling `self_attn` (or the ENTIRE `EncoderBlock`!) with `mx.compile(..., shapeless=True)` and verify both correctness and speed on `T_mel=1000` and `T_mel=1600`.
   - Bonus check (if strictly exact with zero numerical drift): does padding `T_enc` to a multiple of 16 or 32 with an additive attention mask and zeroing padded frames before `conv1d` beat unpadded `T_enc` on M5 BF16 (remember `0.0888 ms` at 128 vs `0.1448 ms` at 125!)? Test on real `T_enc=125` vs padded `128` (with exact masking so `mean_kl` stays `< 2e-4` and `top1 == 1.0`!). Only include alignment padding if it demonstrably speeds up `encode()` with zero accuracy impact!
3. **Fix Metal Buffer Cache Bloat & Async Drain**:
   - In `CohereAsrV2MLXModel.__init__` (or `CohereTranscribeEngine.__init__`), call `mx.set_cache_limit(256 * 1024 * 1024)` (test 128MB vs 256MB vs 512MB to confirm minimal steady-state spread!).
   - In `greedy_decode`, ensure that when `tok_val == eos`, we do NOT leave an un-awaited dangling GPU step racing with the next utterance (either `mx.eval(queued_tok)` or `mx.synchronize()` or avoid launching an extra step after EOS if trivial; benchmark whether `mx.eval(*cross_kv)` before `greedy_decode` helps or hurts in non-staged mode!).
   - Verify on a 3-repeat 40-utterance non-staged loop that run-to-run spread is `< 2%` and non-staged RTFx is `>=` staged RTFx!

## Commands
- Quick logit check:
  `cd /tmp/sre-cohere-cand-002 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/check/verify.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --ref-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/sre/check/ref_cache --skip-full-asr`
- Quick staged + non-staged benchmark slice:
  `cd /tmp/sre-cohere-cand-002 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 3`
  `cd /tmp/sre-cohere-cand-002 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 1 --measure-stages`

## Acceptance criteria
1. `verify.py --skip-full-asr` passes cleanly (`mean_kl < 5e-3`, `top1 >= 0.985`, ideally `mean_kl < 2e-4` & `top1 = 1.0`).
2. 40-utterance non-staged 3-repeat benchmark shows low spread and strong gain over `75589e1`, with `enc_s` clearly reduced.
3. Commit ONLY `src/cohere_asr_opt/**` on detached HEAD in `/tmp/sre-cohere-cand-002` with clean git status.
4. Report in standard AGENTS.md format.
