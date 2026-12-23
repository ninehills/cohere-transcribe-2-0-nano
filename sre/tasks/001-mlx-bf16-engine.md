# Task 001: Native Apple MLX BF16 Encoder-Decoder Engine

You are implementing ONE optimization in a performance-critical ASR inference engine.
Follow AGENTS.md. A separate reviewer (supervisor) will independently verify your work with a
frozen benchmark, guard scan, and frozen correctness check.

## Candidate
- Worktree: `/tmp/sre-cohere-cand-001`
- Base commit: `7dbf919`

## Kind
optimization

## Speed-of-light context
- Workload: `CohereLabs/cohere-transcribe-2.0-nano`, Apple M5 (10-core GPU, 32GB Unified Memory), BF16, single-concurrency `B=1`, 240 EN+ZH FLEURS utterances (2606.66s audio, 10,282 tokens).
- Binding resource at operating point: Decoder memory bandwidth (87.1% of Achievable SOL).
- Achievable BF16 SOL: `184.49x RTFx` (`14.13 s`: Encoder `1.82 s` + Decoder `12.31 s`, decode `835.3 tok/s`).
- Current best: `93.851x RTFx` (`27.77 s` = `50.9%` of SOL; stage profile: `prep 0.89s`, `enc 7.03s`, `dec 20.98s`).
- This task attacks: **Decoder overhead (`+8.67s`, 58.4% of gap) + Encoder dispatch overhead (`+5.21s`, 35.1% of gap)** via native Apple MLX Metal BF16 runtime.

## Hypothesis
Porting `CohereAsrV2ForConditionalGeneration` forward + greedy decoding from PyTorch MPS / HF `generate()` to native Apple **MLX (`mx.bfloat16`)** eliminates:
1. HF `generate()` Python loop, `DynamicCache`, per-step mask construction, and HF's bug of recomputing `multi_modal_projector(encoder_outputs)` on every decode step;
2. PyTorch MPS eager dispatch overhead across 24 Macaron Conformer blocks and 4 decoder layers;
3. Separate `BatchNorm1d` passes in Conformer conv modules (folded exactly into `depthwise_conv` weight & bias at load time);
4. Host-to-device copies (Apple Unified Memory zero-copy in MLX).

Using MLX native primitives (`mx.fast.rms_norm`, `mx.fast.rope(..., traditional=False)`, `mx.fast.scaled_dot_product_attention`, `mx.conv2d`, `mx.conv1d`) with precomputed cross-attention K/V and a clean preallocated static self-KV cache should push throughput from `93.85x` toward **`135–155x RTFx` (+45% to +65%)**.

**Predicted gain:** `+50%` RTFx (from `93.85x` to `~141x RTFx`).

## Scope
- You MAY edit / create: `src/cohere_asr_opt/**` ONLY.
- You MUST NOT edit: any file in `sre/protected.txt` (`sre/**`, `data/**`, `pyproject.toml`, `uv.lock`, `AGENTS.md`).
- Keep code clean, modular, and under ~550 changed lines.

## Architectural Details (exact parity with HF `modeling_cohere_asr_v2.py`)
1. **Weights**: Load directly from `<model_path>/model.safetensors` using `mx.load(...)` in `mx.bfloat16` (no PyTorch model loading!).
   Key structure in `model.safetensors`:
   - Subsampler:
     - `encoder.pre_encode.conv.0.{weight,bias}`: `[256, 1, 3, 3]` -> stride=2, pad=1, SiLU
     - `encoder.pre_encode.conv.2.{weight,bias}`: `[256, 1, 3, 3]` -> depthwise (`groups=256`), stride=2, pad=1
     - `encoder.pre_encode.conv.3.{weight,bias}`: `[256, 256, 1, 1]` -> pointwise, stride=1, pad=0, SiLU
     - `encoder.pre_encode.conv.5.{weight,bias}`: `[256, 1, 3, 3]` -> depthwise (`groups=256`), stride=2, pad=1
     - `encoder.pre_encode.conv.6.{weight,bias}`: `[256, 256, 1, 1]` -> pointwise, stride=1, pad=0, SiLU
     - `encoder.pre_encode.out.{weight,bias}`: `[768, 4096]` (Note: HF flattens `(B, C, T_sub, F_sub)` via `transpose(1, 2).reshape(B, T_sub, C * F_sub)`, where `C=256, F_sub=16 -> 4096`! Be careful with MLX NHWC layout: convert NHWC `(B, T, F, C)` -> `(B, T, C, F)` before reshaping to `(B, T, C*F)` so channel-major flattening matches HF!)
   - Encoder layers `i = 0..23` (`hidden=768`, `heads=8`, `head_dim=96`, `inter=2304`, `rms_norm_eps=2.44140625e-10`, `rope_theta=10000.0`):
     - `norm_feed_forward1` + `feed_forward1.{gate_proj,up_proj,down_proj}.{weight,bias}` (SwiGLU, residual scale `0.5`)
     - `norm_self_att` + `self_attn.{linear_q,linear_k,linear_v}.weight`, `linear_out.{weight,bias}`, `q_norm.weight` (`[96]`), `k_norm.weight` (`[96]`): QK RMSNorm on head_dim BEFORE RoPE (`traditional=False`), bidirectional SDPA (`mask=None` for unpadded B=1!)
     - `norm_conv` + `conv`:
       - `pointwise_conv1.{weight [1536,768,1], bias [1536]}` -> treat as Linear (`x @ W.squeeze(-1).T + b`) -> GLU along last dim (`a * sigmoid(b)`)
       - `depthwise_conv.{weight [768,1,9], bias [768]}` + `batch_norm.{weight,bias,running_mean,running_var}` (eps=`1e-5`, PyTorch `nn.BatchNorm1d` default!):
         Fold BN into DWConv in float32 before casting to bf16:
         `scale = bn_w / sqrt(running_var + 1e-5)`
         `w_fused = dw_w * scale[:, None, None]`
         `b_fused = (dw_b - running_mean) * scale + bn_b`
         MLX `mx.conv1d` expects input `(B, T, C)` and weight `(C_out, K, C_in/groups)` = `(768, 9, 1)` with `padding=4, groups=768`!
       - SiLU -> `pointwise_conv2.{weight [768,768,1], bias [768]}` (Linear!)
     - `norm_feed_forward2` + `feed_forward2` (SwiGLU, residual scale `0.5`)
   - `encoder.final_norm.weight` (`[768]`)
   - Projector: `transf_decoder._decoder.encoder_bridge.weight` (`[1024, 768]`, no bias)
   - Decoder (`vocab=16384`, `hidden=1024`, `layers=4`, `heads=8`, `kv_heads=4`, `head_dim=128`, `inter=3072`, `rms_norm_eps=2.44140625e-10`, `rope_theta=10000.0`, `eos_token_id=3`, `tie_word_embeddings=true`):
     - `transf_decoder._decoder.embedding.token_embedding.weight` (`[16384, 1024]`) — also used as `proj_out` (`x @ embed.T`)!
     - Per layer `i = 0..3`:
       - `self_norm` -> `self_attention.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}` (GQA 8/4, QK RMSNorm before RoPE `traditional=False`, causal SDPA; `mx.fast.scaled_dot_product_attention` natively supports GQA!)
       - `cross_norm` -> `cross_attention.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}` (MHA 8/8, QK RMSNorm, NO RoPE! Precompute cross K/V ONCE per utterance right after `encoder_bridge`!)
       - `ffn_norm` -> `ffn.{gate_proj,up_proj,down_proj}` (SwiGLU, no bias)
     - `transf_decoder._decoder.final_norm.weight` (`[1024]`)
2. **Preprocessing**: Keep using `CohereAsrV2Processor` (or its `feature_extractor` + cached prompt token IDs per `(language, transcript_mode)` + fast `tokenizer.decode`) so features match HF 100% on H1. Remember `input_features` from HF feature extractor has `attention_mask` — for `B=1` single-chunk clips (`<=30s`), check if there is any trailing padded frame (`attention_mask.sum() == input_features.shape[1]` or slice to valid frames, matching HF's masking before subsampler!). Wait: in `CohereAsrFeatureExtractor`, `features_lengths = floor_divide(audio_len, hop_length)` while `torch.stft` produces `audio_len // hop_length + 1` frames — SO THE LAST 1 MEL FRAME IS MASKED TO 0! Be careful to replicate HF's exact masking in subsampler (`input_features * mask` and length tracking through the 3 stride-2 conv layers)! That guarantees near-zero KL divergence (`< 1e-4`)!
3. **Engine API**: Preserve the exact `CohereTranscribeEngine` class interface in `src/cohere_asr_opt/engine.py` (`backend_name = "mlx-bf16"`, `synchronize()` calling `mx.synchronize()`, `transcribe_one(...)`, `teacher_forced_logits(...)`).
4. **Precision**: Strict BF16 (`mx.bfloat16`) weights, KV cache, and compute. Keep `rms_norm` accumulation in float32 (which `mx.fast.rms_norm` does internally!).

## Commands
Use the main repo's `.venv`, dataset, and ref_cache:
- Quick logit check (non-authoritative):
  `cd /tmp/sre-cohere-cand-001 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/check/verify.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --ref-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/sre/check/ref_cache --skip-full-asr`
- Quick benchmark slice (non-authoritative):
  `cd /tmp/sre-cohere-cand-001 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 24 --repeats 1 --measure-stages`

## Acceptance criteria
1. `verify.py --skip-full-asr` passes with `mean_kl < 5e-3` and `top1_agreement >= 0.985` (ideally `mean_kl < 5e-4`, `top1 > 0.995`!).
2. Quick 24-utterance benchmark runs cleanly and shows clear speedup on both `enc_s` and `dec_s`.
3. Only `src/cohere_asr_opt/**` is modified; no untracked junk left in `/tmp/sre-cohere-cand-001`.
4. Commit your changes in `/tmp/sre-cohere-cand-001`? Do NOT commit — leave working tree changes unstaged/cleanly edited in `/tmp/sre-cohere-cand-001` so supervisor can run `guard.py` against `7dbf919` directly (or commit on detached HEAD; `guard.py` checks diff vs `--base 7dbf919`). Actually leaving clean working tree edits or a single commit on detached HEAD both work with `guard.py` — let's leave a clean commit on detached HEAD in `/tmp/sre-cohere-cand-001` with zero untracked files outside `src/cohere_asr_opt/`.
5. Return the standard AGENTS.md report.
