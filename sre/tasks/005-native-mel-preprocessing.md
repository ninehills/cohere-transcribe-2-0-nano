# Task 005: Fast Native Audio Mel-Spectrogram Preprocessing (Zero PyTorch in Inference Hot Path)

You are implementing ONE optimization in a performance-critical ASR inference engine.
Follow AGENTS.md. The supervisor will independently verify your work with a frozen benchmark and correctness check.

## Candidate
- Worktree: `/tmp/sre-cohere-cand-005`
- Base commit: `0573496`

## Kind
optimization

## Speed-of-light context
- Workload: `CohereLabs/cohere-transcribe-2.0-nano`, Apple M5 (10-core GPU, 32GB Unified Memory), BF16, `B=1`, 240 EN+ZH FLEURS utterances.
- Achievable BF16 SOL: `184.49x RTFx` (`14.13 s`).
- Current best (`0573496`): `131.567x RTFx` 5-run median (`131.931x` peak, `19.81 s` = `71.3%` of SOL, `+40.2%` vs HF MPS baseline).
- Stage breakdown: `prep_s ≈ 0.65 s` (`2.7 ms/utt`, PyTorch CPU `CohereAsrFeatureExtractor`), `enc_s ≈ 4.25 s`, `dec_s ≈ 14.85 s`.
- This task attacks: **Preprocessing overhead (`~0.65 s`, ~11.5% of remaining gap to SOL)** and eliminates PyTorch dependency from inference execution.

## Hypothesis
`engine.py._extract_features()` currently calls Hugging Face's CPU PyTorch `CohereAsrFeatureExtractor([waveform], return_tensors="pt")` + `.numpy()` + `mx.array(..., dtype=mx.bfloat16)`, costing `~2.7 ms/utt` (`0.65 s` over 240 utterances).
Implementing an exact, native Mel-STFT extractor matching `CohereAsrFeatureExtractor` (preemphasis `0.97`, deterministic `1e-5` dither, periodic=False Hann window `400` in `n_fft=512`, `hop=160`, `pad_mode='constant'` center-padded `256` each side, Slaney 128-bin Mel filterbank, `log(power + 2**-24)`, per-feature `(x - mean) / (std + 1e-5)` over valid frames `n // 160`) — and A/B testing **MLX GPU `mx.fft.rfft`** vs **SciPy/NumPy CPU `rfft`** (remember: CPU prep overlaps with the 1.4ms post-EOS GPU step from the previous utterance, whereas GPU prep runs on GPU!) — will cut preprocessing latency by 2–3x and lift end-to-end throughput by **`+2% to +3%`** while maintaining `mean_kl < 2e-4` and `top1_agreement = 1.0`.

**Predicted gain:** `+2.5%` RTFx (from `131.57x` to `~134.8x RTFx`, wall `~19.3s`).

## Scope
- You MAY edit/create: `src/cohere_asr_opt/features.py` (new) and `src/cohere_asr_opt/engine.py`.
- You MUST NOT edit: `src/cohere_asr_opt/mlx_model.py`, `src/cohere_asr_opt/metal_kernels.py`, or any protected path in `sre/protected.txt`.
- Also remove `AutoProcessor` / PyTorch import overhead from the hot path (you may load `tokenizer.json` directly via `tokenizers.Tokenizer` or `AutoTokenizer` + read `processor_config.json` for `feature_extractor` params & prompt template, or keep `AutoProcessor` only for init/decode if faster — ensure zero PyTorch calls in `transcribe_one()` and `teacher_forced_logits()`!).

## Technical Guidance & Exactness Checklist
1. **Exact Math Parity with `CohereAsrFeatureExtractor`** (verify against `verify.py --skip-full-asr`):
   - `valid_samples = len(waveform)`
   - **Dither (`1e-5`)**: Important! On pure-zero silent frames, omitting dither causes `max_diff = 7.0` in normalized log-mel! Use deterministic pseudo-random normal noise of scale `1e-5` seeded by `valid_samples` (e.g., `mx.random.normal` with `mx.random.key(valid_samples)` or fast NumPy `default_rng(valid_samples)` / pre-cached deterministic noise buffer sliced to `valid_samples` — verify on `verify.py --skip-full-asr` that `mean_kl < 1.5e-4` and `top1_agreement == 1.0`!).
   - **Preemphasis**: `pre[0] = w[0]`, `pre[1:] = w[1:] - 0.97 * w[:-1]`.
   - **STFT**: `n_fft=512`, `win_length=400`, `hop_length=160`, `center=True`, `pad_mode="constant"` (pad 256 zeros on each side), Hann window `periodic=False` (`np.hanning(400)`), zero-padded to 512 at `[56:456]`.
   - **Power**: `real^2 + imag^2` (`(n_frames, 257)`).
   - **Slaney Mel filterbank**: compute once at `__init__` using exact `transformers.audio_utils.mel_filter_bank` (or pure-NumPy Slaney formula — verify `max_abs_diff < 1e-6` vs HF `feature_extractor.mel_filters`!).
   - **Log + Normalize**: `log(power @ mel_filters.T + 2**-24)`, slice to `valid_len = valid_samples // 160` (matching HF `floor_divide(audio_lengths + 512 - 512, 160)`), then per-bin mean and `sqrt(sum((x - mean)^2) / (valid_len - 1)) + 1e-5` (`unbiased=True` variance, matching HF `(features_lengths - 1)`!), cast to `mx.bfloat16`.
   - **Long audio chunking (`> 30s`)**: Also support `max_audio_clip_s = 35.0`, `overlap_chunk_second = 5.0` energy-based splitting (matching `CohereAsrFeatureExtractor._split_audio_chunks_energy`) so the engine cleanly supports arbitrary-length audio in production!
2. **Interleaved A/B Test (40 utterances, non-staged AND staged!)**:
   - Compare:
     - Baseline `0573496` (HF PyTorch CPU `feature_extractor`)
     - **Option A**: Compiled native MLX GPU Mel-STFT (`mx.fft.rfft` directly returning `mx.bfloat16` on unified memory, ZERO extra sync before `encode()`)
     - **Option B**: Fast CPU `scipy.fft.rfft` / `np.fft.rfft` (overlaps on CPU with previous utterance's 1.4ms post-EOS GPU step!)
   - Pick whichever wins **end-to-end non-staged wall time** in interleaved A-B-B-A on 40 utterances!

## Commands
- Quick logit check:
  `cd /tmp/sre-cohere-cand-005 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/check/verify.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --ref-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/sre/check/ref_cache --skip-full-asr`
- Quick 40-utt benchmark:
  `cd /tmp/sre-cohere-cand-005 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 3`
  `cd /tmp/sre-cohere-cand-005 && /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/.venv/bin/python sre/bench/run.py --dataset-dir /Users/cynic/.t3/projects/cohere-transcribe-2-0-nano/data/eval_bilingual --limit 40 --repeats 1 --measure-stages`

## Acceptance criteria
1. `verify.py --skip-full-asr` passes cleanly (`mean_kl < 5e-3`, `top1 >= 0.985`, ideally `mean_kl < 2e-4`, `top1 == 1.0`).
2. Interleaved A-B-B-A against `0573496` on 40 utterances confirms a reproducible end-to-end speedup with identical 40-utt WER/CER.
3. Zero PyTorch calls in `transcribe_one()` and `teacher_forced_logits()`.
4. Commit ONLY `src/cohere_asr_opt/**` on detached HEAD in `/tmp/sre-cohere-cand-005` with clean git status.
5. Report in standard AGENTS.md format.
