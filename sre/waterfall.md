# Gap Waterfall (`sre/waterfall.md`)

Target: `CohereLabs/cohere-transcribe-2.0-nano` (BF16, `B=1`, 240 EN+ZH FLEURS utterances, 2606.66s audio, 10,282 tokens).

## Iteration 0 — Baseline (`hf-transformers-mps-bf16`, stage-profiled)

```text
Achievable BF16 SOL (Encoder 1.820s + Decoder 12.310s)       14.129 s  (184.49x RTFx)
+ Decoder overhead gap (20.977s - 12.310s)                   +8.667 s  (58.4% of gap)  [MAX BOTTLENECK]
    - HF generate() Python loop, DynamicCache, per-step mask creation,
      redundant multi_modal_projector recomputation every step,
      eager MPS kernel dispatch + per-step CPU EOS sync
+ Encoder overhead gap (7.028s - 1.820s)                     +5.209 s  (35.1% of gap)
    - Eager MPS dispatch across 24 Macaron blocks, unfolded BatchNorm1d,
      redundant conv_mask torch.all, unfused QKV/FFN/RoPE/RMSNorm, MPS Conv1d overhead
+ Preprocessing overhead (CPU STFT + chat template + H2D)    +0.887 s  ( 6.0% of gap)
+ Token detokenization / misc host overhead                  +0.088 s  ( 0.6% of gap)
= Observed Baseline Wall Time                                28.980 s  ( 89.95x RTFx, 48.8% of SOL)
```

## Optimization Roadmap (Ordered by Expected Gain / Risk)

1. **H1 — Native MLX Metal Engine (Full Encoder + Decoder Port in BF16, Overhead-Removing)**:
   - Port the exact BF16 model (`FastConformer` encoder with folded BatchNorm1d + 4-layer GQA decoder with cached cross-KV & projected encoder states + direct token prompt without chat template overhead) to Apple native **MLX (`mx.fast.rms_norm`, `mx.fast.rope`, `mx.fast.scaled_dot_product_attention`)** on unified memory (zero-copy!).
   - Expected gain: Eliminates PyTorch MPS dispatch overhead, redundant `multi_modal_projector` recomputation, HF `generate()` loop overhead, and DynamicCache overhead -> target **125–155x RTFx** (+40% to +70%!).
2. **H2 — Graph Compilation (`mx.compile`) + Async Pipelined Decode Loop + Static Preallocated KV Cache (Overhead-Removing)**:
   - Compile the single-step decoder (`mx.compile`) with static preallocated self-KV buffer (avoiding `mx.concatenate` copies per step) and async token prefetch (`mx.async_eval` overlapping next-step GPU execution with current-step EOS check!).
   - Expected gain: Cuts per-step decode overhead toward M5 bandwidth wall (**~650–780 tok/s**).
3. **H3 — Fused QKV / Gate-Up / Conv-PW Projections & Compiled Encoder + Fast Audio Preprocessing (Overhead-Removing)**:
   - Fuse `gate_proj + up_proj` in all 48 encoder FFNs + 4 decoder MLPs, fuse `q/k/v` projections in encoder/decoder, fuse `BatchNorm1d` into `depthwise_conv`, compile encoder blocks / bucket padding for M5 matrix tile alignment, and move Mel-STFT preprocessing to fast MLX/NumPy without PyTorch/Jinja overhead.
   - Expected gain: Cuts encoder from ~3.5s toward ~2.1s and preprocessing from ~0.89s toward ~0.10s!
4. **H4 — Custom Metal Kernel / FP16 Precision Check / Lossless Speculative Decoding (if needed to push past 75–85% SOL!)**:
   - Evaluate FP16 compute/weights (allowed by contract if KL/WER pass), custom fused Metal kernels for depthwise Conv1d + GLU + SiLU or RMSNorm+Residual, OR **lossless BF16 CTC-assisted speculative decoding** (using the model's own built-in encoder CTC alignment head or n-gram draft!) to break through the naive single-token memory bandwidth wall (`184.5x`) without losing a single bit of greedy accuracy!!
