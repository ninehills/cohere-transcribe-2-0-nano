"""First-principles Speed-of-Light (SOL) model for Cohere Transcribe 2.0 Nano on Apple M5.

Computes theoretical and microbenchmark-measured achievable SOL across all 240
bilingual utterances (exact per-utterance durations and generated token counts)
under single-concurrency (batch_size=1) execution.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def compute_model_param_counts(cfg: dict) -> dict:
    enc = cfg["encoder_config"]
    dec = cfg["decoder_config"]

    d_e = enc["hidden_size"]            # 768
    i_e = enc["intermediate_size"]      # 2304
    l_e = enc["num_hidden_layers"]      # 24
    k_c = enc["conv_kernel_size"]       # 9
    c_s = enc["subsampling_conv_channels"]  # 256
    mel = enc["num_mel_bins"]           # 128

    # Subsampler params: conv0 (1->256, 3x3), 2x (dw 256 3x3 + pw 256->256 1x1), linear (256*16 -> 768)
    sub_params = (1 * c_s * 9 + c_s) + 2 * (c_s * 9 + c_s + c_s * c_s + c_s) + (c_s * (mel // 8) * d_e + d_e)
    # Per encoder Macaron block:
    # 2x SwiGLU FFN: 2 * (3 * d_e * i_e)
    # Self-Attn: 4 * d_e * d_e
    # Conv module: pw1 (d_e * 2*d_e) + dw (d_e * k_c) + pw2 (d_e * d_e)
    enc_block_params = 2 * (3 * d_e * i_e) + 4 * d_e * d_e + (3 * d_e * d_e + d_e * k_c)
    enc_total = sub_params + l_e * enc_block_params

    # Projector: d_e -> d_d
    d_d = dec["hidden_size"]            # 1024
    i_d = dec["intermediate_size"]      # 3072
    l_d = dec["num_hidden_layers"]      # 4
    hq_d = dec["num_attention_heads"]   # 8
    hkv_d = dec["num_key_value_heads"]  # 4
    hd_d = dec["head_dim"]              # 128
    vocab = dec["vocab_size"]           # 16384

    proj_params = d_e * d_d
    # Cross-attn K,V weights computed ONCE per utterance (after encoder)
    cross_kv_params = l_d * 2 * (d_d * hq_d * hd_d)
    # Active decoder weights read EVERY decode step:
    # self-attn (Q,K,V,O): d_d*(hq*hd) + 2*d_d*(hkv*hd) + (hq*hd)*d_d
    # cross-attn (Q, O):   2 * d_d * (hq*hd)
    # MLP SwiGLU:          3 * d_d * i_d
    dec_layer_step_params = (
        (d_d * hq_d * hd_d + 2 * d_d * hkv_d * hd_d + hq_d * hd_d * d_d)
        + (2 * d_d * hq_d * hd_d)
        + (3 * d_d * i_d)
    )
    lm_head_params = vocab * d_d
    dec_step_params = l_d * dec_layer_step_params + lm_head_params

    return {
        "enc_total": enc_total,
        "proj": proj_params,
        "cross_kv": cross_kv_params,
        "enc_plus_cross_kv": enc_total + proj_params + cross_kv_params,
        "dec_step_active": dec_step_params,
        "lm_head": lm_head_params,
        "d_e": d_e,
        "l_e": l_e,
        "d_d": d_d,
        "l_d": l_d,
        "hq_d": hq_d,
        "hkv_d": hkv_d,
        "hd_d": hd_d,
    }


def compute_sol_for_regime(
    preds: list[dict],
    params: dict,
    bw_bps: float,
    flops_s: float,
    b_w: float,
    b_kv: float = 2.0,
) -> dict:
    total_audio_s = 0.0
    total_tokens = 0
    total_enc_s = 0.0
    total_dec_s = 0.0

    ridge = flops_s / bw_bps

    for p in preds:
        dur_s = float(p["duration_s"])
        n_gen = int(p["num_generated_tokens"])
        prompt_len = int(p.get("prompt_len", 6))
        total_audio_s += dur_s
        total_tokens += n_gen

        t_mel = int(dur_s * 100)
        t_enc = max(1, math.ceil(t_mel / 8))

        # Encoder + projector + cross-KV precompute (once per utterance)
        q_enc = params["enc_plus_cross_kv"] * b_w
        f_enc_lin = 2.0 * params["enc_plus_cross_kv"] * t_enc
        f_enc_attn = 4.0 * params["l_e"] * params["d_e"] * (t_enc ** 2)
        f_enc = f_enc_lin + f_enc_attn
        t_enc_sol = max(f_enc / flops_s, q_enc / bw_bps)
        total_enc_s += t_enc_sol

        # Decoder prefill (prompt_len tokens) + (n_gen - 1) decode steps
        # Total forward passes = max(1, n_gen)
        # Note: step 0 processes prompt_len tokens, steps 1..n_gen-1 process 1 token each
        cross_kv_bytes = params["l_d"] * 2 * params["hq_d"] * params["hd_d"] * t_enc * b_kv
        self_kv_per_tok = params["l_d"] * 2 * params["hkv_d"] * params["hd_d"] * b_kv

        # Prefill step
        q_pref = params["dec_step_active"] * b_w + cross_kv_bytes
        f_pref = 2.0 * params["dec_step_active"] * prompt_len + 4.0 * params["l_d"] * params["d_d"] * prompt_len * t_enc
        t_dec_sol = max(f_pref / flops_s, q_pref / bw_bps)

        # Autoregressive steps
        for step in range(1, max(1, n_gen)):
            ctx = prompt_len + step
            q_step = params["dec_step_active"] * b_w + cross_kv_bytes + ctx * self_kv_per_tok
            f_step = (
                2.0 * params["dec_step_active"]
                + 4.0 * params["l_d"] * params["d_d"] * (t_enc + ctx)
            )
            t_dec_sol += max(f_step / flops_s, q_step / bw_bps)

        total_dec_s += t_dec_sol

    total_wall_s = total_enc_s + total_dec_s
    rtfx = total_audio_s / total_wall_s
    return {
        "bw_GBps": round(bw_bps / 1e9, 2),
        "compute_TFLOPs": round(flops_s / 1e12, 2),
        "ridge_flop_per_byte": round(ridge, 1),
        "weight_bytes": b_w,
        "total_audio_s": round(total_audio_s, 2),
        "total_tokens": total_tokens,
        "enc_wall_s": round(total_enc_s, 4),
        "dec_wall_s": round(total_dec_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "enc_share_pct": round(100.0 * total_enc_s / total_wall_s, 1),
        "dec_share_pct": round(100.0 * total_dec_s / total_wall_s, 1),
        "mean_utt_ms": round((total_wall_s / len(preds)) * 1e3, 3),
        "decode_tok_s": round(total_tokens / total_dec_s, 1),
        "rtfx": round(rtfx, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--measured", default="sre/hardware_measured.json")
    ap.add_argument("--preds", required=True, help="Baseline predictions JSONL with per-utt duration & token counts")
    ap.add_argument("--out-json", default="sre/sol.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    hw = json.loads(Path(args.measured).read_text(encoding="utf-8"))
    preds = [json.loads(line) for line in Path(args.preds).read_text(encoding="utf-8").splitlines() if line.strip()]
    params = compute_model_param_counts(cfg)

    # Apple M5 theoretical peak specs: 153.6 GB/s LPDDR5X-9600 unified memory; ~16 TFLOP/s BF16 dense
    theo_bw = 153.6e9
    theo_bf16 = 16.0e12
    ach_bw = float(hw["hbm_bw_Bps"])
    ach_bf16 = float(hw["tensor_flops"]["bf16"])

    sol = {
        "model": "CohereLabs/cohere-transcribe-2.0-nano",
        "hardware": hw["gpu"],
        "params": params,
        "theoretical": {
            "bf16": compute_sol_for_regime(preds, params, theo_bw, theo_bf16, b_w=2.0, b_kv=2.0),
        },
        "achievable": {
            "bf16": compute_sol_for_regime(preds, params, ach_bw, ach_bf16, b_w=2.0, b_kv=2.0),
            "what_if_int8_weights": compute_sol_for_regime(preds, params, ach_bw, ach_bf16, b_w=1.0, b_kv=2.0),
            "what_if_int4_weights": compute_sol_for_regime(preds, params, ach_bw, ach_bf16, b_w=0.5, b_kv=2.0),
        },
    }
    # Add operating_point shortcut for ledger.py compatibility
    sol["achievable"]["operating_point"] = {"rtfx": sol["achievable"]["bf16"]["rtfx"]}
    Path(args.out_json).write_text(json.dumps(sol, indent=2) + "\n")
    print(json.dumps(sol, indent=2))


if __name__ == "__main__":
    main()
