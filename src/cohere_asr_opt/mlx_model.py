"""Native Apple MLX BF16 implementation of CohereAsrV2ForConditionalGeneration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn


def _fold_bn_into_dw_conv(
    dw_w: mx.array,
    dw_b: mx.array,
    bn_w: mx.array,
    bn_b: mx.array,
    bn_mean: mx.array,
    bn_var: mx.array,
    eps: float = 1e-5,
) -> tuple[mx.array, mx.array]:
    """Fold PyTorch BatchNorm1d exactly into depthwise Conv1d in float32, return MLX BF16 layout."""
    scale = bn_w.astype(mx.float32) * mx.rsqrt(bn_var.astype(mx.float32) + eps)
    w_fused = (dw_w.astype(mx.float32) * scale[:, None, None]).transpose(0, 2, 1).astype(mx.bfloat16)
    b_fused = ((dw_b.astype(mx.float32) - bn_mean.astype(mx.float32)) * scale + bn_b.astype(mx.float32)).astype(
        mx.bfloat16
    )
    return w_fused, b_fused


@dataclass
class SubsamplerWeights:
    conv0_w2d: mx.array  # (256, 9) for exact 3x3 stride-2 im2col GEMM
    conv0_b: mx.array
    conv2_w: mx.array    # (256, 3, 3, 1), groups=256
    conv2_b: mx.array
    conv3_w: mx.array    # (256, 256)
    conv3_b: mx.array
    conv5_w: mx.array    # (256, 3, 3, 1), groups=256
    conv5_b: mx.array
    conv6_w: mx.array    # (256, 256)
    conv6_b: mx.array
    out_w: mx.array      # (768, 4096)
    out_b: mx.array


@dataclass
class EncFFNWeights:
    norm: mx.array
    gate_w: mx.array
    gate_b: mx.array
    up_w: mx.array
    up_b: mx.array
    down_w: mx.array
    down_b: mx.array


@dataclass
class EncoderLayerWeights:
    ff1: EncFFNWeights
    norm_sa: mx.array
    sa_q_w: mx.array
    sa_k_w: mx.array
    sa_v_w: mx.array
    sa_q_norm: mx.array
    sa_k_norm: mx.array
    sa_out_w: mx.array
    sa_out_b: mx.array
    norm_conv: mx.array
    conv_pw1_a_w: mx.array
    conv_pw1_a_b: mx.array
    conv_pw1_b_w: mx.array
    conv_pw1_b_b: mx.array
    conv_dw_w: mx.array
    conv_dw_b: mx.array
    conv_pw2_w: mx.array
    conv_pw2_b: mx.array
    ff2: EncFFNWeights


@dataclass
class DecoderLayerWeights:
    self_norm: mx.array
    self_q_w: mx.array     # (1024, 1024)
    self_k_w: mx.array     # (512, 1024)
    self_v_w: mx.array     # (512, 1024)
    self_q_norm: mx.array
    self_k_norm: mx.array
    self_o_w: mx.array
    cross_norm: mx.array
    cross_q_w: mx.array
    cross_k_w: mx.array    # (1024, 1024)
    cross_v_w: mx.array    # (1024, 1024)
    cross_q_norm: mx.array
    cross_k_norm: mx.array
    cross_o_w: mx.array
    ffn_norm: mx.array
    ffn_gate_w: mx.array   # (3072, 1024)
    ffn_up_w: mx.array     # (3072, 1024)
    ffn_down_w: mx.array


class CohereAsrV2MLXModel:
    """Native MLX BF16 CohereAsrV2 encoder-decoder model."""

    def __init__(self, model_path: str | Path) -> None:
        # Cap Metal buffer cache to prevent multi-GB bloat across variable-length utterances
        mx.set_cache_limit(512 * 1024 * 1024)

        root = Path(model_path)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        enc_cfg, dec_cfg = cfg["encoder_config"], cfg["decoder_config"]

        self.enc_hidden = int(enc_cfg["hidden_size"])
        self.enc_layers_n = int(enc_cfg["num_hidden_layers"])
        self.enc_heads = int(enc_cfg["num_attention_heads"])
        self.enc_head_dim = self.enc_hidden // self.enc_heads
        self.enc_scale = self.enc_head_dim ** -0.5
        self.enc_eps = float(enc_cfg["rms_norm_eps"])
        self.enc_rope_base = float(enc_cfg["rope_parameters"]["rope_theta"])
        self.enc_conv_pad = (int(enc_cfg["conv_kernel_size"]) - 1) // 2
        ff_scale_f = float(enc_cfg["feed_forward_residual_scale"])
        self.enc_ff_scale = mx.array(ff_scale_f, dtype=mx.bfloat16)
        self.sub_channels = int(enc_cfg["subsampling_conv_channels"])
        self.num_mel_bins = int(enc_cfg["num_mel_bins"])

        self.dec_hidden = int(dec_cfg["hidden_size"])
        self.dec_layers_n = int(dec_cfg["num_hidden_layers"])
        self.dec_heads = int(dec_cfg["num_attention_heads"])
        self.dec_kv_heads = int(dec_cfg["num_key_value_heads"])
        self.dec_head_dim = int(dec_cfg["head_dim"])
        self.dec_inter = int(dec_cfg["intermediate_size"])
        self.dec_scale = self.dec_head_dim ** -0.5
        self.dec_eps = float(dec_cfg["rms_norm_eps"])
        self.dec_rope_base = float(dec_cfg["rope_parameters"]["rope_theta"])
        self.eos_token_id = int(cfg["eos_token_id"])

        raw = mx.load(str(root / "model.safetensors"))
        bf16 = lambda key: raw[key].astype(mx.bfloat16)

        c = self.sub_channels
        self.subsampler = SubsamplerWeights(
            conv0_w2d=bf16("encoder.pre_encode.conv.0.weight").reshape(c, 9),
            conv0_b=bf16("encoder.pre_encode.conv.0.bias"),
            conv2_w=bf16("encoder.pre_encode.conv.2.weight").transpose(0, 2, 3, 1),
            conv2_b=bf16("encoder.pre_encode.conv.2.bias"),
            conv3_w=bf16("encoder.pre_encode.conv.3.weight").reshape(c, c),
            conv3_b=bf16("encoder.pre_encode.conv.3.bias"),
            conv5_w=bf16("encoder.pre_encode.conv.5.weight").transpose(0, 2, 3, 1),
            conv5_b=bf16("encoder.pre_encode.conv.5.bias"),
            conv6_w=bf16("encoder.pre_encode.conv.6.weight").reshape(c, c),
            conv6_b=bf16("encoder.pre_encode.conv.6.bias"),
            out_w=bf16("encoder.pre_encode.out.weight"),
            out_b=bf16("encoder.pre_encode.out.bias"),
        )

        def load_ffn(prefix: str, idx: int) -> EncFFNWeights:
            fp = f"{prefix}.feed_forward{idx}"
            # Fold residual scale (0.5, exact power of 2 in BF16) into down projection
            down_w = (raw[f"{fp}.down_proj.weight"].astype(mx.float32) * ff_scale_f).astype(mx.bfloat16)
            down_b = (raw[f"{fp}.down_proj.bias"].astype(mx.float32) * ff_scale_f).astype(mx.bfloat16)
            return EncFFNWeights(
                norm=bf16(f"{prefix}.norm_feed_forward{idx}.weight"),
                gate_w=bf16(f"{fp}.gate_proj.weight"),
                gate_b=bf16(f"{fp}.gate_proj.bias"),
                up_w=bf16(f"{fp}.up_proj.weight"),
                up_b=bf16(f"{fp}.up_proj.bias"),
                down_w=down_w,
                down_b=down_b,
            )

        self.encoder_layers: list[EncoderLayerWeights] = []
        for i in range(self.enc_layers_n):
            p = f"encoder.layers.{i}"
            dw_w, dw_b = _fold_bn_into_dw_conv(
                raw[f"{p}.conv.depthwise_conv.weight"],
                raw[f"{p}.conv.depthwise_conv.bias"],
                raw[f"{p}.conv.batch_norm.weight"],
                raw[f"{p}.conv.batch_norm.bias"],
                raw[f"{p}.conv.batch_norm.running_mean"],
                raw[f"{p}.conv.batch_norm.running_var"],
            )
            pw1_w = bf16(f"{p}.conv.pointwise_conv1.weight").squeeze(-1)
            pw1_b = bf16(f"{p}.conv.pointwise_conv1.bias")
            self.encoder_layers.append(
                EncoderLayerWeights(
                    ff1=load_ffn(p, 1),
                    norm_sa=bf16(f"{p}.norm_self_att.weight"),
                    sa_q_w=bf16(f"{p}.self_attn.linear_q.weight"),
                    sa_k_w=bf16(f"{p}.self_attn.linear_k.weight"),
                    sa_v_w=bf16(f"{p}.self_attn.linear_v.weight"),
                    sa_q_norm=bf16(f"{p}.self_attn.q_norm.weight"),
                    sa_k_norm=bf16(f"{p}.self_attn.k_norm.weight"),
                    sa_out_w=bf16(f"{p}.self_attn.linear_out.weight"),
                    sa_out_b=bf16(f"{p}.self_attn.linear_out.bias"),
                    norm_conv=bf16(f"{p}.norm_conv.weight"),
                    conv_pw1_a_w=pw1_w[: self.enc_hidden],
                    conv_pw1_a_b=pw1_b[: self.enc_hidden],
                    conv_pw1_b_w=pw1_w[self.enc_hidden :],
                    conv_pw1_b_b=pw1_b[self.enc_hidden :],
                    conv_dw_w=dw_w,
                    conv_dw_b=dw_b,
                    conv_pw2_w=bf16(f"{p}.conv.pointwise_conv2.weight").squeeze(-1),
                    conv_pw2_b=bf16(f"{p}.conv.pointwise_conv2.bias"),
                    ff2=load_ffn(p, 2),
                )
            )

        self.enc_final_norm = bf16("encoder.final_norm.weight")
        self.encoder_bridge = bf16("transf_decoder._decoder.encoder_bridge.weight")
        self.embed_w = bf16("transf_decoder._decoder.embedding.token_embedding.weight")
        self.dec_final_norm = bf16("transf_decoder._decoder.final_norm.weight")

        self.decoder_layers: list[DecoderLayerWeights] = []
        for i in range(self.dec_layers_n):
            p = f"transf_decoder._decoder.layers.{i}"
            self.decoder_layers.append(
                DecoderLayerWeights(
                    self_norm=bf16(f"{p}.self_norm.weight"),
                    self_q_w=bf16(f"{p}.self_attention.q_proj.weight"),
                    self_k_w=bf16(f"{p}.self_attention.k_proj.weight"),
                    self_v_w=bf16(f"{p}.self_attention.v_proj.weight"),
                    self_q_norm=bf16(f"{p}.self_attention.q_norm.weight"),
                    self_k_norm=bf16(f"{p}.self_attention.k_norm.weight"),
                    self_o_w=bf16(f"{p}.self_attention.o_proj.weight"),
                    cross_norm=bf16(f"{p}.cross_norm.weight"),
                    cross_q_w=bf16(f"{p}.cross_attention.q_proj.weight"),
                    cross_k_w=bf16(f"{p}.cross_attention.k_proj.weight"),
                    cross_v_w=bf16(f"{p}.cross_attention.v_proj.weight"),
                    cross_q_norm=bf16(f"{p}.cross_attention.q_norm.weight"),
                    cross_k_norm=bf16(f"{p}.cross_attention.k_norm.weight"),
                    cross_o_w=bf16(f"{p}.cross_attention.o_proj.weight"),
                    ffn_norm=bf16(f"{p}.ffn_norm.weight"),
                    ffn_gate_w=bf16(f"{p}.ffn.gate_proj.weight"),
                    ffn_up_w=bf16(f"{p}.ffn.up_proj.weight"),
                    ffn_down_w=bf16(f"{p}.ffn.down_proj.weight"),
                )
            )

        # Pre-allocated int32 scalar offsets to avoid per-step array allocation in decode loop
        self._offsets = [mx.array(i, dtype=mx.int32) for i in range(512)]

        # Materialize all packed/folded weights and release raw safetensors dict
        to_eval: list[mx.array] = [
            self.enc_ff_scale, self.enc_final_norm, self.encoder_bridge, self.embed_w, self.dec_final_norm,
            *self._offsets,
            *self.subsampler.__dict__.values(),
        ]
        for layer in self.encoder_layers:
            for v in layer.__dict__.values():
                to_eval.extend(v.__dict__.values() if isinstance(v, EncFFNWeights) else [v])
        for layer in self.decoder_layers:
            to_eval.extend(layer.__dict__.values())
        mx.eval(*to_eval)
        del raw
        mx.clear_cache()

        # Single shapeless-compiled full encoder (subsampler + 24 Conformer blocks + bridge + cross-KV)
        sub = self.subsampler
        sub_ch = self.sub_channels
        enc_layers = self.encoder_layers
        dec_layers = self.decoder_layers
        enc_final_norm = self.enc_final_norm
        enc_bridge = self.encoder_bridge
        enc_eps, enc_pad, enc_dim = self.enc_eps, self.enc_conv_pad, self.enc_hidden
        h_n, h_d, enc_scale, rope_base = self.enc_heads, self.enc_head_dim, self.enc_scale, self.enc_rope_base
        dh_n, dh_d, dec_eps = self.dec_heads, self.dec_head_dim, self.dec_eps

        def _encode_all(patches):
            x = nn.silu(patches @ sub.conv0_w2d.T + sub.conv0_b)
            x = mx.conv2d(x, sub.conv2_w, stride=2, padding=1, groups=sub_ch) + sub.conv2_b
            x = nn.silu(x @ sub.conv3_w.T + sub.conv3_b)
            x = mx.conv2d(x, sub.conv5_w, stride=2, padding=1, groups=sub_ch) + sub.conv5_b
            x = nn.silu(x @ sub.conv6_w.T + sub.conv6_b)
            x = mx.flatten(x.transpose(0, 1, 3, 2), -2, -1) @ sub.out_w.T + sub.out_b

            for l in enc_layers:
                f1 = l.ff1
                h = mx.fast.rms_norm(x, f1.norm, enc_eps)
                x = x + ((nn.silu(h @ f1.gate_w.T + f1.gate_b) * (h @ f1.up_w.T + f1.up_b)) @ f1.down_w.T + f1.down_b)

                h = mx.fast.rms_norm(x, l.norm_sa, enc_eps)
                q = mx.fast.rms_norm(mx.unflatten(h @ l.sa_q_w.T, -1, (h_n, h_d)), l.sa_q_norm, enc_eps).transpose(0, 2, 1, 3)
                k = mx.fast.rms_norm(mx.unflatten(h @ l.sa_k_w.T, -1, (h_n, h_d)), l.sa_k_norm, enc_eps).transpose(0, 2, 1, 3)
                v = mx.unflatten(h @ l.sa_v_w.T, -1, (h_n, h_d)).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, h_d, traditional=False, base=rope_base, scale=1.0, offset=0)
                k = mx.fast.rope(k, h_d, traditional=False, base=rope_base, scale=1.0, offset=0)
                attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=enc_scale)
                x = x + (mx.flatten(attn.transpose(0, 2, 1, 3), -2, -1) @ l.sa_out_w.T + l.sa_out_b)

                h = mx.fast.rms_norm(x, l.norm_conv, enc_eps)
                h = (h @ l.conv_pw1_a_w.T + l.conv_pw1_a_b) * mx.sigmoid(h @ l.conv_pw1_b_w.T + l.conv_pw1_b_b)
                h = nn.silu(mx.conv1d(h, l.conv_dw_w, stride=1, padding=enc_pad, groups=enc_dim) + l.conv_dw_b)
                x = x + (h @ l.conv_pw2_w.T + l.conv_pw2_b)

                f2 = l.ff2
                h = mx.fast.rms_norm(x, f2.norm, enc_eps)
                x = x + ((nn.silu(h @ f2.gate_w.T + f2.gate_b) * (h @ f2.up_w.T + f2.up_b)) @ f2.down_w.T + f2.down_b)

            enc_proj = mx.fast.rms_norm(x, enc_final_norm, enc_eps) @ enc_bridge.T
            out: list[mx.array] = []
            for dl in dec_layers:
                ck = mx.fast.rms_norm(mx.unflatten(enc_proj @ dl.cross_k_w.T, -1, (dh_n, dh_d)), dl.cross_k_norm, dec_eps).transpose(0, 2, 1, 3)
                cv = mx.unflatten(enc_proj @ dl.cross_v_w.T, -1, (dh_n, dh_d)).transpose(0, 2, 1, 3)
                out.append(ck)
                out.append(cv)
            return out

        self._encode_fn = mx.compile(_encode_all, shapeless=True)
        self._prefill_cache: dict[tuple[int, int], Callable] = {}
        self._dec_step_cache: dict[int, Callable] = {}
        self._prompt_arr_cache: dict[tuple[int, ...], mx.array] = {}

    def _get_prompt_array(self, prompt_ids: list[int]) -> mx.array:
        key = tuple(prompt_ids)
        arr = self._prompt_arr_cache.get(key)
        if arr is None:
            arr = mx.array(prompt_ids, dtype=mx.int32)
            if len(self._prompt_arr_cache) < 64:
                mx.eval(arr)
                self._prompt_arr_cache[key] = arr
        return arr

    def _get_compiled_prefill(self, prompt_len: int, cache_len: int) -> Callable:
        key = (prompt_len, cache_len)
        fn = self._prefill_cache.get(key)
        if fn is not None:
            return fn

        pad_len = cache_len - prompt_len
        zero_pad = (
            mx.zeros((1, self.dec_kv_heads, pad_len, self.dec_head_dim), dtype=mx.bfloat16)
            if pad_len > 0
            else None
        )
        last_idx = self._offsets[prompt_len - 1] if prompt_len - 1 < len(self._offsets) else mx.array(prompt_len - 1, dtype=mx.int32)
        if zero_pad is not None:
            mx.eval(zero_pad)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_kv_heads, dec_hd = (
            self.dec_hidden, self.dec_heads, self.dec_kv_heads, self.dec_head_dim,
        )
        sa_mask = "causal" if prompt_len > 1 else None

        def _dec_prefill(p_arr, ck0, cv0, ck1, cv1, ck2, cv2, ck3, cv3):
            x = embed_w[p_arr]  # (P, 1024)
            cks, cvs = [ck0, ck1, ck2, ck3], [cv0, cv1, cv2, cv3]
            kcs: list[mx.array] = []
            vcs: list[mx.array] = []

            for i, l in enumerate(dec_layers):
                h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                q = mx.fast.rms_norm((h @ l.self_q_w.T).reshape(1, prompt_len, dec_heads, dec_hd), l.self_q_norm, dec_eps).transpose(0, 2, 1, 3)
                k = mx.fast.rms_norm((h @ l.self_k_w.T).reshape(1, prompt_len, dec_kv_heads, dec_hd), l.self_k_norm, dec_eps).transpose(0, 2, 1, 3)
                v = (h @ l.self_v_w.T).reshape(1, prompt_len, dec_kv_heads, dec_hd).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                if zero_pad is not None:
                    kcs.append(mx.concatenate([k, zero_pad], axis=2))
                    vcs.append(mx.concatenate([v, zero_pad], axis=2))
                else:
                    kcs.append(k)
                    vcs.append(v)
                sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=dec_scale, mask=sa_mask)
                x = mx.addmm(x, sa.transpose(0, 2, 1, 3).reshape(prompt_len, dec_hidden), l.self_o_w.T)

                h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                cq = mx.fast.rms_norm((h @ l.cross_q_w.T).reshape(1, prompt_len, dec_heads, dec_hd), l.cross_q_norm, dec_eps).transpose(0, 2, 1, 3)
                ca = mx.fast.scaled_dot_product_attention(cq, cks[i], cvs[i], scale=dec_scale)
                x = mx.addmm(x, ca.transpose(0, 2, 1, 3).reshape(prompt_len, dec_hidden), l.cross_o_w.T)

                h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                x = mx.addmm(x, nn.silu(h @ l.ffn_gate_w.T) * (h @ l.ffn_up_w.T), l.ffn_down_w.T)

            last_x = mx.take(x, last_idx, axis=0).reshape(1, dec_hidden)
            last_h = mx.fast.rms_norm(last_x, final_norm, dec_eps)
            next_tok = mx.argmax((last_h @ embed_w.T)[0], axis=-1)
            return next_tok, kcs[0], vcs[0], kcs[1], vcs[1], kcs[2], vcs[2], kcs[3], vcs[3]

        fn = mx.compile(_dec_prefill, shapeless=True)
        self._prefill_cache[key] = fn
        return fn

    def _get_compiled_dec_step(self, cache_len: int) -> Callable:
        fn = self._dec_step_cache.get(cache_len)
        if fn is not None:
            return fn

        pos_row = mx.arange(cache_len, dtype=mx.int32).reshape(1, 1, 1, cache_len)
        mx.eval(pos_row)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_kv_heads, dec_hd = (
            self.dec_hidden, self.dec_heads, self.dec_kv_heads, self.dec_head_dim,
        )

        def _dec_step(
            tok,
            kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3,
            ck0, cv0, ck1, cv1, ck2, cv2, ck3, cv3,
            offset,
        ):
            x = embed_w[tok].reshape(1, dec_hidden)
            kcs, vcs = [kc0, kc1, kc2, kc3], [vc0, vc1, vc2, vc3]
            cks, cvs = [ck0, ck1, ck2, ck3], [cv0, cv1, cv2, cv3]
            mask = pos_row <= offset

            for i, l in enumerate(dec_layers):
                h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                q = mx.fast.rms_norm((h @ l.self_q_w.T).reshape(1, dec_heads, 1, dec_hd), l.self_q_norm, dec_eps)
                k = mx.fast.rms_norm((h @ l.self_k_w.T).reshape(1, dec_kv_heads, 1, dec_hd), l.self_k_norm, dec_eps)
                v = (h @ l.self_v_w.T).reshape(1, dec_kv_heads, 1, dec_hd)
                q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                kcs[i] = mx.slice_update(kcs[i], k, offset, axes=[2])
                vcs[i] = mx.slice_update(vcs[i], v, offset, axes=[2])
                sa = mx.fast.scaled_dot_product_attention(q, kcs[i], vcs[i], scale=dec_scale, mask=mask).reshape(1, dec_hidden)
                x = mx.addmm(x, sa, l.self_o_w.T)

                h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                cq = mx.fast.rms_norm((h @ l.cross_q_w.T).reshape(1, dec_heads, 1, dec_hd), l.cross_q_norm, dec_eps)
                ca = mx.fast.scaled_dot_product_attention(cq, cks[i], cvs[i], scale=dec_scale).reshape(1, dec_hidden)
                x = mx.addmm(x, ca, l.cross_o_w.T)

                h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                x = mx.addmm(x, nn.silu(h @ l.ffn_gate_w.T) * (h @ l.ffn_up_w.T), l.ffn_down_w.T)

            h = mx.fast.rms_norm(x, final_norm, dec_eps)
            next_tok = mx.argmax((h @ embed_w.T)[0], axis=-1)
            return next_tok, kcs[0], vcs[0], kcs[1], vcs[1], kcs[2], vcs[2], kcs[3], vcs[3]

        fn = mx.compile(_dec_step, shapeless=True)
        self._dec_step_cache[cache_len] = fn
        return fn

    def encode(self, input_features: mx.array, valid_len: int | None = None) -> list[tuple[mx.array, mx.array]]:
        """Run subsampler + 24 Conformer blocks + folded bridge and precompute decoder cross-attention K/V."""
        x = input_features[:, :valid_len, :] if (valid_len is not None and valid_len < input_features.shape[1]) else input_features

        # Build exact 3x3 stride-2 im2col patches for conv0, then run single shapeless-compiled encoder
        t_in = x.shape[1]
        t_out0 = (t_in - 1) // 2 + 1
        xp = mx.pad(x, [(0, 0), (1, max(1, 2 * t_out0 - t_in)), (1, 1)])
        t_end, f_end = 2 * t_out0, self.num_mel_bins
        patches = mx.stack(
            [xp[:, dr : dr + t_end : 2, df : df + f_end : 2] for dr in range(3) for df in range(3)], axis=-1
        )
        flat_kv = self._encode_fn(patches)
        return [(flat_kv[2 * i], flat_kv[2 * i + 1]) for i in range(self.dec_layers_n)]

    def _decoder_prefill_layer(
        self,
        layer: DecoderLayerWeights,
        x: mx.array,
        cross_k: mx.array,
        cross_v: mx.array,
    ) -> mx.array:
        bsz, seq_len, _ = x.shape
        dh_n, dkv_n, dh_d = self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        eps, scale = self.dec_eps, self.dec_scale

        h = mx.fast.rms_norm(x, layer.self_norm, eps)
        q = mx.fast.rms_norm((h @ layer.self_q_w.T).reshape(bsz, seq_len, dh_n, dh_d), layer.self_q_norm, eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm((h @ layer.self_k_w.T).reshape(bsz, seq_len, dkv_n, dh_d), layer.self_k_norm, eps).transpose(0, 2, 1, 3)
        v = (h @ layer.self_v_w.T).reshape(bsz, seq_len, dkv_n, dh_d).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, dh_d, traditional=False, base=self.dec_rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, dh_d, traditional=False, base=self.dec_rope_base, scale=1.0, offset=0)

        sa_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if seq_len > 1 else None)
        x = x + (sa_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dec_hidden) @ layer.self_o_w.T)

        cq = mx.fast.rms_norm(
            (mx.fast.rms_norm(x, layer.cross_norm, eps) @ layer.cross_q_w.T).reshape(bsz, seq_len, dh_n, dh_d),
            layer.cross_q_norm,
            eps,
        ).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(cq, cross_k, cross_v, scale=scale)
        x = x + (ca_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dec_hidden) @ layer.cross_o_w.T)

        h = mx.fast.rms_norm(x, layer.ffn_norm, eps)
        return x + ((nn.silu(h @ layer.ffn_gate_w.T) * (h @ layer.ffn_up_w.T)) @ layer.ffn_down_w.T)

    def greedy_decode(
        self,
        prompt_ids: list[int],
        cross_kv: list[tuple[mx.array, mx.array]],
        max_new_tokens: int = 256,
    ) -> list[int]:
        """Run compiled 4-layer prefill + compiled greedy decode with growing KV cache (80->264) and 1-token async pipelining."""
        prompt_len = len(prompt_ids)
        if max_new_tokens <= 0:
            return list(prompt_ids)

        needed = prompt_len + max_new_tokens
        max_cache = 264 if needed <= 264 else ((needed + 63) // 64) * 64
        init_cache = 80
        cache_len = init_cache if (init_cache > prompt_len and init_cache < max_cache) else max_cache

        (ck0, cv0), (ck1, cv1), (ck2, cv2), (ck3, cv3) = cross_kv
        prefill_fn = self._get_compiled_prefill(prompt_len, cache_len)
        next_tok, kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3 = prefill_fn(
            self._get_prompt_array(prompt_ids), ck0, cv0, ck1, cv1, ck2, cv2, ck3, cv3,
        )
        mx.async_eval(next_tok)

        dec_step_fn = self._get_compiled_dec_step(cache_len)
        offsets = self._offsets
        out_ids, eos, offset = list(prompt_ids), self.eos_token_id, prompt_len

        for step in range(max_new_tokens):
            if step + 1 < max_new_tokens:
                if offset >= cache_len:
                    new_cache = max_cache if offset < max_cache else ((offset + 64) // 64) * 64
                    pad_spec = [(0, 0), (0, 0), (0, new_cache - cache_len), (0, 0)]
                    kc0 = mx.pad(kc0, pad_spec)
                    vc0 = mx.pad(vc0, pad_spec)
                    kc1 = mx.pad(kc1, pad_spec)
                    vc1 = mx.pad(vc1, pad_spec)
                    kc2 = mx.pad(kc2, pad_spec)
                    vc2 = mx.pad(vc2, pad_spec)
                    kc3 = mx.pad(kc3, pad_spec)
                    vc3 = mx.pad(vc3, pad_spec)
                    cache_len = new_cache
                    dec_step_fn = self._get_compiled_dec_step(cache_len)

                off_arr = offsets[offset] if offset < len(offsets) else mx.array(offset, dtype=mx.int32)
                queued_tok, kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3 = dec_step_fn(
                    next_tok,
                    kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3,
                    ck0, cv0, ck1, cv1, ck2, cv2, ck3, cv3,
                    off_arr,
                )
                mx.async_eval(queued_tok)
            else:
                queued_tok = None

            tok_val = int(next_tok.item())
            out_ids.append(tok_val)
            if tok_val == eos or queued_tok is None:
                break
            next_tok = queued_tok
            offset += 1

        return out_ids

    def teacher_forced_logits(
        self,
        input_features: mx.array,
        valid_len: int | None,
        dec_input_ids: list[int],
        prompt_len: int,
    ) -> mx.array:
        """Compute teacher-forced next-token logits for positions [prompt_len - 1 :]."""
        cross_kv = self.encode(input_features, valid_len=valid_len)
        x = self.embed_w[mx.array(dec_input_ids, dtype=mx.int32)][None, :, :]
        for i, layer in enumerate(self.decoder_layers):
            x = self._decoder_prefill_layer(layer, x, cross_kv[i][0], cross_kv[i][1])
        x = mx.fast.rms_norm(x[:, prompt_len - 1 :, :], self.dec_final_norm, self.dec_eps)
        return (x @ self.embed_w.T)[0].astype(mx.float32)
