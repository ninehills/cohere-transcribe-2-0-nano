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
    sa_qkv_w: mx.array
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
    self_qkv_w: mx.array   # (2048, 1024) = q(1024) + k(512) + v(512)
    self_q_norm: mx.array
    self_k_norm: mx.array
    self_o_w: mx.array
    cross_norm: mx.array
    cross_q_w: mx.array
    cross_kv_w: mx.array   # (2048, 1024) = k(1024) + v(1024)
    cross_q_norm: mx.array
    cross_k_norm: mx.array
    cross_o_w: mx.array
    ffn_norm: mx.array
    ffn_gu_w: mx.array     # (6144, 1024)
    ffn_down_w: mx.array


class CohereAsrV2MLXModel:
    """Native MLX BF16 CohereAsrV2 encoder-decoder model."""

    def __init__(self, model_path: str | Path) -> None:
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
        self.enc_ff_scale = mx.array(float(enc_cfg["feed_forward_residual_scale"]), dtype=mx.bfloat16)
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
            return EncFFNWeights(
                norm=bf16(f"{prefix}.norm_feed_forward{idx}.weight"),
                gate_w=bf16(f"{fp}.gate_proj.weight"),
                gate_b=bf16(f"{fp}.gate_proj.bias"),
                up_w=bf16(f"{fp}.up_proj.weight"),
                up_b=bf16(f"{fp}.up_proj.bias"),
                down_w=bf16(f"{fp}.down_proj.weight"),
                down_b=bf16(f"{fp}.down_proj.bias"),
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
                    sa_qkv_w=mx.concatenate(
                        [bf16(f"{p}.self_attn.linear_{k}.weight") for k in ("q", "k", "v")], axis=0
                    ),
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
                    self_qkv_w=mx.concatenate(
                        [bf16(f"{p}.self_attention.{k}_proj.weight") for k in ("q", "k", "v")], axis=0
                    ),
                    self_q_norm=bf16(f"{p}.self_attention.q_norm.weight"),
                    self_k_norm=bf16(f"{p}.self_attention.k_norm.weight"),
                    self_o_w=bf16(f"{p}.self_attention.o_proj.weight"),
                    cross_norm=bf16(f"{p}.cross_norm.weight"),
                    cross_q_w=bf16(f"{p}.cross_attention.q_proj.weight"),
                    cross_kv_w=mx.concatenate(
                        [bf16(f"{p}.cross_attention.{k}_proj.weight") for k in ("k", "v")], axis=0
                    ),
                    cross_q_norm=bf16(f"{p}.cross_attention.q_norm.weight"),
                    cross_k_norm=bf16(f"{p}.cross_attention.k_norm.weight"),
                    cross_o_w=bf16(f"{p}.cross_attention.o_proj.weight"),
                    ffn_norm=bf16(f"{p}.ffn_norm.weight"),
                    ffn_gu_w=mx.concatenate(
                        [bf16(f"{p}.ffn.gate_proj.weight"), bf16(f"{p}.ffn.up_proj.weight")], axis=0
                    ),
                    ffn_down_w=bf16(f"{p}.ffn.down_proj.weight"),
                )
            )

        # Static index constants for shapeless-compiled decoder step (avoids dynamic Slice)
        self._idx0 = mx.array(0, dtype=mx.int32)
        self._idx1 = mx.array(1, dtype=mx.int32)
        self._q_head_idx = mx.arange(0, self.dec_heads, dtype=mx.int32)
        self._k_head_idx = mx.arange(self.dec_heads, self.dec_heads + self.dec_kv_heads, dtype=mx.int32)
        self._v_head_idx = mx.arange(
            self.dec_heads + self.dec_kv_heads, self.dec_heads + 2 * self.dec_kv_heads, dtype=mx.int32
        )

        # Materialize all packed/folded weights and release raw safetensors dict
        to_eval: list[mx.array] = [
            self.enc_ff_scale, self.enc_final_norm, self.encoder_bridge, self.embed_w, self.dec_final_norm,
            self._idx0, self._idx1, self._q_head_idx, self._k_head_idx, self._v_head_idx,
            *self.subsampler.__dict__.values(),
        ]
        for layer in self.encoder_layers:
            for v in layer.__dict__.values():
                to_eval.extend(v.__dict__.values() if isinstance(v, EncFFNWeights) else [v])
        for layer in self.decoder_layers:
            to_eval.extend(layer.__dict__.values())
        mx.eval(*to_eval)
        del raw

        # Shapeless-compiled encoder FFN & Conv blocks (compile once, work for any T_enc)
        enc_eps, enc_pad, enc_dim = self.enc_eps, self.enc_conv_pad, self.enc_hidden

        def _enc_ff(x, norm, gw, gb, uw, ub, dw, db, ff_scale):
            h = mx.fast.rms_norm(x, norm, enc_eps)
            return x + ff_scale * ((nn.silu(h @ gw.T + gb) * (h @ uw.T + ub)) @ dw.T + db)

        def _enc_conv(x, norm, aw, ab, bw, bb, dww, dwb, p2w, p2b):
            h = mx.fast.rms_norm(x, norm, enc_eps)
            h = (h @ aw.T + ab) * mx.sigmoid(h @ bw.T + bb)
            h = nn.silu(mx.conv1d(h, dww, stride=1, padding=enc_pad, groups=enc_dim) + dwb)
            return x + (h @ p2w.T + p2b)

        self._enc_ff_fn = mx.compile(_enc_ff, shapeless=True)
        self._enc_conv_fn = mx.compile(_enc_conv, shapeless=True)
        self._dec_step_cache: dict[int, tuple[Callable, mx.array, mx.array]] = {}

    def _get_compiled_dec_step(self, cache_len: int) -> tuple[Callable, mx.array, mx.array]:
        entry = self._dec_step_cache.get(cache_len)
        if entry is not None:
            return entry

        pos_col = mx.arange(cache_len, dtype=mx.int32).reshape(1, 1, cache_len, 1)
        pos_row = mx.arange(cache_len, dtype=mx.int32).reshape(1, 1, 1, cache_len)
        mx.eval(pos_col, pos_row)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_hd, dec_inter = self.dec_hidden, self.dec_heads, self.dec_head_dim, self.dec_inter
        qkv_heads = self.dec_heads + 2 * self.dec_kv_heads
        idx0, idx1, q_idx, k_idx, v_idx = (
            self._idx0, self._idx1, self._q_head_idx, self._k_head_idx, self._v_head_idx,
        )

        def _dec_step(
            tok,
            kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3,
            ck0, cv0, ck1, cv1, ck2, cv2, ck3, cv3,
            offset, p_col, p_row,
        ):
            x = embed_w[tok].reshape(1, 1, dec_hidden)
            kcs, vcs = [kc0, kc1, kc2, kc3], [vc0, vc1, vc2, vc3]
            cks, cvs = [ck0, ck1, ck2, ck3], [cv0, cv1, cv2, cv3]
            eq = p_col == offset
            mask = p_row <= offset

            for i, l in enumerate(dec_layers):
                h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                qkv = (h @ l.self_qkv_w.T).reshape(1, 1, qkv_heads, dec_hd)
                q = mx.fast.rms_norm(mx.take(qkv, q_idx, axis=2), l.self_q_norm, dec_eps).transpose(0, 2, 1, 3)
                k = mx.fast.rms_norm(mx.take(qkv, k_idx, axis=2), l.self_k_norm, dec_eps).transpose(0, 2, 1, 3)
                v = mx.take(qkv, v_idx, axis=2).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                kcs[i] = mx.where(eq, k, kcs[i])
                vcs[i] = mx.where(eq, v, vcs[i])
                sa = mx.fast.scaled_dot_product_attention(q, kcs[i], vcs[i], scale=dec_scale, mask=mask)
                x = x + (sa.transpose(0, 2, 1, 3).reshape(1, 1, dec_hidden) @ l.self_o_w.T)

                h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                cq = mx.fast.rms_norm(
                    (h @ l.cross_q_w.T).reshape(1, 1, dec_heads, dec_hd), l.cross_q_norm, dec_eps
                ).transpose(0, 2, 1, 3)
                ca = mx.fast.scaled_dot_product_attention(cq, cks[i], cvs[i], scale=dec_scale)
                x = x + (ca.transpose(0, 2, 1, 3).reshape(1, 1, dec_hidden) @ l.cross_o_w.T)

                h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                gu = (h @ l.ffn_gu_w.T).reshape(1, 1, 2, dec_inter)
                x = x + ((nn.silu(mx.take(gu, idx0, axis=2)) * mx.take(gu, idx1, axis=2)) @ l.ffn_down_w.T)

            h = mx.fast.rms_norm(x, final_norm, dec_eps)
            next_tok = mx.argmax((h @ embed_w.T)[0, 0], axis=-1)
            return next_tok, kcs[0], vcs[0], kcs[1], vcs[1], kcs[2], vcs[2], kcs[3], vcs[3]

        entry = (mx.compile(_dec_step, shapeless=True), pos_col, pos_row)
        self._dec_step_cache[cache_len] = entry
        return entry

    def encode(self, input_features: mx.array, valid_len: int | None = None) -> list[tuple[mx.array, mx.array]]:
        """Run subsampler + 24 Conformer blocks + bridge and precompute decoder cross-attention K/V."""
        x = input_features[:, :valid_len, :] if (valid_len is not None and valid_len < input_features.shape[1]) else input_features

        # Subsampler: conv0 via exact 3x3 stride-2 im2col GEMM
        s = self.subsampler
        t_in = x.shape[1]
        t_out0 = (t_in - 1) // 2 + 1
        xp = mx.pad(x, [(0, 0), (1, max(1, 2 * t_out0 - t_in)), (1, 1)])
        t_end, f_end = 2 * t_out0, self.num_mel_bins
        patches = mx.stack(
            [xp[:, dr : dr + t_end : 2, df : df + f_end : 2] for dr in range(3) for df in range(3)], axis=-1
        )
        x = nn.silu(patches @ s.conv0_w2d.T + s.conv0_b)
        x = mx.conv2d(x, s.conv2_w, stride=2, padding=1, groups=self.sub_channels) + s.conv2_b
        x = nn.silu(x @ s.conv3_w.T + s.conv3_b)
        x = mx.conv2d(x, s.conv5_w, stride=2, padding=1, groups=self.sub_channels) + s.conv5_b
        x = nn.silu(x @ s.conv6_w.T + s.conv6_b)

        # Match HF NCHW -> (B, T, C, F) -> (B, T, C*F) flattening order
        bsz, t_enc, f_enc, c_enc = x.shape
        x = x.transpose(0, 1, 3, 2).reshape(bsz, t_enc, c_enc * f_enc) @ s.out_w.T + s.out_b

        eps, h_n, h_d, scale = self.enc_eps, self.enc_heads, self.enc_head_dim, self.enc_scale
        rope_base, ff_scale, enc_dim = self.enc_rope_base, self.enc_ff_scale, self.enc_hidden
        ff_fn, conv_fn = self._enc_ff_fn, self._enc_conv_fn

        for layer in self.encoder_layers:
            f1 = layer.ff1
            x = ff_fn(x, f1.norm, f1.gate_w, f1.gate_b, f1.up_w, f1.up_b, f1.down_w, f1.down_b, ff_scale)

            h = mx.fast.rms_norm(x, layer.norm_sa, eps)
            q, k, v = mx.split(h @ layer.sa_qkv_w.T, 3, axis=-1)
            q = mx.fast.rms_norm(q.reshape(bsz, t_enc, h_n, h_d), layer.sa_q_norm, eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k.reshape(bsz, t_enc, h_n, h_d), layer.sa_k_norm, eps).transpose(0, 2, 1, 3)
            v = v.reshape(bsz, t_enc, h_n, h_d).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, h_d, traditional=False, base=rope_base, scale=1.0, offset=0)
            k = mx.fast.rope(k, h_d, traditional=False, base=rope_base, scale=1.0, offset=0)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            x = x + (attn.transpose(0, 2, 1, 3).reshape(bsz, t_enc, enc_dim) @ layer.sa_out_w.T + layer.sa_out_b)

            x = conv_fn(
                x, layer.norm_conv, layer.conv_pw1_a_w, layer.conv_pw1_a_b,
                layer.conv_pw1_b_w, layer.conv_pw1_b_b, layer.conv_dw_w, layer.conv_dw_b,
                layer.conv_pw2_w, layer.conv_pw2_b,
            )

            f2 = layer.ff2
            x = ff_fn(x, f2.norm, f2.gate_w, f2.gate_b, f2.up_w, f2.up_b, f2.down_w, f2.down_b, ff_scale)

        enc_proj = mx.fast.rms_norm(x, self.enc_final_norm, eps) @ self.encoder_bridge.T

        # Precompute cross-attention K/V once per utterance
        cross_kv: list[tuple[mx.array, mx.array]] = []
        dh_n, dh_d, dec_eps = self.dec_heads, self.dec_head_dim, self.dec_eps
        for layer in self.decoder_layers:
            ck, cv = mx.split(enc_proj @ layer.cross_kv_w.T, 2, axis=-1)
            ck = mx.fast.rms_norm(ck.reshape(bsz, t_enc, dh_n, dh_d), layer.cross_k_norm, dec_eps).transpose(0, 2, 1, 3)
            cv = cv.reshape(bsz, t_enc, dh_n, dh_d).transpose(0, 2, 1, 3)
            cross_kv.append((ck, cv))
        return cross_kv

    def _decoder_prefill_layer(
        self,
        layer: DecoderLayerWeights,
        x: mx.array,
        cross_k: mx.array,
        cross_v: mx.array,
        k_cache: mx.array | None,
        v_cache: mx.array | None,
    ) -> mx.array:
        bsz, seq_len, _ = x.shape
        dh_n, dkv_n, dh_d = self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        q_dim, kv_dim, eps, scale = dh_n * dh_d, dkv_n * dh_d, self.dec_eps, self.dec_scale

        qkv = mx.fast.rms_norm(x, layer.self_norm, eps) @ layer.self_qkv_w.T
        q = mx.fast.rms_norm(qkv[..., :q_dim].reshape(bsz, seq_len, dh_n, dh_d), layer.self_q_norm, eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(
            qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seq_len, dkv_n, dh_d), layer.self_k_norm, eps
        ).transpose(0, 2, 1, 3)
        v = qkv[..., q_dim + kv_dim :].reshape(bsz, seq_len, dkv_n, dh_d).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, dh_d, traditional=False, base=self.dec_rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, dh_d, traditional=False, base=self.dec_rope_base, scale=1.0, offset=0)

        if k_cache is not None and v_cache is not None:
            k_cache[:, :, :seq_len, :] = k
            v_cache[:, :, :seq_len, :] = v

        sa_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if seq_len > 1 else None)
        x = x + (sa_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dec_hidden) @ layer.self_o_w.T)

        cq = mx.fast.rms_norm(
            (mx.fast.rms_norm(x, layer.cross_norm, eps) @ layer.cross_q_w.T).reshape(bsz, seq_len, dh_n, dh_d),
            layer.cross_q_norm,
            eps,
        ).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(cq, cross_k, cross_v, scale=scale)
        x = x + (ca_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dec_hidden) @ layer.cross_o_w.T)

        gate, up = mx.split(mx.fast.rms_norm(x, layer.ffn_norm, eps) @ layer.ffn_gu_w.T, 2, axis=-1)
        return x + ((nn.silu(gate) * up) @ layer.ffn_down_w.T)

    def greedy_decode(
        self,
        prompt_ids: list[int],
        cross_kv: list[tuple[mx.array, mx.array]],
        max_new_tokens: int = 256,
    ) -> list[int]:
        """Run prefill + compiled greedy decoding with static self-KV cache and 1-token async pipelining."""
        prompt_len = len(prompt_ids)
        if max_new_tokens <= 0:
            return list(prompt_ids)

        needed = prompt_len + max_new_tokens
        cache_len = 264 if needed <= 264 else ((needed + 63) // 64) * 64
        dec_step_fn, pos_col, pos_row = self._get_compiled_dec_step(cache_len)

        k_caches = [
            mx.zeros((1, self.dec_kv_heads, cache_len, self.dec_head_dim), dtype=mx.bfloat16)
            for _ in range(self.dec_layers_n)
        ]
        v_caches = [
            mx.zeros((1, self.dec_kv_heads, cache_len, self.dec_head_dim), dtype=mx.bfloat16)
            for _ in range(self.dec_layers_n)
        ]

        x = self.embed_w[mx.array(prompt_ids, dtype=mx.int32)][None, :, :]
        for i, layer in enumerate(self.decoder_layers):
            x = self._decoder_prefill_layer(layer, x, cross_kv[i][0], cross_kv[i][1], k_caches[i], v_caches[i])

        last_h = mx.fast.rms_norm(x[:, -1:, :], self.dec_final_norm, self.dec_eps)
        next_tok = mx.argmax((last_h @ self.embed_w.T)[0, 0], axis=-1)
        mx.async_eval(next_tok)

        (ck0, cv0), (ck1, cv1), (ck2, cv2), (ck3, cv3) = cross_kv
        kc0, kc1, kc2, kc3 = k_caches
        vc0, vc1, vc2, vc3 = v_caches
        out_ids, eos, offset = list(prompt_ids), self.eos_token_id, prompt_len

        for step in range(max_new_tokens):
            if step + 1 < max_new_tokens:
                queued_tok, kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3 = dec_step_fn(
                    next_tok,
                    kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3,
                    ck0, cv0, ck1, cv1, ck2, cv2, ck3, cv3,
                    mx.array(offset, dtype=mx.int32), pos_col, pos_row,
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
            x = self._decoder_prefill_layer(layer, x, cross_kv[i][0], cross_kv[i][1], None, None)
        x = mx.fast.rms_norm(x[:, prompt_len - 1 :, :], self.dec_final_norm, self.dec_eps)
        return (x @ self.embed_w.T)[0].astype(mx.float32)
