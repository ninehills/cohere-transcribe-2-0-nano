"""Unified native Apple MLX BF16 inference engine for Cohere Transcribe 2.0 (nano & 2.0)."""

from __future__ import annotations

import json
import os
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .audio import load_audio_16k_mono
from .features import NativeMelFeatureExtractor
from .mlx_model import QUANT_MODES, CohereAsrV2MLXModel
from .presets import ModelPreset, get_preset, resolve_model_dir
from .segmenter import segment_waveform
from .tokenizer import SimpleTokenizer

DEFAULT_PRESET = "nano"
_NO_SPACE_LANGS = {"zh", "ja"}


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
    )


def _is_cjk_script(text: str) -> bool:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    return 2 * sum(_is_cjk_char(ch) for ch in letters) > len(letters)


@dataclass
class TranscribeResult:
    text: str
    token_ids: list[int]
    prompt_len: int
    num_generated_tokens: int
    prep_ms: float
    enc_ms: float
    dec_ms: float
    total_ms: float
    num_chunks: int = 1


class CohereTranscribeEngine:
    """Unified single-concurrency MLX BF16 ASR engine for Cohere Transcribe 2.0 Nano & 2.0."""

    backend_name: str = "mlx-bf16"

    def __init__(
        self,
        model_path: str | Path | None = None,
        preset: str | ModelPreset | None = None,
        device: str = "mlx",
        dtype: object = mx.bfloat16,
        feature_backend: str | None = None,
        fft_workers: int | None = None,
        cache_limit_mb: int | None = None,
        init_kv_cache_len: int | None = None,
        quant_mode: str | None = None,
    ) -> None:
        target = preset if preset is not None else (model_path if model_path is not None else DEFAULT_PRESET)
        root, resolved_preset = resolve_model_dir(target)
        self.preset: ModelPreset | None = resolved_preset
        self.preset_name: str = resolved_preset.name if resolved_preset is not None else root.name
        self.model_path = str(root)
        self.device = device
        self.dtype = dtype

        eff_quant = (
            quant_mode
            if quant_mode is not None
            else (resolved_preset.quant_mode if resolved_preset is not None else "bf16")
        )
        if eff_quant not in QUANT_MODES:
            valid = ", ".join(QUANT_MODES.keys())
            raise ValueError(f"Unknown quant_mode {eff_quant!r}. Valid modes: {valid}")
        self.quant_mode = eff_quant
        self.backend_name = f"mlx-{eff_quant}"

        proc_cfg_path = root / "processor_config.json"
        self._proc_cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8")) if proc_cfg_path.exists() else {}

        fe_backend = feature_backend or os.environ.get("COHERE_MEL_BACKEND", "mlx")
        fe_workers = fft_workers if fft_workers is not None else int(os.environ.get("COHERE_MEL_WORKERS", "2"))
        self.feature_extractor = NativeMelFeatureExtractor.from_model_dir(
            root, backend=fe_backend, fft_workers=fe_workers
        )
        self._fast_path_max_samples = int(
            round(self.feature_extractor.fast_path_threshold_s * self.feature_extractor.sampling_rate)
        )
        self.tokenizer = SimpleTokenizer(root / "tokenizer.json")

        eff_cache_mb = (
            cache_limit_mb
            if cache_limit_mb is not None
            else (resolved_preset.cache_limit_mb if resolved_preset is not None else 512)
        )
        eff_init_kv = (
            init_kv_cache_len
            if init_kv_cache_len is not None
            else (resolved_preset.init_kv_cache_len if resolved_preset is not None else 80)
        )
        self.model = CohereAsrV2MLXModel(
            self.model_path,
            cache_limit_mb=eff_cache_mb,
            init_kv_cache_len=eff_init_kv,
            quant_mode=eff_quant,
        )

        self._prompt_template: list[str] = self._proc_cfg.get(
            "prompt_template",
            ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"],
        )
        self._prompt_slots: dict = self._proc_cfg.get("prompt_slots", {})
        self._prompt_cache: dict[tuple[str | None, str], list[int]] = {}

    @classmethod
    def from_preset(cls, name: str = DEFAULT_PRESET, **kwargs) -> "CohereTranscribeEngine":
        return cls(preset=get_preset(name), **kwargs)

    def synchronize(self) -> None:
        mx.synchronize()

    def _get_prompt_ids(self, language: str | None, transcript_mode: str) -> list[int]:
        key = (language, transcript_mode)
        prompt_ids = self._prompt_cache.get(key)
        if prompt_ids is None:
            lang_slot = self._prompt_slots.get("language", {})
            mode_slot = self._prompt_slots.get("transcript_mode", {})
            lang_val = language if language is not None else lang_slot.get("auto", "unklang")
            mode_val = transcript_mode if transcript_mode is not None else mode_slot.get("default", "verbatim")

            ids: list[int] = []
            for tok_tmpl in self._prompt_template:
                tok = tok_tmpl.format(language=lang_val, transcript_mode=mode_val)
                tid = self.tokenizer.token_to_id(tok)
                if tid is None:
                    raise ValueError(f"Unknown prompt token {tok!r} for language={language!r}, mode={transcript_mode!r}")
                ids.append(int(tid))
            prompt_ids = ids
            self._prompt_cache[key] = prompt_ids
        return prompt_ids

    def _extract_features(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        return self.feature_extractor.extract(waveform)

    def _decode_tokens(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

    def _transcribe_chunk(
        self,
        chunk: np.ndarray,
        prompt_ids: list[int],
        max_new_tokens: int,
        measure_stages: bool,
    ) -> tuple[list[int], float, float, float]:
        t0 = time.perf_counter()
        input_features, valid_len = self._extract_features(chunk)

        if measure_stages:
            if self.feature_extractor.backend == "mlx":
                mx.eval(input_features)
            t_prep = time.perf_counter()
            cross_kv = self.model.encode(input_features, valid_len=valid_len)
            mx.eval(*[arr for kv in cross_kv for arr in kv])
            t_enc = time.perf_counter()
            token_ids = self.model.greedy_decode(prompt_ids, cross_kv, max_new_tokens=max_new_tokens)
            self.synchronize()
            t_dec = time.perf_counter()
            return (
                token_ids,
                (t_prep - t0) * 1e3,
                (t_enc - t_prep) * 1e3,
                (t_dec - t_enc) * 1e3,
            )

        cross_kv = self.model.encode(input_features, valid_len=valid_len)
        mx.async_eval(*[arr for kv in cross_kv for arr in kv])
        token_ids = self.model.greedy_decode(prompt_ids, cross_kv, max_new_tokens=max_new_tokens)
        return token_ids, 0.0, 0.0, 0.0

    def transcribe_one(
        self,
        waveform: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
    ) -> TranscribeResult:
        t0 = time.perf_counter()
        prompt_ids = self._get_prompt_ids(language, transcript_mode)
        prompt_len = len(prompt_ids)

        if waveform.shape[0] <= self._fast_path_max_samples:
            token_ids, prep_ms, enc_ms, dec_ms = self._transcribe_chunk(
                waveform, prompt_ids, max_new_tokens, measure_stages
            )
            text = self._decode_tokens(token_ids)
            t_end = time.perf_counter()
            return TranscribeResult(
                text=text,
                token_ids=token_ids,
                prompt_len=prompt_len,
                num_generated_tokens=max(0, len(token_ids) - prompt_len),
                prep_ms=prep_ms,
                enc_ms=enc_ms,
                dec_ms=dec_ms,
                total_ms=(t_end - t0) * 1e3,
            )

        t_seg0 = time.perf_counter()
        chunks = segment_waveform(
            waveform,
            max_chunk_s=30.0,
            target_chunk_s=22.0,
            min_chunk_s=6.0,
            sr=self.feature_extractor.sampling_rate,
        )
        n_chunks = len(chunks)
        max_batch = 8 if self.model.dec_layers_n >= 8 else 12

        indexed = list(enumerate(chunks))
        if n_chunks > max_batch:
            indexed.sort(key=lambda item: item[1].shape[0])

        ordered_token_ids: list[list[int]] = [[] for _ in range(n_chunks)]
        prep_ms = (time.perf_counter() - t_seg0) * 1e3 if measure_stages else 0.0
        enc_ms = dec_ms = 0.0

        for b_start in range(0, n_chunks, max_batch):
            micro_batch = indexed[b_start : b_start + max_batch]
            batch_cross_kv: list[list[tuple[mx.array, mx.array]]] = []

            if measure_stages:
                for _, chunk in micro_batch:
                    tp0 = time.perf_counter()
                    input_features, valid_len = self._extract_features(chunk)
                    if self.feature_extractor.backend == "mlx":
                        mx.eval(input_features)
                    tp1 = time.perf_counter()
                    prep_ms += (tp1 - tp0) * 1e3

                    ckv = self.model.encode(input_features, valid_len=valid_len)
                    mx.eval(*[arr for kv in ckv for arr in kv])
                    te1 = time.perf_counter()
                    enc_ms += (te1 - tp1) * 1e3
                    batch_cross_kv.append(ckv)

                td0 = time.perf_counter()
                batch_tids = self.model.batch_greedy_decode(
                    prompt_ids, batch_cross_kv, max_new_tokens=max_new_tokens
                )
                self.synchronize()
                dec_ms += (time.perf_counter() - td0) * 1e3
            else:
                for _, chunk in micro_batch:
                    input_features, valid_len = self._extract_features(chunk)
                    ckv = self.model.encode(input_features, valid_len=valid_len)
                    mx.async_eval(*[arr for kv in ckv for arr in kv])
                    batch_cross_kv.append(ckv)

                batch_tids = self.model.batch_greedy_decode(
                    prompt_ids, batch_cross_kv, max_new_tokens=max_new_tokens
                )

            for (orig_idx, _), tids in zip(micro_batch, batch_tids):
                ordered_token_ids[orig_idx] = tids

        chunk_texts: list[str] = []
        all_token_ids: list[int] = list(prompt_ids)
        gen_tokens = 0
        for tids in ordered_token_ids:
            gen_tokens += max(0, len(tids) - prompt_len)
            all_token_ids.extend(tids[prompt_len:])
            ct = self._decode_tokens(tids)
            if ct:
                chunk_texts.append(ct)

        if not chunk_texts:
            text = ""
        else:
            joined_nospace = "".join(chunk_texts)
            use_nospace = (language in _NO_SPACE_LANGS) or (language is None and _is_cjk_script(joined_nospace))
            text = joined_nospace if use_nospace else " ".join(chunk_texts)

        t_end = time.perf_counter()
        return TranscribeResult(
            text=text,
            token_ids=all_token_ids,
            prompt_len=prompt_len,
            num_generated_tokens=gen_tokens,
            prep_ms=prep_ms,
            enc_ms=enc_ms,
            dec_ms=dec_ms,
            total_ms=(t_end - t0) * 1e3,
            num_chunks=n_chunks,
        )

    def transcribe_file(
        self,
        audio_path: str | Path,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
    ) -> tuple[TranscribeResult, float]:
        """Load an audio file and transcribe it. Returns (TranscribeResult, audio_duration_s)."""
        wav, dur_s = load_audio_16k_mono(audio_path)
        res = self.transcribe_one(
            wav,
            language=language,
            transcript_mode=transcript_mode,
            max_new_tokens=max_new_tokens,
            measure_stages=measure_stages,
        )
        return res, dur_s

    def teacher_forced_logits(
        self,
        waveform: np.ndarray,
        language: str,
        full_token_ids: list[int],
        transcript_mode: str = "verbatim",
    ) -> np.ndarray:
        """Compute teacher-forced next-token logits for positions [prompt_len-1 : len-1]."""
        prompt_ids = self._get_prompt_ids(language, transcript_mode)
        prompt_len = len(prompt_ids)
        input_features, valid_len = self._extract_features(waveform)
        logits = self.model.teacher_forced_logits(
            input_features=input_features,
            valid_len=valid_len,
            dec_input_ids=full_token_ids[:-1],
            prompt_len=prompt_len,
        )
        mx.eval(logits)
        return np.asarray(logits, dtype=np.float32)
