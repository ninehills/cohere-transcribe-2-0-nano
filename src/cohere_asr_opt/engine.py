"""Native Apple MLX BF16 inference engine for CohereLabs/cohere-transcribe-2.0-nano."""

from __future__ import annotations

import json
import os
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from .features import NativeMelFeatureExtractor
from .mlx_model import CohereAsrV2MLXModel

DEFAULT_MODEL_PATH = (
    "/Users/cynic/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano"
    "/snapshots/d99838e261282b5198596c33d7a106ca66230ff0"
)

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


class CohereTranscribeEngine:
    """Single-concurrency ASR engine for CohereLabs/cohere-transcribe-2.0-nano (MLX BF16)."""

    backend_name: str = "mlx-bf16"

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device: str = "mlx",
        dtype: object = mx.bfloat16,
        feature_backend: str | None = None,
        fft_workers: int | None = None,
    ) -> None:
        self.model_path = str(Path(model_path))
        self.device = device
        self.dtype = dtype

        root = Path(self.model_path)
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
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.model = CohereAsrV2MLXModel(self.model_path)

        self._prompt_template: list[str] = self._proc_cfg.get(
            "prompt_template",
            ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"],
        )
        self._prompt_slots: dict = self._proc_cfg.get("prompt_slots", {})
        self._prompt_cache: dict[tuple[str | None, str], list[int]] = {}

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
        language: str,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
    ) -> TranscribeResult:
        t0 = time.perf_counter()
        prompt_ids = self._get_prompt_ids(language, transcript_mode)
        prompt_len = len(prompt_ids)

        # Fast path for audio <= 30s (max_audio_clip_s - overlap_chunk_second)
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

        # Long-audio energy-based chunking (> 30s)
        chunks = self.feature_extractor.split_audio_chunks_energy(waveform)
        chunk_texts: list[str] = []
        all_token_ids: list[int] = list(prompt_ids)
        prep_ms = enc_ms = dec_ms = 0.0
        gen_tokens = 0
        for chunk in chunks:
            tids, p_ms, e_ms, d_ms = self._transcribe_chunk(chunk, prompt_ids, max_new_tokens, measure_stages)
            prep_ms += p_ms
            enc_ms += e_ms
            dec_ms += d_ms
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
        )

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
