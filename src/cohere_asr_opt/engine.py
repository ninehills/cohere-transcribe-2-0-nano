"""Native Apple MLX BF16 inference engine for CohereLabs/cohere-transcribe-2.0-nano."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import AutoProcessor

from .mlx_model import CohereAsrV2MLXModel

DEFAULT_MODEL_PATH = (
    "/Users/cynic/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano"
    "/snapshots/d99838e261282b5198596c33d7a106ca66230ff0"
)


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
    ) -> None:
        self.model_path = str(Path(model_path))
        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.feature_extractor = self.processor.feature_extractor
        self.tokenizer = self.processor.tokenizer
        self.model = CohereAsrV2MLXModel(self.model_path)
        self._prompt_cache: dict[tuple[str | None, str], list[int]] = {}

    def synchronize(self) -> None:
        mx.synchronize()

    def _get_prompt_ids(self, language: str | None, transcript_mode: str) -> list[int]:
        key = (language, transcript_mode)
        prompt_ids = self._prompt_cache.get(key)
        if prompt_ids is None:
            prompts = self.processor.apply_transcription_request(
                np.zeros(1600, dtype=np.float32),
                language=language,
                transcript_mode=transcript_mode,
                tokenize=False,
            )
            encoded = self.tokenizer(prompts, add_special_tokens=False)
            prompt_ids = [int(self.processor.decoder_start_token_id)] + [int(t) for t in encoded["input_ids"][0]]
            self._prompt_cache[key] = prompt_ids
        return prompt_ids

    def _extract_features(self, waveform: np.ndarray) -> tuple[mx.array, int]:
        feats = self.feature_extractor(
            [waveform],
            sampling_rate=16000,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = mx.array(feats["input_features"].numpy(), dtype=mx.bfloat16)
        valid_len = int(feats["attention_mask"][0].sum().item())
        return input_features, valid_len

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
        input_features, valid_len = self._extract_features(waveform)

        if measure_stages:
            t_prep = time.perf_counter()
            cross_kv = self.model.encode(input_features, valid_len=valid_len)
            mx.eval(*[arr for kv in cross_kv for arr in kv])
            t_enc = time.perf_counter()
            token_ids = self.model.greedy_decode(prompt_ids, cross_kv, max_new_tokens=max_new_tokens)
            self.synchronize()
            t_dec = time.perf_counter()
            prep_ms = (t_prep - t0) * 1e3
            enc_ms = (t_enc - t_prep) * 1e3
            dec_ms = (t_dec - t_enc) * 1e3
        else:
            cross_kv = self.model.encode(input_features, valid_len=valid_len)
            mx.async_eval(*[arr for kv in cross_kv for arr in kv])
            token_ids = self.model.greedy_decode(prompt_ids, cross_kv, max_new_tokens=max_new_tokens)
            prep_ms = 0.0
            enc_ms = 0.0
            dec_ms = 0.0

        text = self.processor.decode(token_ids, skip_special_tokens=True)
        if isinstance(text, list):
            text = text[0]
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
