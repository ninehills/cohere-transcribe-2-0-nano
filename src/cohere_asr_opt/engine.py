"""Baseline inference engine wrapping official Hugging Face Transformers (BF16 on MPS)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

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
    """Single-concurrency ASR engine for CohereLabs/cohere-transcribe-2.0-nano."""

    backend_name: str = "hf-transformers-mps-bf16"

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_path = str(Path(model_path))
        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(self.model_path, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        # Clear max_length warning conflict so max_new_tokens works cleanly without log spam
        self.model.generation_config.max_length = None

    def synchronize(self) -> None:
        if self.device == "mps":
            torch.mps.synchronize()

    def transcribe_one(
        self,
        waveform: np.ndarray,
        language: str,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
    ) -> TranscribeResult:
        t0 = time.perf_counter()
        inputs = self.processor.apply_transcription_request(
            waveform,
            language=language,
            transcript_mode=transcript_mode,
        )
        inputs = inputs.to(self.device, dtype=self.dtype)
        prompt_len = int(inputs["decoder_input_ids"].shape[1])

        if measure_stages:
            self.synchronize()
            t_prep = time.perf_counter()
            with torch.inference_mode():
                encoder_outputs = self.model.model.encoder(
                    inputs["input_features"],
                    attention_mask=inputs["attention_mask"],
                )
            self.synchronize()
            t_enc = time.perf_counter()
            with torch.inference_mode():
                out_ids = self.model.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=inputs["attention_mask"],
                    decoder_input_ids=inputs["decoder_input_ids"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            self.synchronize()
            t_dec = time.perf_counter()
            prep_ms = (t_prep - t0) * 1e3
            enc_ms = (t_enc - t_prep) * 1e3
            dec_ms = (t_dec - t_enc) * 1e3
        else:
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            self.synchronize()
            t_dec = time.perf_counter()
            prep_ms = 0.0
            enc_ms = 0.0
            dec_ms = 0.0

        token_ids = out_ids[0].tolist()
        text = self.processor.decode(out_ids, skip_special_tokens=True)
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
        inputs = self.processor.apply_transcription_request(
            waveform,
            language=language,
            transcript_mode=transcript_mode,
        )
        prompt_len = int(inputs["decoder_input_ids"].shape[1])
        dec_in = torch.tensor([full_token_ids[:-1]], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(
                input_features=inputs["input_features"].to(self.device, dtype=self.dtype),
                attention_mask=inputs["attention_mask"].to(self.device),
                decoder_input_ids=dec_in,
                use_cache=False,
            )
            logits = out.logits[0, prompt_len - 1 :, :].float().cpu().numpy()
        self.synchronize()
        return logits
