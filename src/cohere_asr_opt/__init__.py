"""Unified Apple MLX inference engine for Cohere Transcribe 2.0 (nano & 2.0)."""

from .engine import CohereTranscribeEngine, TranscribeResult, load_audio_16k_mono
from .mlx_model import QUANT_MODES
from .presets import PRESETS, ModelPreset, get_preset, resolve_model_dir
from .segmenter import find_segment_boundaries, segment_waveform

__all__ = [
    "CohereTranscribeEngine",
    "TranscribeResult",
    "ModelPreset",
    "PRESETS",
    "QUANT_MODES",
    "get_preset",
    "resolve_model_dir",
    "load_audio_16k_mono",
    "find_segment_boundaries",
    "segment_waveform",
]
