"""Zero-dependency macOS audio loader (stdlib wave + native /usr/bin/afconvert)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def _read_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read standard uncompressed PCM WAV (8/16/32-bit) via Python stdlib wave."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=-1)
    return np.ascontiguousarray(data, dtype=np.float32), sr


def _convert_via_afconvert(path: Path, target_sr: int = 16000) -> np.ndarray:
    """Decode & resample any audio format (mp3/m4a/aac/flac/wav/mp4/caf/aiff) via macOS afconvert."""
    fd, tmp_name = tempfile.mkstemp(prefix="cohere_asr_", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd = [
            "/usr/bin/afconvert",
            "-f", "WAVE",
            "-d", f"LEI16@{target_sr}",
            "-c", "1",
            str(path),
            str(tmp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"afconvert failed for {path}: {res.stderr.strip() or res.stdout.strip()}")
        wav, sr = _read_pcm_wav(tmp_path)
        if sr != target_sr:
            raise RuntimeError(f"afconvert produced {sr}Hz instead of {target_sr}Hz")
        return wav
    finally:
        tmp_path.unlink(missing_ok=True)


def load_audio_16k_mono(audio_path: str | Path) -> tuple[np.ndarray, float]:
    """Load any audio file as contiguous 16kHz mono float32 waveform with zero third-party deps."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Fast zero-subprocess path for standard 16kHz PCM WAV
    if path.suffix.lower() == ".wav":
        try:
            wav, sr = _read_pcm_wav(path)
            if sr == 16000:
                return wav, len(wav) / 16000.0
        except (wave.Error, ValueError):
            pass  # Fall through to afconvert (e.g., IEEE float WAV, 24-bit WAV, or non-16kHz)

    wav = _convert_via_afconvert(path, target_sr=16000)
    return wav, len(wav) / 16000.0
