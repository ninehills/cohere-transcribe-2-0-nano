"""Model presets and zero-dependency Hugging Face snapshot resolver for Cohere Transcribe 2.0."""

from __future__ import annotations

import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelPreset:
    name: str
    repo_id: str
    description: str
    cache_limit_mb: int = 512
    init_kv_cache_len: int = 80
    default_max_new_tokens: int = 256
    quant_mode: str = "bf16"
    aliases: tuple[str, ...] = ()


PRESETS: dict[str, ModelPreset] = {
    "nano": ModelPreset(
        name="nano",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        description="Cohere Transcribe 2.0 Nano (456M BF16: 24L x 768 FastConformer + 4L x 1024 GQA Decoder)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="bf16",
        aliases=("2.0-nano", "cohere-transcribe-2.0-nano"),
    ),
    "2.0": ModelPreset(
        name="2.0",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B BF16: 48L x 1280 FastConformer + 8L x 1024 GQA Decoder)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        quant_mode="bf16",
        aliases=("full", "2b", "large", "cohere-transcribe-2.0"),
    ),
}

_REQUIRED_FILES = ("config.json", "processor_config.json", "tokenizer.json", "model.safetensors")

_ALIAS_MAP: dict[str, str] = {}
for _k, _p in PRESETS.items():
    _ALIAS_MAP[_k.lower()] = _k
    for _a in _p.aliases:
        _ALIAS_MAP[_a.lower()] = _k


def get_preset(name: str) -> ModelPreset:
    key = _ALIAS_MAP.get(name.strip().lower())
    if key is None:
        valid = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown model preset {name!r}. Valid presets: {valid}")
    return PRESETS[key]


def _has_required_files(directory: Path) -> bool:
    return directory.is_dir() and all((directory / f).exists() for f in _REQUIRED_FILES)


def _download_with_urllib(repo_id: str, dest_dir: Path) -> Path:
    """Zero-dependency downloader for the 4 required Hugging Face model files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    for fname in _REQUIRED_FILES:
        out_path = dest_dir / fname
        if out_path.exists():
            continue
        url = f"{hf_endpoint}/{repo_id}/resolve/main/{fname}"
        tmp_path = dest_dir / f".{fname}.part"
        headers = {"User-Agent": "cohere-asr-mlx/0.2"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        print(f"Downloading {repo_id}/{fname} ...", file=sys.stderr, flush=True)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as resp, open(tmp_path, "wb") as fp:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
        tmp_path.replace(out_path)
    return dest_dir


def resolve_model_dir(preset_or_path: str | ModelPreset) -> tuple[Path, ModelPreset | None]:
    """Resolve a preset name, ModelPreset, or local directory path to a local snapshot directory."""
    if isinstance(preset_or_path, ModelPreset):
        preset = preset_or_path
    else:
        p = Path(preset_or_path).expanduser()
        if _has_required_files(p):
            return p, None
        preset = get_preset(preset_or_path)

    # 1. Fast offline lookup in local Hugging Face hub cache
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{preset.repo_id.replace('/', '--')}"
    refs_main = hub_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = hub_dir / "snapshots" / rev
        if _has_required_files(snap):
            return snap, preset
    snaps_dir = hub_dir / "snapshots"
    if snaps_dir.exists():
        for snap in sorted(snaps_dir.iterdir(), reverse=True):
            if _has_required_files(snap):
                return snap, preset

    # 2. Check standalone cache directory (~/.cache/cohere-asr/models/<repo>)
    local_dir = Path.home() / ".cache" / "cohere-asr" / "models" / preset.repo_id.replace("/", "--")
    if _has_required_files(local_dir):
        return local_dir, preset

    # 3. Prefer huggingface_hub if installed; otherwise use built-in stdlib urllib downloader
    try:
        from huggingface_hub import snapshot_download

        downloaded = Path(snapshot_download(preset.repo_id, allow_patterns=list(_REQUIRED_FILES)))
        return downloaded, preset
    except ImportError:
        return _download_with_urllib(preset.repo_id, local_dir), preset
