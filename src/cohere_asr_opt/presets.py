"""Model presets for the unified Cohere Transcribe 2.0 MLX inference engine."""

from __future__ import annotations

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
    aliases: tuple[str, ...] = ()


PRESETS: dict[str, ModelPreset] = {
    "nano": ModelPreset(
        name="nano",
        repo_id="CohereLabs/cohere-transcribe-2.0-nano",
        description="Cohere Transcribe 2.0 Nano (456M: 24L x 768 FastConformer + 4L x 1024 GQA Decoder)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        aliases=("2.0-nano", "cohere-transcribe-2.0-nano"),
    ),
    "2.0": ModelPreset(
        name="2.0",
        repo_id="CohereLabs/cohere-transcribe-2.0",
        description="Cohere Transcribe 2.0 (2.1B: 48L x 1280 FastConformer + 8L x 1024 GQA Decoder)",
        cache_limit_mb=512,
        init_kv_cache_len=80,
        default_max_new_tokens=256,
        aliases=("full", "2b", "large", "cohere-transcribe-2.0"),
    ),
}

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


def resolve_model_dir(preset_or_path: str | ModelPreset) -> tuple[Path, ModelPreset | None]:
    """Resolve a preset name, ModelPreset, or local directory path to a local snapshot directory."""
    if isinstance(preset_or_path, ModelPreset):
        preset = preset_or_path
    else:
        p = Path(preset_or_path).expanduser()
        if p.exists() and (p / "config.json").exists():
            # Infer preset defaults from config if possible
            return p, None
        preset = get_preset(preset_or_path)

    # 1. Fast offline lookup in local Hugging Face hub cache (no network / no huggingface_hub import)
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{preset.repo_id.replace('/', '--')}"
    refs_main = hub_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = hub_dir / "snapshots" / rev
        if (snap / "model.safetensors").exists() and (snap / "config.json").exists():
            return snap, preset
    snaps_dir = hub_dir / "snapshots"
    if snaps_dir.exists():
        for snap in sorted(snaps_dir.iterdir(), reverse=True):
            if (snap / "model.safetensors").exists() and (snap / "config.json").exists():
                return snap, preset

    # 2. Fallback to huggingface_hub snapshot_download if not cached locally
    from huggingface_hub import snapshot_download

    downloaded = Path(snapshot_download(preset.repo_id, ignore_patterns=["assets/*", "tests/*"]))
    return downloaded, preset
