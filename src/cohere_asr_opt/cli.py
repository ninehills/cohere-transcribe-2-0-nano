"""Unified single-command CLI for Cohere Transcribe 2.0 (nano & 2.0) on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import sys
import time

from .engine import CohereTranscribeEngine
from .mlx_model import QUANT_MODES
from .presets import PRESETS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cohere-asr",
        description="Unified Apple MLX BF16 ASR engine for Cohere Transcribe 2.0 (nano & 2.0).",
    )
    p.add_argument(
        "audio",
        nargs="*",
        help="One or more audio file paths (wav/flac/mp3/m4a; resampled to 16kHz mono automatically).",
    )
    p.add_argument(
        "--preset",
        default="nano",
        help="Model preset (e.g. 'nano', 'nano-q8', '2.0', '2.0-bf16', '2.0-q8', '2.0-q8-q4', '2.0-q4') or local path (default: nano).",
    )
    p.add_argument(
        "--quant",
        choices=list(QUANT_MODES.keys()),
        default=None,
        help="Weight quantization mode: bf16, q8, q8-q6, q8-q4, or q4 (default: preset default).",
    )
    p.add_argument(
        "--language",
        default=None,
        help="Language code (e.g. en, zh, ja, fr...) or 'auto' / omitted for automatic detection.",
    )
    p.add_argument(
        "--mode",
        choices=["verbatim", "clean"],
        default="verbatim",
        help="Transcript style: 'verbatim' (keeps disfluencies) or 'clean' (default: verbatim).",
    )
    p.add_argument("--max-new-tokens", type=int, default=256, help="Max generated tokens per chunk.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON lines.")
    p.add_argument("--stats", action="store_true", help="Print latency and RTFx stats to stderr.")
    p.add_argument("--list-presets", action="store_true", help="List available model presets and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for name, preset in PRESETS.items():
            aliases = f" (aliases: {', '.join(preset.aliases)})" if preset.aliases else ""
            print(f"{name:10s} -> {preset.repo_id} [{preset.quant_mode}] | {preset.description}{aliases}")
        return 0

    if not args.audio:
        parser.print_help(sys.stderr)
        return 2

    lang = None if (args.language is None or args.language.lower() == "auto") else args.language

    t_load = time.perf_counter()
    engine = CohereTranscribeEngine(preset=args.preset, quant_mode=args.quant)
    load_s = time.perf_counter() - t_load

    total_audio_s = 0.0
    total_wall_s = 0.0
    total_chunks = 0
    max_chunks = 1

    for path in args.audio:
        res, dur_s = engine.transcribe_file(
            path,
            language=lang,
            transcript_mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            measure_stages=args.stats or args.as_json,
        )
        total_audio_s += dur_s
        total_wall_s += res.total_ms / 1e3
        total_chunks += res.num_chunks
        if res.num_chunks > max_chunks:
            max_chunks = res.num_chunks
        rtfx = dur_s / max(1e-9, res.total_ms / 1e3)

        if args.as_json:
            row = {
                "file": path,
                "preset": engine.preset_name,
                "quant": engine.quant_mode,
                "language": lang or "auto",
                "mode": args.mode,
                "duration_s": round(dur_s, 3),
                "total_ms": round(res.total_ms, 2),
                "prep_ms": round(res.prep_ms, 2),
                "enc_ms": round(res.enc_ms, 2),
                "dec_ms": round(res.dec_ms, 2),
                "tokens": res.num_generated_tokens,
                "rtfx": round(rtfx, 2),
                "text": res.text,
            }
            if res.num_chunks > 1:
                row["chunks"] = res.num_chunks
            print(json.dumps(row, ensure_ascii=False), flush=True)
        else:
            if len(args.audio) > 1:
                print(f"[{path}] {res.text}", flush=True)
            else:
                print(res.text, flush=True)

    if args.stats and not args.as_json:
        agg_rtfx = total_audio_s / max(1e-9, total_wall_s)
        chunks_str = f" chunks={total_chunks}" if max_chunks > 1 else ""
        print(
            f"[preset={engine.preset_name} quant={engine.quant_mode} load={load_s:.2f}s audio={total_audio_s:.2f}s "
            f"wall={total_wall_s:.3f}s rtfx={agg_rtfx:.1f}x{chunks_str}]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
