"""Frozen authoritative single-concurrency ASR benchmark harness."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# Ensure project root & src/ are importable
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cohere_asr_opt import CohereTranscribeEngine
from sre.bench.metrics import compute_bilingual_metrics


def load_dataset(dataset_dir: Path, limit: int | None = None) -> tuple[list[dict], list[dict], str]:
    manifest_path = dataset_dir / "manifest.jsonl"
    warmup_path = dataset_dir / "warmup.jsonl"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    def _read_split(path: Path, max_n: int | None = None) -> list[dict]:
        items = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            wav, sr = sf.read(dataset_dir / row["audio_path"], dtype="float32")
            assert sr == 16000
            row["waveform"] = np.ascontiguousarray(wav, dtype=np.float32)
            items.append(row)
            if max_n is not None and len(items) >= max_n:
                break
        return items

    eval_items = _read_split(manifest_path, limit)
    warmup_items = _read_split(warmup_path, None)
    return eval_items, warmup_items, manifest_sha


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen single-concurrency ASR benchmark")
    ap.add_argument("--dataset-dir", default=str(ROOT / "data/eval_bilingual"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup-rounds", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="Quick slice (not authoritative)")
    ap.add_argument("--measure-stages", action="store_true", help="Sync between prep/enc/dec for profiling")
    ap.add_argument("--save-preds", type=str, default=None, help="Optional JSONL path to save predictions")
    ap.add_argument("--transcript-mode", default="verbatim")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    eval_items, warmup_items, manifest_sha = load_dataset(dataset_dir, limit=args.limit)
    total_audio_s = sum(x["duration_s"] for x in eval_items)
    commit = git_commit()

    engine = CohereTranscribeEngine()

    # Warmup on disjoint clips
    for _ in range(args.warmup_rounds):
        for w in warmup_items:
            _ = engine.transcribe_one(
                w["waveform"],
                language=w["language"],
                transcript_mode=args.transcript_mode,
                max_new_tokens=args.max_new_tokens,
                measure_stages=False,
            )
    engine.synchronize()

    all_runs = []
    last_preds = []

    for r in range(args.repeats):
        utt_ms = []
        prep_ms = []
        enc_ms = []
        dec_ms = []
        total_tokens = 0
        preds = []

        engine.synchronize()
        t_start = time.perf_counter()
        for item in eval_items:
            res = engine.transcribe_one(
                item["waveform"],
                language=item["language"],
                transcript_mode=args.transcript_mode,
                max_new_tokens=args.max_new_tokens,
                measure_stages=args.measure_stages,
            )
            utt_ms.append(res.total_ms)
            prep_ms.append(res.prep_ms)
            enc_ms.append(res.enc_ms)
            dec_ms.append(res.dec_ms)
            total_tokens += res.num_generated_tokens
            preds.append(
                {
                    "id": item["id"],
                    "language": item["language"],
                    "duration_s": item["duration_s"],
                    "ref_raw": item["raw_transcription"],
                    "ref_norm": item["transcription"],
                    "hyp": res.text,
                    "token_ids": res.token_ids,
                    "prompt_len": res.prompt_len,
                    "num_generated_tokens": res.num_generated_tokens,
                    "prep_ms": round(res.prep_ms, 3),
                    "enc_ms": round(res.enc_ms, 3),
                    "dec_ms": round(res.dec_ms, 3),
                    "total_ms": round(res.total_ms, 3),
                }
            )
        engine.synchronize()
        wall_s = time.perf_counter() - t_start

        acc = compute_bilingual_metrics(preds)
        rtfx = total_audio_s / wall_s
        row = {
            "run": r + 1,
            "backend": getattr(engine, "backend_name", "unknown"),
            "metric": "rtfx",
            "value": round(rtfx, 3),
            "unit": "x_realtime",
            "wall_s": round(wall_s, 4),
            "total_audio_s": round(total_audio_s, 2),
            "utterances": len(eval_items),
            "tokens": total_tokens,
            "end_to_end_tok_s": round(total_tokens / wall_s, 2),
            "mean_utt_ms": round(float(np.mean(utt_ms)), 3),
            "p50_utt_ms": round(float(np.percentile(utt_ms, 50)), 3),
            "p99_utt_ms": round(float(np.percentile(utt_ms, 99)), 3),
            "en_wer_pct": acc["en_wer_pct"],
            "zh_cer_pct": acc["zh_cer_pct"],
            "avg_err_pct": acc["avg_err_pct"],
            "manifest_sha256": manifest_sha[:16],
            "commit": commit,
        }
        if args.measure_stages:
            row["stage_totals_s"] = {
                "prep_s": round(sum(prep_ms) / 1e3, 4),
                "enc_s": round(sum(enc_ms) / 1e3, 4),
                "dec_s": round(sum(dec_ms) / 1e3, 4),
                "other_s": round(max(0.0, wall_s - (sum(prep_ms) + sum(enc_ms) + sum(dec_ms)) / 1e3), 4),
            }
            if sum(dec_ms) > 0:
                row["pure_decode_tok_s"] = round(total_tokens / (sum(dec_ms) / 1e3), 2)
        all_runs.append(row)
        last_preds = preds
        print(json.dumps(row, ensure_ascii=False), flush=True)

    if args.save_preds:
        out_p = Path(args.save_preds)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in last_preds) + "\n", encoding="utf-8")

    vals = [r["value"] for r in all_runs]
    summary = {
        "summary": True,
        "metric": "rtfx",
        "median": round(float(np.median(vals)), 3),
        "min": round(float(min(vals)), 3),
        "max": round(float(max(vals)), 3),
        "spread": round((max(vals) - min(vals)) / float(np.median(vals)), 5) if len(vals) >= 2 else 0.0,
        "runs_csv": ",".join(f"{v:.3f}" for v in vals),
        "en_wer_pct": all_runs[-1]["en_wer_pct"],
        "zh_cer_pct": all_runs[-1]["zh_cer_pct"],
        "wall_s_median": round(float(np.median([r["wall_s"] for r in all_runs])), 4),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
