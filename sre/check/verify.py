"""Frozen authoritative correctness and quality verification gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cohere_asr_opt import CohereTranscribeEngine
from sre.bench.metrics import compute_bilingual_metrics
from sre.bench.run import load_dataset


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - x_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def kl_divergence(ref_logits: np.ndarray, cand_logits: np.ndarray) -> np.ndarray:
    log_p = _log_softmax(ref_logits.astype(np.float64))
    log_q = _log_softmax(cand_logits.astype(np.float64))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return np.maximum(kl, 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen quality & correctness check")
    ap.add_argument("--contract", default=str(ROOT / "sre/contract.yaml"))
    ap.add_argument("--dataset-dir", default=str(ROOT / "data/eval_bilingual"))
    ap.add_argument("--ref-dir", default=str(ROOT / "sre/check/ref_cache"))
    ap.add_argument("--generate-ref", action="store_true", help="Record reference logits & baseline WER/CER")
    ap.add_argument("--logit-samples", type=int, default=16)
    ap.add_argument("--skip-full-asr", action="store_true", help="Quick logit-only check")
    args = ap.parse_args()

    contract = yaml.safe_load(Path(args.contract).read_text(encoding="utf-8"))
    eval_items, warmup_items, _ = load_dataset(Path(args.dataset_dir))
    ref_dir = Path(args.ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_npz = ref_dir / "ref_logits.npz"
    ref_meta = ref_dir / "ref_meta.json"

    engine = CohereTranscribeEngine()
    # Warmup 2 clips
    for w in warmup_items[:2]:
        engine.transcribe_one(w["waveform"], language=w["language"], transcript_mode="verbatim")
    engine.synchronize()

    if args.generate_ref:
        preds = []
        ref_arrays = {}
        ref_tokens = {}
        for idx, item in enumerate(eval_items):
            res = engine.transcribe_one(item["waveform"], language=item["language"], transcript_mode="verbatim")
            preds.append(
                {
                    "id": item["id"],
                    "language": item["language"],
                    "ref_raw": item["raw_transcription"],
                    "ref_norm": item["transcription"],
                    "hyp": res.text,
                    "token_ids": res.token_ids,
                }
            )
            if idx < args.logit_samples:
                logits = engine.teacher_forced_logits(
                    item["waveform"], item["language"], res.token_ids, transcript_mode="verbatim"
                )
                ref_arrays[item["id"]] = logits.astype(np.float32)
                ref_tokens[item["id"]] = res.token_ids

        acc = compute_bilingual_metrics(preds)
        np.savez_compressed(ref_npz, **ref_arrays)
        meta = {
            "backend": getattr(engine, "backend_name", "unknown"),
            "logit_samples": args.logit_samples,
            "ref_tokens": ref_tokens,
            "baseline_metrics": acc,
        }
        ref_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"generated_ref": True, "baseline_metrics": acc}, ensure_ascii=False))
        return 0

    if not ref_npz.exists() or not ref_meta.exists():
        print("ERROR: reference cache missing; run with --generate-ref first.", file=sys.stderr)
        return 2

    meta = json.loads(ref_meta.read_text(encoding="utf-8"))
    ref_data = np.load(ref_npz)
    ref_tokens = meta["ref_tokens"]
    base_metrics = meta["baseline_metrics"]

    # 1. Teacher-forced logits check
    all_kl = []
    top1_matches = 0
    top1_total = 0
    max_abs_diff = 0.0

    for item in eval_items[: meta["logit_samples"]]:
        uid = item["id"]
        ref_l = ref_data[uid]
        cand_l = engine.teacher_forced_logits(
            item["waveform"], item["language"], ref_tokens[uid], transcript_mode="verbatim"
        )
        if cand_l.shape != ref_l.shape:
            print(f"FAIL: logit shape mismatch for {uid}: {cand_l.shape} vs {ref_l.shape}", file=sys.stderr)
            return 1
        kl = kl_divergence(ref_l, cand_l)
        all_kl.append(kl)
        top1_matches += int(np.sum(np.argmax(ref_l, axis=-1) == np.argmax(cand_l, axis=-1)))
        top1_total += int(ref_l.shape[0])
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(ref_l - cand_l))))

    flat_kl = np.concatenate(all_kl)
    mean_kl = float(np.mean(flat_kl))
    max_kl = float(np.max(flat_kl))
    top1_agree = top1_matches / max(1, top1_total)

    q_cfg = contract["quality"]
    failures = []
    if mean_kl > float(q_cfg["teacher_forced_kl_max"]):
        failures.append(f"mean_kl={mean_kl:.6g} > {q_cfg['teacher_forced_kl_max']}")
    if top1_agree < float(q_cfg["top1_agreement_min"]):
        failures.append(f"top1_agreement={top1_agree:.4f} < {q_cfg['top1_agreement_min']}")

    report = {
        "backend": getattr(engine, "backend_name", "unknown"),
        "logit_check": {
            "samples": meta["logit_samples"],
            "tokens_checked": top1_total,
            "mean_kl": round(mean_kl, 7),
            "max_kl": round(max_kl, 7),
            "top1_agreement": round(top1_agree, 5),
            "max_abs_diff": round(max_abs_diff, 5),
        },
    }

    # 2. Full 240-utterance EN WER + ZH CER check
    if not args.skip_full_asr:
        preds = []
        exact_tok_matches = 0
        for item in eval_items:
            res = engine.transcribe_one(item["waveform"], language=item["language"], transcript_mode="verbatim")
            preds.append(
                {
                    "id": item["id"],
                    "language": item["language"],
                    "ref_raw": item["raw_transcription"],
                    "ref_norm": item["transcription"],
                    "hyp": res.text,
                }
            )
            if item["id"] in ref_tokens and res.token_ids == ref_tokens[item["id"]]:
                exact_tok_matches += 1
        acc = compute_bilingual_metrics(preds)
        en_delta = acc["en_wer_pct"] - base_metrics["en_wer_pct"]
        zh_delta = acc["zh_cer_pct"] - base_metrics["zh_cer_pct"]
        max_drop = float(q_cfg["task_eval"]["max_drop_pts"])
        if en_delta > max_drop:
            failures.append(f"en_wer delta {en_delta:+.3f} pts > +{max_drop}")
        if zh_delta > max_drop:
            failures.append(f"zh_cer delta {zh_delta:+.3f} pts > +{max_drop}")
        report["asr_check"] = {
            **acc,
            "en_wer_delta_pts": round(en_delta, 3),
            "zh_cer_delta_pts": round(zh_delta, 3),
            "ref_en_wer_pct": base_metrics["en_wer_pct"],
            "ref_zh_cer_pct": base_metrics["zh_cer_pct"],
            "exact_greedy_matches_in_logit_subset": f"{exact_tok_matches}/{meta['logit_samples']}",
        }

    report["passed"] = len(failures) == 0
    report["failures"] = failures
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
