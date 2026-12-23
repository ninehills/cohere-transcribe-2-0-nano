"""Reusable evaluation & comparison runner for any Cohere Transcribe 2.0 preset (nano & 2.0).

Supports both the official Hugging Face Transformers MPS BF16 baseline and the unified
Apple MLX BF16 engine (`cohere_asr_opt`) on the exact same frozen 240-utterance EN+ZH dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cohere_asr_opt import CohereTranscribeEngine, resolve_model_dir
from sre.bench.metrics import compute_bilingual_metrics
from sre.bench.run import load_dataset
from sre.check.verify import kl_divergence


class HFBaselineEngine:
    """Official HF Transformers BF16 MPS baseline parameterized by model_path."""

    backend_name = "hf-transformers-mps-bf16"

    def __init__(self, model_path: str | Path) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._torch = torch
        self.model_path = str(model_path)
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(self.model_path, dtype=torch.bfloat16)
            .to("mps")
            .eval()
        )
        self.model.generation_config.max_length = None

    def synchronize(self) -> None:
        self._torch.mps.synchronize()

    def transcribe_one(
        self,
        waveform: np.ndarray,
        language: str,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 256,
        measure_stages: bool = False,
    ):
        from cohere_asr_opt.engine import TranscribeResult

        torch = self._torch
        t0 = time.perf_counter()
        inputs = self.processor.apply_transcription_request(
            waveform, language=language, transcript_mode=transcript_mode
        ).to("mps", dtype=torch.bfloat16)
        prompt_len = int(inputs["decoder_input_ids"].shape[1])

        if measure_stages:
            self.synchronize()
            t_prep = time.perf_counter()
            with torch.inference_mode():
                enc_out = self.model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"])
            self.synchronize()
            t_enc = time.perf_counter()
            with torch.inference_mode():
                out_ids = self.model.generate(
                    encoder_outputs=enc_out,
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
                out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            self.synchronize()
            prep_ms = enc_ms = dec_ms = 0.0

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
        self, waveform: np.ndarray, language: str, full_token_ids: list[int], transcript_mode: str = "verbatim"
    ) -> np.ndarray:
        torch = self._torch
        inputs = self.processor.apply_transcription_request(
            waveform, language=language, transcript_mode=transcript_mode
        )
        prompt_len = int(inputs["decoder_input_ids"].shape[1])
        dec_in = torch.tensor([full_token_ids[:-1]], dtype=torch.long, device="mps")
        with torch.inference_mode():
            out = self.model(
                input_features=inputs["input_features"].to("mps", dtype=torch.bfloat16),
                attention_mask=inputs["attention_mask"].to("mps"),
                decoder_input_ids=dec_in,
                use_cache=False,
            )
            logits = out.logits[0, prompt_len - 1 :, :].float().cpu().numpy()
        self.synchronize()
        return logits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="2.0")
    ap.add_argument("--backend", choices=["hf", "mlx"], required=True)
    ap.add_argument("--dataset-dir", default=str(ROOT / "data/eval_bilingual"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--measure-stages", action="store_true")
    ap.add_argument("--save-preds", type=str, default=None)
    ap.add_argument("--save-ref-logits", type=str, default=None)
    ap.add_argument("--check-ref-logits", type=str, default=None)
    ap.add_argument("--logit-samples", type=int, default=16)
    ap.add_argument("--cache-limit-mb", type=int, default=None)
    ap.add_argument("--quant", choices=["bf16", "q8", "q8-q6", "q8-q4", "q4"], default=None)
    args = ap.parse_args()

    model_dir, preset = resolve_model_dir(args.preset)
    eval_items, warmup_items, manifest_sha = load_dataset(Path(args.dataset_dir), limit=args.limit)
    total_audio_s = sum(x["duration_s"] for x in eval_items)

    t_load = time.perf_counter()
    if args.backend == "hf":
        engine = HFBaselineEngine(model_dir)
    else:
        kwargs = {}
        if args.cache_limit_mb is not None:
            kwargs["cache_limit_mb"] = args.cache_limit_mb
        if args.quant is not None:
            kwargs["quant_mode"] = args.quant
        engine = CohereTranscribeEngine(preset=preset or str(model_dir), **kwargs)
    load_s = time.perf_counter() - t_load

    for w in warmup_items:
        engine.transcribe_one(w["waveform"], language=w["language"], transcript_mode="verbatim")
    engine.synchronize()

    all_runs = []
    last_preds = []
    for r in range(args.repeats):
        utt_ms, prep_ms, enc_ms, dec_ms = [], [], [], []
        total_tokens = 0
        preds = []
        engine.synchronize()
        t0 = time.perf_counter()
        for item in eval_items:
            res = engine.transcribe_one(
                item["waveform"],
                language=item["language"],
                transcript_mode="verbatim",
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
                }
            )
        engine.synchronize()
        wall_s = time.perf_counter() - t0
        acc = compute_bilingual_metrics(preds)
        rtfx = total_audio_s / wall_s
        row = {
            "preset": args.preset,
            "backend": engine.backend_name,
            "run": r + 1,
            "load_s": round(load_s, 3),
            "value": round(rtfx, 3),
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
        }
        if args.backend == "mlx":
            import mlx.core as mx
            row["active_mem_gb"] = round(mx.get_active_memory() / 1e9, 3)
            row["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 3)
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
        p = Path(args.save_preds)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in last_preds) + "\n", encoding="utf-8")

    if args.save_ref_logits:
        ref_dir = Path(args.save_ref_logits)
        ref_dir.mkdir(parents=True, exist_ok=True)
        arrays, toks = {}, {}
        for item, pred in zip(eval_items[: args.logit_samples], last_preds[: args.logit_samples]):
            arrays[item["id"]] = engine.teacher_forced_logits(
                item["waveform"], item["language"], pred["token_ids"]
            ).astype(np.float32)
            toks[item["id"]] = pred["token_ids"]
        np.savez_compressed(ref_dir / "ref_logits.npz", **arrays)
        (ref_dir / "ref_meta.json").write_text(
            json.dumps({"ref_tokens": toks, "logit_samples": args.logit_samples}, indent=2) + "\n"
        )
        print(json.dumps({"saved_ref_logits": str(ref_dir), "samples": len(toks)}), flush=True)

    if args.check_ref_logits:
        ref_dir = Path(args.check_ref_logits)
        meta = json.loads((ref_dir / "ref_meta.json").read_text())
        ref_data = np.load(ref_dir / "ref_logits.npz")
        all_kl, t1_m, t1_n, max_d = [], 0, 0, 0.0
        for item in eval_items[: meta["logit_samples"]]:
            uid = item["id"]
            rl = ref_data[uid]
            cl = engine.teacher_forced_logits(item["waveform"], item["language"], meta["ref_tokens"][uid])
            all_kl.append(kl_divergence(rl, cl))
            t1_m += int(np.sum(np.argmax(rl, axis=-1) == np.argmax(cl, axis=-1)))
            t1_n += int(rl.shape[0])
            max_d = max(max_d, float(np.max(np.abs(rl - cl))))
        flat = np.concatenate(all_kl)
        print(
            json.dumps(
                {
                    "logit_check": {
                        "samples": meta["logit_samples"],
                        "tokens": t1_n,
                        "mean_kl": round(float(np.mean(flat)), 7),
                        "max_kl": round(float(np.max(flat)), 7),
                        "top1_agreement": round(t1_m / max(1, t1_n), 5),
                        "max_abs_diff": round(max_d, 5),
                    }
                }
            ),
            flush=True,
        )

    vals = [r["value"] for r in all_runs]
    print(
        json.dumps(
            {
                "summary": True,
                "preset": args.preset,
                "backend": engine.backend_name,
                "median_rtfx": round(float(np.median(vals)), 3),
                "runs_csv": ",".join(f"{v:.3f}" for v in vals),
                "wall_s_median": round(float(np.median([r["wall_s"] for r in all_runs])), 4),
                "en_wer_pct": all_runs[-1]["en_wer_pct"],
                "zh_cer_pct": all_runs[-1]["zh_cer_pct"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
