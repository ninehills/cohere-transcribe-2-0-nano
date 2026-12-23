"""Build a deterministic, duration-stratified Chinese + English ASR eval set from Google FLEURS."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


def select_stratified(table, lang: str, n_select: int, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for idx in range(table.num_rows):
        n_samples = int(table["num_samples"][idx].as_py())
        dur = n_samples / 16000.0
        # Filter out extreme outlier clips (<2.5s or >30s so every clip is single-chunk)
        if 2.5 <= dur <= 30.0:
            rows.append((idx, dur))

    # Sort by duration and stratify into 4 quartiles
    rows.sort(key=lambda x: x[1])
    per_bin = n_select // 4
    chosen_indices = []
    for b in range(4):
        lo = (b * len(rows)) // 4
        hi = ((b + 1) * len(rows)) // 4
        bucket = [r[0] for r in rows[lo:hi]]
        picked = rng.choice(bucket, size=per_bin, replace=False).tolist()
        chosen_indices.extend(picked)

    chosen_indices.sort()
    items = []
    for rank, idx in enumerate(chosen_indices):
        aud = table["audio"][idx].as_py()
        wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        assert sr == 16000, f"Expected 16kHz, got {sr}"
        items.append(
            {
                "id": f"fleurs_{lang}_{rank:03d}",
                "source": f"google/fleurs/{'en_us' if lang == 'en' else 'cmn_hans_cn'}/test",
                "source_row": int(idx),
                "fleurs_id": int(table["id"][idx].as_py()),
                "language": lang,
                "duration_s": round(len(wav) / sr, 4),
                "num_samples": int(len(wav)),
                "raw_transcription": str(table["raw_transcription"][idx].as_py()),
                "transcription": str(table["transcription"][idx].as_py()),
                "_wav": wav,
            }
        )
    return items


def main():
    out_dir = Path("data/eval_bilingual")
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    en_tbl = pq.read_table("data/raw/fleurs_en_us_test.parquet")
    zh_tbl = pq.read_table("data/raw/fleurs_zh_cn_test.parquet")

    en_items = select_stratified(en_tbl, "en", n_select=120, seed=42)
    zh_items = select_stratified(zh_tbl, "zh", n_select=120, seed=43)

    # Interleave EN and ZH deterministically so any slice is balanced
    all_items = []
    for e, z in zip(en_items, zh_items):
        all_items.append(e)
        all_items.append(z)

    # Warmup items (3 EN + 3 ZH, disjoint from eval set!)
    used_en = {x["source_row"] for x in en_items}
    used_zh = {x["source_row"] for x in zh_items}
    warmup_items = []
    for lang, tbl, used in [("en", en_tbl, used_en), ("zh", zh_tbl, used_zh)]:
        cnt = 0
        for idx in range(tbl.num_rows):
            if idx in used:
                continue
            dur = int(tbl["num_samples"][idx].as_py()) / 16000.0
            if 6.0 <= dur <= 18.0:
                aud = tbl["audio"][idx].as_py()
                wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
                warmup_items.append(
                    {
                        "id": f"warmup_{lang}_{cnt:02d}",
                        "source_row": int(idx),
                        "language": lang,
                        "duration_s": round(len(wav) / sr, 4),
                        "num_samples": int(len(wav)),
                        "_wav": wav,
                    }
                )
                cnt += 1
                if cnt >= 3:
                    break

    def save_split(items, manifest_path):
        hasher = hashlib.sha256()
        lines = []
        for item in items:
            wav = item.pop("_wav")
            rel_wav = f"audio/{item['id']}.wav"
            wav_path = out_dir / rel_wav
            sf.write(wav_path, wav, 16000, subtype="PCM_16")
            item["audio_path"] = rel_wav
            item["sha256"] = hashlib.sha256(wav_path.read_bytes()).hexdigest()
            line = json.dumps(item, ensure_ascii=False)
            lines.append(line)
            hasher.update((line + "\n").encode("utf-8"))
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return hasher.hexdigest()

    eval_hash = save_split(all_items, out_dir / "manifest.jsonl")
    warmup_hash = save_split(warmup_items, out_dir / "warmup.jsonl")

    en_durs = [x["duration_s"] for x in all_items if x["language"] == "en"]
    zh_durs = [x["duration_s"] for x in all_items if x["language"] == "zh"]
    all_durs = en_durs + zh_durs
    summary = {
        "eval_count": len(all_items),
        "en_count": len(en_durs),
        "zh_count": len(zh_durs),
        "warmup_count": len(warmup_items),
        "total_audio_s": round(sum(all_durs), 2),
        "en_audio_s": round(sum(en_durs), 2),
        "zh_audio_s": round(sum(zh_durs), 2),
        "duration_p50_s": round(float(np.median(all_durs)), 2),
        "duration_p90_s": round(float(np.percentile(all_durs, 90)), 2),
        "duration_min_s": round(min(all_durs), 2),
        "duration_max_s": round(max(all_durs), 2),
        "manifest_sha256": eval_hash,
        "warmup_sha256": warmup_hash,
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
