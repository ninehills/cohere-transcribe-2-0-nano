"""Frozen text normalization and WER/CER metrics for bilingual EN+ZH ASR evaluation."""

from __future__ import annotations

import re
import unicodedata

import jiwer

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_en(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("'", "").replace("’", "")
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def normalize_zh(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    # Remove all punctuation and whitespace for character-level Mandarin CER
    chars = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S", "Z", "C")):
            continue
        chars.append(ch)
    return "".join(chars)


def compute_bilingual_metrics(records: list[dict]) -> dict:
    """Compute EN WER and ZH CER from list of {language, ref_raw, ref_norm, hyp}."""
    en_refs, en_hyps = [], []
    zh_refs, zh_hyps = [], []

    for r in records:
        lang = r["language"]
        hyp = r["hyp"]
        ref = r["ref_raw"]
        if lang == "en":
            en_refs.append(normalize_en(ref))
            en_hyps.append(normalize_en(hyp))
        elif lang == "zh":
            # Space-separate characters so jiwer word-level metrics compute exact CER
            zh_refs.append(" ".join(list(normalize_zh(ref))))
            zh_hyps.append(" ".join(list(normalize_zh(hyp))))

    en_wer = float(jiwer.wer(en_refs, en_hyps)) if en_refs else 0.0
    zh_cer = float(jiwer.wer(zh_refs, zh_hyps)) if zh_refs else 0.0
    en_words = sum(len(x.split()) for x in en_refs)
    zh_chars = sum(len(x.split()) for x in zh_refs)
    return {
        "en_wer_pct": round(en_wer * 100.0, 3),
        "zh_cer_pct": round(zh_cer * 100.0, 3),
        "avg_err_pct": round(((en_wer + zh_cer) / 2.0) * 100.0, 3),
        "en_utterances": len(en_refs),
        "zh_utterances": len(zh_refs),
        "en_ref_words": en_words,
        "zh_ref_chars": zh_chars,
    }
