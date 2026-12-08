#!/usr/bin/env python3
"""
Exporta um dataset limpo a partir de `work/global_tm_cache.json` para treino
do Encoder Bilíngue ONNX INT8 do VertoPress no Google Colab Pro.

Gera um único arquivo pronto para upload: `work/vertopress_colab_dataset.zip`
contendo:
  - `train_pairs.jsonl`: pares positivos limpos EN <-> PT-BR
  - `qa_train.jsonl`: pares positivos + negativos sintéticos (omissão / troca)
  - `qa_val.jsonl`: conjunto de validação para calibrar o limiar de QA
"""
from __future__ import annotations

import json
import random
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TM_PATH = ROOT / "work" / "global_tm_cache.json"
OUT_ZIP = ROOT / "work" / "vertopress_colab_dataset.zip"

_PROTECTED_RE = re.compile(
    r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _clean_text(raw: str) -> str:
    txt = _PROTECTED_RE.sub(" ", raw or "")
    txt = _TAG_RE.sub(" ", txt)
    return " ".join(txt.split()).strip()


def _make_truncated_negative(pt: str) -> str | None:
    """Simula omissão silenciosa de parte de um parágrafo traduzido."""
    sents = _SENT_SPLIT_RE.split(pt)
    if len(sents) >= 2:
        keep = max(1, len(sents) // 2)
        cand = " ".join(sents[:keep]).strip()
        if len(cand) >= 15 and len(cand) < len(pt) * 0.72:
            return cand
    words = pt.split()
    if len(words) >= 10:
        cut = max(4, int(len(words) * 0.45))
        return " ".join(words[:cut]).strip()
    return None


def main() -> None:
    if not TM_PATH.exists():
        raise FileNotFoundError(f"TM global não encontrada em {TM_PATH}")

    raw_tm = json.loads(TM_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw_tm, dict):
        raise ValueError("Esperado dict {en: pt} em global_tm_cache.json")

    seen: set[tuple[str, str]] = set()
    clean_pairs: list[tuple[str, str]] = []

    for src, dst in raw_tm.items():
        en = _clean_text(str(src))
        pt = _clean_text(str(dst))
        if len(en) < 25 or len(pt) < 25:
            continue
        if len(en) > 1200 or len(pt) > 1400:
            continue
        if en.lower() == pt.lower():
            continue
        ratio = len(pt) / max(len(en), 1)
        if not (0.45 <= ratio <= 2.2):
            continue
        key = (en.lower(), pt.lower())
        if key in seen:
            continue
        seen.add(key)
        clean_pairs.append((en, pt))

    rng = random.Random(42)
    rng.shuffle(clean_pairs)

    val_size = min(1500, max(300, len(clean_pairs) // 20))
    val_base = clean_pairs[:val_size]
    train_base = clean_pairs[val_size:]

    def _build_qa_rows(pairs: list[tuple[str, str]], limit: int) -> list[dict]:
        rows: list[dict] = []
        subset = pairs[:limit]
        n = len(subset)
        for i, (en, pt) in enumerate(subset):
            rows.append({"en": en, "pt": pt, "label": 1.0, "kind": "ok"})
            trunc = _make_truncated_negative(pt)
            if trunc:
                rows.append({"en": en, "pt": trunc, "label": 0.30, "kind": "omission"})
            other_pt = subset[(i + 1 + rng.randrange(max(1, n - 2))) % n][1]
            rows.append({"en": en, "pt": other_pt, "label": 0.0, "kind": "mismatch"})
        rng.shuffle(rows)
        return rows

    qa_train = _build_qa_rows(train_base, limit=min(12000, len(train_base)))
    qa_val = _build_qa_rows(val_base, limit=len(val_base))

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "train_pairs.jsonl",
            "\n".join(json.dumps({"en": en, "pt": pt}, ensure_ascii=False) for en, pt in train_base) + "\n",
        )
        zf.writestr(
            "qa_train.jsonl",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in qa_train) + "\n",
        )
        zf.writestr(
            "qa_val.jsonl",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in qa_val) + "\n",
        )

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(
        json.dumps(
            {
                "status": "OK",
                "output_zip": str(OUT_ZIP),
                "size_mb": round(size_mb, 2),
                "total_raw_tm": len(raw_tm),
                "clean_pairs": len(clean_pairs),
                "train_pairs": len(train_base),
                "qa_train_rows": len(qa_train),
                "qa_val_rows": len(qa_val),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
