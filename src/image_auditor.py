"""Auditor determinístico de qualidade editorial para diagramas rasterizados (`check-images`)."""
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytesseract
from PIL import Image

from .config import WORK_DIR
from .editorial_polisher import polish_editorial_pt_br
from .glossary_enforcer import check_active_glossary_compliance, enforce_glossary_on_block
from .lang_detector import _EN_SEGMENT_FUNCTION_WORDS, detect_residual_english_segments
from .verifier_linguistics import check_numeric_invariance, check_pt_br_editorial_format

_RAPIDOCR_SCAN_LOCK = threading.Lock()

# Palavras inglesas que NÃO devem aparecer misturadas dentro de uma frase traduzida para PT-BR
# (exclui anglicismos técnicos aceitos em PT-BR como embeddings, tokens, transformer, prompt, patches, fine-tuning, bag-of-words, etc.
# e exclui homógrafos reais do português como 'data' = data de calendário).
_MIXED_ENGLISH_FORBIDDEN = {
    "sentences", "sentence", "block", "blocks", "layer", "layers",
    "results", "result", "documents", "document", "queries", "search",
    "input", "output", "training", "weights", "hidden", "attention",
    "head", "heads", "positive", "negative", "neutral", "movie", "review",
    "precision", "average", "relevant", "position", "summary", "summaries",
    "topic", "topics", "answer", "question", "system", "models",
    "texts", "vector", "vectors", "matrix", "matrices", "words",
    "scores", "memory", "tools", "reasoning", "process", "instruction",
    "example", "examples", "picture", "images", "trainable", "reward",
    "policy", "labeled", "unlabeled", "supervised", "unsupervised",
    "retrieval", "classification", "generation", "clustering",
}

# Exceções compostas consagradas em PT-BR técnico onde uma palavra inglesa isolada faz parte de um termo fixo
_ALLOWED_TECH_COMPOUNDS = (
    "bag-of-words",
    "word2vec",
    "chain-of-thought",
    "f1-score",
    "self-attention",
    "cross-attention",
    "multi-head",
    "zero-shot",
    "one-shot",
    "few-shot",
)

# Padrões de rótulos técnicos reais que NÃO deveriam receber skip_region=True
_TRANSLATABLE_LABEL_PATTERNS = [
    re.compile(r"\bstack\s+of\b", re.IGNORECASE),
    re.compile(r"\btransformer\s+block\b", re.IGNORECASE),
    re.compile(r"\bfeedforward\s+neural\s+network\b", re.IGNORECASE),
    re.compile(r"\brelevance\s+scores?\b", re.IGNORECASE),
    re.compile(r"\bprecision\s*@", re.IGNORECASE),
    re.compile(r"\baverage\s+precision\b", re.IGNORECASE),
    re.compile(r"\bmasked\s+language\s+modeling\b", re.IGNORECASE),
    re.compile(r"\breasoning\s+process\b", re.IGNORECASE),
    re.compile(r"\b(pair\s+type|text\s+1|text\s+2|search\s+query|search\s+system)\b", re.IGNORECASE),
    re.compile(r"^\s*(positive|negative|neutral|results|input|output|summary|sources)\s*$", re.IGNORECASE),
]

# Palavras estritamente inglesas (domínio técnico geral) para detecção pós-renderização via OCR
_STRICT_RENDERED_EN = {
    "the", "and", "that", "this", "with", "from", "have", "which", "their", "these", "those",
    "into", "about", "because", "would", "could", "should", "where", "when", "what", "how",
    "also", "more", "some", "each", "other", "than", "then", "after", "before", "between",
    "through", "without", "using", "based", "language", "input", "output", "layer", "layers",
    "search", "queries", "document", "documents", "results", "result", "training",
    "example", "examples", "attention", "heads", "hidden", "weights", "weight",
    "stack", "block", "blocks", "neural", "network", "classification", "generation",
    "clustering", "topic", "topics", "summary", "summaries", "summarization", "retrieval",
    "relevant", "position", "positions", "precision", "average", "scores", "scoring",
    "ranking", "reranked", "context", "enriched", "sentence", "sentences", "words",
    "texts", "labeled", "unlabeled", "supervised", "unsupervised", "reward", "policy",
    "memory", "tools", "reasoning", "process", "instruction", "instructions", "answer",
    "question", "system", "projection", "matrices", "representation", "representations",
    "similarity", "cosine", "distance", "nearest", "neighbors", "splitting", "combine",
    "current", "previous", "next", "first", "last", "started", "originally", "write",
    "something", "picture", "positive", "negative", "neutral", "conversation", "history",
    "frozen", "trainable", "vocabulary", "dimensions", "objective", "predict", "prediction",
    "masked", "settings", "select", "create", "update", "delete", "configure", "overview",
    "architecture", "workflow", "storage", "compute", "security", "permissions",
    "authorization", "conclusion", "introduction", "advanced", "choose", "extract",
}

_TOKENIZATION_EXEMPT_HINTS = ("bards", "preceded", "unsung", "capitalization", "shalt", "agentexecutor")

_DUP_WORD_RE = re.compile(r"\b([A-Za-zÀ-ÿ]{3,})[ \t]+\1\b", re.IGNORECASE)
_PROTECTED_CODE_MATH_RE = re.compile(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", re.IGNORECASE | re.DOTALL)
_SPAN_TOKEN_RE = re.compile(r"<span\b[^>]*>|</span>", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"(?<!\d)[1-9]\d{0,2}(?:[.,]\d{3})+(?=\D|$)")


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _extract_normalized_integers(text: str) -> set:
    """Extrai inteiros >= 2 dígitos normalizando separadores de milhar (ex: `1,000` / `1.000` -> `1000`, `30,000,000ns`) e horários BR (`10h06`)."""
    norm = _THOUSANDS_RE.sub(lambda m: m.group(0).replace(",", "").replace(".", ""), text or "")
    nums = set(re.findall(r"(?<!\d)\d{2,}(?=\D|$)", norm))
    for hh, mm in re.findall(r"\b(\d{1,2})h(\d{2})\b", norm):
        if len(hh) >= 2:
            nums.add(hh)
        nums.add(mm)
    return nums


def _check_span_markup(raw: str) -> Optional[Dict[str, Any]]:
    """Valida ordem, balanceamento e ausência de aninhamento em tags `<span>`."""
    depth = 0
    opens = 0
    closes = 0
    nested = False
    out_of_order = False
    for tok in _SPAN_TOKEN_RE.findall(raw):
        if tok.lower().startswith("</span"):
            closes += 1
            depth -= 1
            if depth < 0:
                out_of_order = True
                depth = 0
        else:
            opens += 1
            depth += 1
            if depth > 1:
                nested = True
    if opens != closes or depth != 0 or nested or out_of_order:
        return {"opens": opens, "closes": closes, "nested": nested, "out_of_order": out_of_order}
    return None


def _check_manifest_region_issues(
    xref: int,
    pages: List[int],
    reg: Dict[str, Any],
    glossary: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    issues: Dict[str, List[Dict[str, Any]]] = {
        "mixed_english": [],
        "duplicate_words": [],
        "number_mismatches": [],
        "span_markup": [],
        "suspicious_skips": [],
        "injected_bullets": [],
    }
    rid = str(reg.get("region_id", "?"))
    src_raw = str(reg.get("source_text") or "")
    tr_raw = str(reg.get("translated_text") or "")
    src = _strip_tags(src_raw)
    tr = _strip_tags(tr_raw)

    if reg.get("skip_region") or not tr:
        if not reg.get("erase_only") and src:
            for pat in _TRANSLATABLE_LABEL_PATTERNS:
                if pat.search(src):
                    issues["suspicious_skips"].append({
                        "xref": xref,
                        "pages": pages,
                        "region_id": rid,
                        "source_text": src[:80],
                    })
                    break
        return issues

    # 1. Tags <span> desbalanceadas, fora de ordem ou aninhadas
    if "<span" in tr_raw.lower() or "</span" in tr_raw.lower():
        span_err = _check_span_markup(tr_raw)
        if span_err is not None:
            issues["span_markup"].append({
                "xref": xref,
                "pages": pages,
                "region_id": rid,
                **span_err,
                "translated_text": tr_raw[:100],
            })

    # 2. Palavra consecutiva duplicada (ex: 'Revocação Revocação', 'Transformer Transformer')
    for m in _DUP_WORD_RE.finditer(tr):
        # Ignora repetições propositais em rótulos de múltiplas colunas alinhadas com 2+ espaços ou quebra intencional
        seg = tr[max(0, m.start() - 2):min(len(tr), m.end() + 2)]
        if "  " in seg:
            continue
        issues["duplicate_words"].append({
            "xref": xref,
            "pages": pages,
            "region_id": rid,
            "word": m.group(1),
            "translated_text": tr[:90],
        })
        break

    # 3. Palavras inglesas proibidas misturadas em tradução PT-BR (exclui blocos protegidos <c>, <m>, <code>)
    tr_prose = _strip_tags(_PROTECTED_CODE_MATH_RE.sub(" ", tr_raw))
    tr_no_placeholders = re.sub(r"\[[A-Z0-9_ -]{2,}\]|<[A-Z0-9_ -]{2,}>|\{[A-Za-z0-9_]+\}", " ", tr_prose)
    tr_clean = tr_no_placeholders.lower()
    for comp in _ALLOWED_TECH_COMPOUNDS:
        tr_clean = tr_clean.replace(comp, "")
    bad_en = sorted({w for w in re.findall(r"[a-zà-ÿ]+", tr_clean) if w in _MIXED_ENGLISH_FORBIDDEN})
    if bad_en:
        issues["mixed_english"].append({
            "xref": xref,
            "pages": pages,
            "region_id": rid,
            "words": bad_en,
            "source_text": src[:70],
            "translated_text": tr[:70],
        })
    else:
        # Detector estatístico agnóstico de domínio (`lingua`) para frases em inglês em diagramas de qualquer área
        alpha_tokens_low = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", tr_no_placeholders)]
        en_func_hits = sorted({w for w in alpha_tokens_low if w in _EN_SEGMENT_FUNCTION_WORDS})
        if len(alpha_tokens_low) >= 4 and en_func_hits:
            lingua_hit = detect_residual_english_segments(
                tr_no_placeholders,
                min_confidence=0.93,
                min_words=4,
                segment_min_confidence=0.94,
            )
            if lingua_hit is not None:
                issues["mixed_english"].append({
                    "xref": xref,
                    "pages": pages,
                    "region_id": rid,
                    "words": en_func_hits[:6],
                    "en_confidence": lingua_hit["en_confidence"],
                    "source_text": src[:70],
                    "translated_text": tr[:70],
                })

    # 4. Invariância numérica com normalização de separadores de milhar, sinais negativos, escalas e moedas
    src_nums = _extract_normalized_integers(src)
    missing_nums: List[str] = []
    if src_nums:
        tr_nums = _extract_normalized_integers(tr)
        tr_nums_stripped = tr_nums | {t.lstrip("0") for t in tr_nums if t.lstrip("0")}
        for n in sorted(src_nums):
            n_strip = n.lstrip("0")
            if n in tr_nums or n_strip in tr_nums_stripped:
                continue
            # Datas/números concatenados pelo OCR (ex.: 'Apr092020' -> '092020' quando '09' e '2020' estão em tr_nums)
            if len(n) >= 5 and any(
                (n[:k] in tr_nums_stripped or n[:k].lstrip("0") in tr_nums_stripped)
                and (n[k:] in tr_nums_stripped or n[k:].lstrip("0") in tr_nums_stripped)
                for k in range(2, len(n) - 1)
            ):
                continue
            missing_nums.append(n)
    sign_scale_warns = [
        w for w in check_numeric_invariance(src_raw, tr_raw)
        if w.startswith(("Sinal negativo", "Escala numérica invertida", "Moeda original"))
    ]
    if missing_nums or sign_scale_warns:
        issues["number_mismatches"].append({
            "xref": xref,
            "pages": pages,
            "region_id": rid,
            "missing_numbers": missing_nums + sign_scale_warns,
            "source_text": src[:70],
            "translated_text": tr[:70],
        })

    # 5. Marcadores '•' injetados artificialmente na tradução (ex.: legendas ou slopegraphs achatados em 1 linha)
    if "•" in tr and "•" not in src and "·" not in src:
        issues["injected_bullets"].append({
            "xref": xref,
            "pages": pages,
            "region_id": rid,
            "bullet_count": tr.count("•"),
            "source_text": src[:70],
            "translated_text": tr[:70],
        })

    # 6. Padrão editorial PT-BR, falsos cognatos e glossário do projeto em gráficos/diagramas
    ebr_w = list(check_pt_br_editorial_format(tr_raw))
    _, pol_notes = polish_editorial_pt_br(tr_raw, source_text=src_raw, apply_curly_quotes=False)
    ebr_w.extend(n for n in pol_notes if n.startswith(("Falso cognato", "Calque")))
    _, gl_forb_w = enforce_glossary_on_block(src_raw, tr_raw, glossary or {}, auto_fix=False)
    ebr_w.extend(gl_forb_w)
    if glossary:
        gl_comp = check_active_glossary_compliance(src_raw, tr_raw, glossary)
        ebr_w.extend(item["message"] for item in gl_comp)
    if ebr_w:
        issues.setdefault("editorial_br_warnings", []).append({
            "xref": xref,
            "pages": pages,
            "region_id": rid,
            "warnings": ebr_w,
            "translated_text": tr[:70],
        })

    return issues


def detect_multi_color_missing_span(
    orig_bgr: np.ndarray,
    bbox: List[int],
) -> Optional[Dict[str, Any]]:
    """
    Mede as cores dos núcleos de tinta de cada palavra na imagem original (`orig_bgr`) dentro de `bbox`.
    Retorna um alerta com a distância RGB e o par de cores hex se houver >= 2 palavras, ao menos uma
    cromática (`sat >= 45`) e distância RGB >= 80 entre palavras distintas.
    """
    if orig_bgr is None or not bbox or len(bbox) < 4:
        return None
    h, w = orig_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox[:4]]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 60 or y1 - y0 < 14 or (y1 - y0) > 250:
        return None
    crop = orig_bgr[y0:y1, x0:x1]
    border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(crop.astype(float) - bg.astype(float), axis=2)
    fg_mask = diff > 45.0
    if int(fg_mask.sum()) < 40:
        return None
    col_has = fg_mask.any(axis=0)
    runs: List[tuple] = []
    in_r = False
    gap = 0
    s = 0
    last = 0
    for i, val in enumerate(col_has):
        if val:
            if not in_r:
                s = i
                in_r = True
            gap = 0
            last = i
        else:
            if in_r:
                gap += 1
                if gap > 8:
                    if last - s >= 12:
                        runs.append((s, last))
                    in_r = False
    if in_r and last - s >= 12:
        runs.append((s, last))
    if len(runs) < 2:
        return None
    word_colors = []
    for s, e in runs:
        sub_mask = fg_mask[:, s:e + 1]
        if int(sub_mask.sum()) < 15:
            continue
        pix = crop[:, s:e + 1][sub_mask]
        dists = np.linalg.norm(pix.astype(float) - bg.astype(float), axis=1)
        top_pix = pix[dists >= np.percentile(dists, 50)]
        med = np.median(top_pix, axis=0)
        b_v, g_v, r_v = int(med[0]), int(med[1]), int(med[2])
        sat = max(r_v, g_v, b_v) - min(r_v, g_v, b_v)
        word_colors.append((r_v, g_v, b_v, sat))
    if len(word_colors) < 2 or not any(c[3] >= 45 for c in word_colors):
        return None
    max_dist = 0.0
    best_pair = None
    for i in range(len(word_colors)):
        for j in range(i + 1, len(word_colors)):
            c1, c2 = word_colors[i], word_colors[j]
            d = float(np.linalg.norm(np.array(c1[:3]) - np.array(c2[:3])))
            if d > max_dist:
                max_dist = d
                best_pair = (f"#{c1[0]:02x}{c1[1]:02x}{c1[2]:02x}", f"#{c2[0]:02x}{c2[1]:02x}{c2[2]:02x}")
    if max_dist >= 80.0 and best_pair is not None:
        return {"rgb_distance": int(round(max_dist)), "colors": list(best_pair)}
    return None


def is_suspicious_center_align(reg: Dict[str, Any], img_width: int) -> bool:
    """Detecta blocos horizontais >= 5 palavras ancorados à margem esquerda classificados erroneamente como `center`."""
    if reg.get("skip_region") or reg.get("align") != "center" or int(reg.get("rotation", 0) or 0) != 0:
        return False
    tr = _strip_tags(str(reg.get("translated_text") or ""))
    if len(tr.split()) < 5:
        return False
    bb = reg.get("bbox")
    if not bb or len(bb) < 4 or img_width <= 0:
        return False
    cb = reg.get("container_box")
    if isinstance(cb, (list, tuple)) and len(cb) == 4:
        cx1, _cy1, cx2, _cy2 = [float(v) for v in cb]
        cb_w = cx2 - cx1
        if 0 < cb_w < float(img_width) * 0.55 and float(bb[0]) >= cx1 - 6.0 and float(bb[2]) <= cx2 + 6.0:
            l_in = (float(bb[0]) - cx1) / cb_w
            r_in = (cx2 - float(bb[2])) / cb_w
            return cb_w >= 260.0 and l_in < 0.08 and (r_in - l_in) > 0.28
    left_margin = float(bb[0]) / float(img_width)
    right_margin = float(img_width - bb[2]) / float(img_width)
    return left_margin < 0.15 and abs(left_margin - right_margin) > 0.08


def detect_zero_regions_top_text(orig_bgr: np.ndarray) -> Optional[List[int]]:
    """
    Para imagens `chart_plot` com 0 regiões extraídas (ex.: slides só com título no topo),
    detecta se há uma faixa de texto escuro nítido na parte superior (2%..22% da altura)
    que o OCR deixou escapar. Retorna `[x0, y0, x1, y1]` se detectado, ou `None`.
    """
    if orig_bgr is None or orig_bgr.size == 0:
        return None
    h, w = orig_bgr.shape[:2]
    if w < 400 or h < 250:
        return None
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    y_top = max(12, int(h * 0.02))
    y_bot = min(h - 10, int(h * 0.22))
    x_pad = max(16, int(w * 0.02))
    strip = gray[y_top:y_bot, x_pad:w - x_pad]
    if strip.size == 0:
        return None
    # Ignora fundos escuros/fotos onde a mediana do topo já é escura
    if float(np.median(strip)) < 200.0:
        return None
    dark = strip < 140
    dark_frac = float(dark.mean())
    # Texto nítido em fundo branco ocupa entre 0.8% e 22% da faixa superior
    if not (0.008 <= dark_frac <= 0.22):
        return None
    ys, xs = np.where(dark)
    if xs.size < 120:
        return None
    # Verifica presença de múltiplos componentes horizontais distintos (palavras/letras, não um bloco sólido)
    col_has = dark.any(axis=0)
    transitions = int(np.sum(np.diff(col_has.astype(np.int8)) == 1))
    if transitions < 6:
        return None
    return [
        int(xs.min() + x_pad),
        int(ys.min() + y_top),
        int(xs.max() + x_pad),
        int(ys.max() + y_top),
    ]


def _extract_rendered_ocr_text(target_path: Path, ocr_engine: str = "auto") -> str:
    """Extrai texto de uma imagem renderizada usando RapidOCR (ONNX CPU) com fallback real para Tesseract em erro."""
    if ocr_engine in ("auto", "rapidocr"):
        from .image_pipeline import get_rapidocr_engine

        eng = get_rapidocr_engine()
        if eng is not None:
            try:
                img_bgr = cv2.imread(str(target_path))
                if img_bgr is not None and img_bgr.size > 0:
                    with _RAPIDOCR_SCAN_LOCK:
                        res, _ = eng(img_bgr)
                    lines = [
                        (txt or "").strip()
                        for _, txt, score in (res or [])
                        if txt and float(score) >= 0.58
                    ]
                    return "\n".join(lines)
            except Exception:
                # Fallback automático para Tesseract caso RapidOCR falhe em alguma imagem
                pass
    pil = Image.open(target_path).convert("RGB")
    return pytesseract.image_to_string(pil, lang="eng", config="--psm 11")


def _scan_single_rendered_image(args: tuple) -> Optional[Dict[str, Any]]:
    img_entry, images_dir, ocr_engine = args
    xref = img_entry.get("xref")
    if img_entry.get("is_cover_candidate"):
        return None
    tf = img_entry.get("translated_file")
    if not tf or not (images_dir / tf).exists():
        return {"kind": "unrendered", "xref": xref, "pages": img_entry.get("pages", [])}
    target_path = images_dir / tf
    try:
        txt = _extract_rendered_ocr_text(target_path, ocr_engine=ocr_engine)
    except Exception as exc:
        return {
            "kind": "ocr_error",
            "xref": xref,
            "pages": img_entry.get("pages", []),
            "error": str(exc)[:120],
        }

    # Aplica exceção de tokenização apenas às linhas específicas afetadas, sem pular a imagem inteira
    filtered_lines = [
        ln for ln in txt.splitlines()
        if not any(hint in ln.lower() for hint in _TOKENIZATION_EXEMPT_HINTS)
    ]
    filtered_txt = "\n".join(filtered_lines)

    # Divide eventuais palavras coladas em CamelCase (ex: 'ReasoningProcess') antes da checagem
    norm_txt = re.sub(r"([a-z])([A-Z])", r"\1 \2", filtered_txt)
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", norm_txt)
    en_hits = [w for w in words if w.lower() in _STRICT_RENDERED_EN]
    # Para RapidOCR, também detecta strings inglesas coladas sem espaço contendo >= 2 palavras-chave (ex: 'Searchquery')
    if len(en_hits) < 4:
        glued_hits: List[str] = []
        for w in words:
            wl = w.lower()
            if len(wl) >= 10 and wl not in _STRICT_RENDERED_EN:
                for kw in ("search", "query", "queries", "document", "documents", "results", "reasoning", "process", "precision", "average", "relevant", "position", "attention", "training", "language", "classification", "generation", "retrieval", "summary", "summaries", "sentences", "transformer"):
                    if kw in wl and kw not in glued_hits:
                        glued_hits.append(kw)
        if len(en_hits) + len(glued_hits) >= 4:
            en_hits = en_hits + glued_hits
    if len(en_hits) >= 4:
        return {
            "kind": "rendered_english",
            "xref": xref,
            "pages": img_entry.get("pages", []),
            "rendered": True,
            "english_word_count": len(en_hits),
            "sample_words": en_hits[:12],
        }
    return None


def _hex_to_bgr_arr(hex_color: str) -> Optional[np.ndarray]:
    h = (hex_color or "").lstrip("#")
    if len(h) != 6:
        return None
    try:
        return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], dtype=np.float32)
    except ValueError:
        return None


def check_rendered_image_visual_integrity(
    orig_path: Path,
    rendered_path: Path,
    regions: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Auditoria visual rápida (100% OpenCV/NumPy, custo zero de IA/OCR) comparando a imagem original
    com a imagem traduzida renderizada para detectar destruição de widgets coloridos de UI
    (ex.: botões azuis 'Build' apagados por colapso de cartão/região), ignorando contraformas
    internas de letras gigantes (ex.: miolo de 'o'/'a' em banners coloridos) cuja cor coincide
    com o `bg_color` da região de texto substituída.
    """
    if not orig_path.exists() or not rendered_path.exists():
        return []
    orig_bgr = cv2.imread(str(orig_path))
    rend_bgr = cv2.imread(str(rendered_path))
    if orig_bgr is None or rend_bgr is None or orig_bgr.shape != rend_bgr.shape:
        return []

    sat_o = np.max(orig_bgr, axis=2).astype(np.int16) - np.min(orig_bgr, axis=2).astype(np.int16)
    sat_r = np.max(rend_bgr, axis=2).astype(np.int16) - np.min(rend_bgr, axis=2).astype(np.int16)

    # Detecta botões/widgets coloridos sólidos na imagem original (alta saturação, formato retangular)
    widget_mask = (sat_o >= 55).astype(np.uint8)
    losses: List[Dict[str, Any]] = []

    replaced_regions: List[tuple] = []
    for reg in (regions or []):
        if reg.get("skip_region") or not reg.get("bbox") or len(reg["bbox"]) != 4:
            continue
        bg_bgr = _hex_to_bgr_arr(str(reg.get("bg_color") or ""))
        fg_bgr = _hex_to_bgr_arr(str(reg.get("fg_color") or ""))
        if bg_bgr is not None and fg_bgr is not None and float(np.linalg.norm(fg_bgr - bg_bgr)) >= 60.0:
            rx1, ry1, rx2, ry2 = [int(v) for v in reg["bbox"]]
            rlines = max(1, int(reg.get("line_count", 1) or 1))
            replaced_regions.append((rx1, ry1, rx2, ry2, bg_bgr, fg_bgr, rlines))

    if int(widget_mask.sum()) >= 240:
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(widget_mask, connectivity=8)
        for ci in range(1, n_cc):
            cx, cy, cw, ch, area = [int(v) for v in cc_stats[ci]]
            if cw < 32 or ch < 14 or area < 400:
                continue
            fill_ratio = area / float(max(1, cw * ch))
            if fill_ratio < 0.65:
                continue
            # Exclui letras individuais coloridas (ex: títulos coloridos 'Bronze'/'Gold'), exigindo miolo preenchido
            cm = (cc_lbls == ci)
            core = cm[cy + ch // 4 : cy + max(ch // 4 + 1, (3 * ch) // 4), cx + cw // 4 : cx + max(cw // 4 + 1, (3 * cw) // 4)]
            if core.size == 0 or float(core.mean()) < 0.72:
                continue
            # Exclui bordas/faixas inteiras de imagem (largura > 60% da imagem)
            if cw > orig_bgr.shape[1] * 0.60 and ch > orig_bgr.shape[0] * 0.40:
                continue
            # Exclui contraformas reais (buracos internos de letras gigantes em banners coloridos):
            # além da contenção e cor igual ao `bg_color`, exige anel imediato cercado (>= 75%) pelo `fg_color` da letra!
            if replaced_regions:
                mean_bgr = orig_bgr[cm].mean(axis=0).astype(np.float32)
                cand_regs = [
                    fg_bgr
                    for rx1, ry1, rx2, ry2, bg_bgr, fg_bgr, _rl in replaced_regions
                    if cx >= rx1 - 2 and cy >= ry1 - 2 and (cx + cw) <= rx2 + 2 and (cy + ch) <= ry2 + 2
                    and float(np.linalg.norm(mean_bgr - bg_bgr)) <= 38.0
                ]
                if cand_regs:
                    pad_x1, pad_y1 = max(0, cx - 4), max(0, cy - 4)
                    pad_x2, pad_y2 = min(orig_bgr.shape[1], cx + cw + 4), min(orig_bgr.shape[0], cy + ch + 4)
                    local_cm = cm[pad_y1:pad_y2, pad_x1:pad_x2].astype(np.uint8)
                    ring_mask = (cv2.dilate(local_cm, ring_kernel) > 0) & (local_cm == 0)
                    if np.any(ring_mask):
                        ring_px = orig_bgr[pad_y1:pad_y2, pad_x1:pad_x2][ring_mask].astype(np.float32)
                        if any(float((np.linalg.norm(ring_px - fg_bgr, axis=1) <= 55.0).mean()) >= 0.75 for fg_bgr in cand_regs):
                            continue
            survived_frac = float((sat_r[cm] >= 35).mean())
            lost_frac = round(1.0 - survived_frac, 3)
            if lost_frac >= 0.50:
                losses.append({
                    "kind": "colored_widget_loss",
                    "bbox": [cx, cy, cx + cw, cy + ch],
                    "area_px": area,
                    "lost_fraction": lost_frac,
                })

    # Trava de perda de ícones P&B/cinza (ex.: laptop/celular apagados por fusão indevida de caixa):
    # dentro de regiões substituídas altas (>= 55px) e largas (>= 120px) com fundo claro, detecta componentes
    # gráficos (w >= 16, h >= 16, área >= 70px) presentes no original que perderam >= 78% da tinta na renderização.
    if replaced_regions:
        orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
        rend_gray = cv2.cvtColor(rend_bgr, cv2.COLOR_BGR2GRAY)
        for rx1, ry1, rx2, ry2, bg_bgr, _, rlines in replaced_regions:
            rw, rh = rx2 - rx1, ry2 - ry1
            if rh < 55 or rw < 120 or rh > orig_gray.shape[0] * 0.45:
                continue
            if float(np.mean(bg_bgr)) < 180.0:
                continue
            est_lh = max(12.0, float(rh) / float(max(1, rlines)))
            crop_o = orig_gray[max(0, ry1) : min(orig_gray.shape[0], ry2), max(0, rx1) : min(orig_gray.shape[1], rx2)]
            crop_r = rend_gray[max(0, ry1) : min(rend_gray.shape[0], ry2), max(0, rx1) : min(rend_gray.shape[1], rx2)]
            if crop_o.size == 0 or crop_o.shape != crop_r.shape:
                continue
            ink_o = (crop_o < 165).astype(np.uint8)
            ink_r = (crop_r < 180).astype(np.uint8)
            ink_r_dil = cv2.dilate(ink_r, np.ones((5, 5), np.uint8))
            n_ic, ic_lbls, ic_stats, _ = cv2.connectedComponentsWithStats(ink_o, connectivity=8)
            for ci in range(1, n_ic):
                ix, iy, iw, ih, iarea = [int(v) for v in ic_stats[ci]]
                if iw < 28 or ih < 28 or iarea < 320 or max(iw, ih) < est_lh * 1.30 or iarea > crop_o.size * 0.45:
                    continue
                imask = (ic_lbls == ci)
                # Verifica sobrevivência na vizinhança de 2px
                surv = float(ink_r_dil[imask].mean())
                if surv <= 0.22:
                    losses.append({
                        "kind": "bw_icon_loss",
                        "bbox": [rx1 + ix, ry1 + iy, rx1 + ix + iw, ry1 + iy + ih],
                        "area_px": iarea,
                        "lost_fraction": round(1.0 - surv, 3),
                    })
                    break
    return losses


def audit_project_images(
    book_id: str,
    scan_rendered: bool = True,
    max_ocr_images: Optional[int] = None,
    ocr_engine: str = "auto",
    auto_fix: bool = False,
) -> Dict[str, Any]:
    """
    Portão editorial `check-images` para diagramas rasterizados de um projeto em `work/<book_id>/images/`.
    Audita o manifesto (inglês misturado, palavras duplicadas, números divergentes, tags `<span>`, skips suspeitos)
    e opcionalmente varre as imagens já renderizadas via RapidOCR (com fallback para Tesseract paralelo) para detectar inglês residual.
    """
    project_dir = WORK_DIR / book_id
    if not project_dir.exists():
        return {
            "book_id": book_id,
            "status": "ERROR",
            "total_images": 0,
            "hard_errors_count": 0,
            "warnings_count": 0,
            "note": f"Projeto não encontrado em {project_dir}.",
        }
    images_dir = project_dir / "images"
    manifest_path = images_dir / "images_manifest.json"
    if not manifest_path.exists():
        return {
            "book_id": book_id,
            "status": "PASSED",
            "total_images": 0,
            "hard_errors_count": 0,
            "warnings_count": 0,
            "note": "images_manifest.json não encontrado (nenhuma imagem extraída).",
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest.get("images", [])

    mixed_english: List[Dict[str, Any]] = []
    duplicate_words: List[Dict[str, Any]] = []
    number_mismatches: List[Dict[str, Any]] = []
    span_markup: List[Dict[str, Any]] = []
    suspicious_skips: List[Dict[str, Any]] = []
    injected_bullets: List[Dict[str, Any]] = []
    editorial_br_warnings: List[Dict[str, Any]] = []
    suspicious_center_align: List[Dict[str, Any]] = []
    multi_color_missing_span: List[Dict[str, Any]] = []
    zero_regions_top_text: List[Dict[str, Any]] = []
    spelling_warnings: List[Dict[str, Any]] = []

    from .pt_spellchecker import check_pt_br_spelling, extract_glossary_whitelist

    gl_path = WORK_DIR / book_id / "glossary.json"
    gl_data = None
    if gl_path.exists():
        try:
            gl_data = json.loads(gl_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            gl_data = None
    spell_wl = extract_glossary_whitelist(gl_data)

    auto_fixed_regions_count = 0
    if auto_fix:
        manifest_dirty = False
        for img in images:
            img_w_fix = int(img.get("width", 0) or 0)
            for reg in img.get("regions", []):
                if reg.get("skip_region"):
                    continue
                if is_suspicious_center_align(reg, img_w_fix):
                    reg["align"] = "left"
                    auto_fixed_regions_count += 1
                    manifest_dirty = True
                tr_r = str(reg.get("translated_text") or "")
                src_r = str(reg.get("source_text") or "")
                if tr_r.strip():
                    pol_r, _ = polish_editorial_pt_br(tr_r, source_text=src_r, apply_curly_quotes=False)
                    gl_r, _ = enforce_glossary_on_block(src_r, pol_r, gl_data or {}, auto_fix=True)
                    if gl_r != tr_r:
                        reg["translated_text"] = gl_r
                        auto_fixed_regions_count += 1
                        manifest_dirty = True
        if manifest_dirty:
            from .tm_store import _atomic_write_json

            _atomic_write_json(manifest_path, manifest)

    for img in images:
        xref = int(img.get("xref", 0))
        pages = img.get("pages", [])
        img_w = int(img.get("width", 0) or 0)
        regs = img.get("regions", [])
        of = img.get("original_file")
        needs_orig_bgr = (
            (not regs and img.get("image_kind") == "chart_plot" and not img.get("is_cover_candidate"))
            or any(
                not r.get("skip_region")
                and int(r.get("rotation", 0) or 0) == 0
                and "<span" not in str(r.get("translated_text") or "").lower()
                and len(_strip_tags(str(r.get("translated_text") or "")).split()) >= 2
                for r in regs
            )
        )
        orig_bgr = cv2.imread(str(images_dir / of)) if (needs_orig_bgr and of and (images_dir / of).exists()) else None

        if not regs and img.get("image_kind") == "chart_plot" and not img.get("is_cover_candidate") and orig_bgr is not None:
            top_bb = detect_zero_regions_top_text(orig_bgr)
            if top_bb is not None:
                zero_regions_top_text.append({
                    "xref": xref,
                    "pages": pages,
                    "top_text_bbox": top_bb,
                })

        for reg in regs:
            res = _check_manifest_region_issues(xref, pages, reg, glossary=gl_data)
            mixed_english.extend(res["mixed_english"])
            duplicate_words.extend(res["duplicate_words"])
            number_mismatches.extend(res["number_mismatches"])
            span_markup.extend(res["span_markup"])
            suspicious_skips.extend(res["suspicious_skips"])
            injected_bullets.extend(res["injected_bullets"])
            editorial_br_warnings.extend(res.get("editorial_br_warnings", []))
            if is_suspicious_center_align(reg, img_w):
                suspicious_center_align.append({
                    "xref": xref,
                    "pages": pages,
                    "region_id": str(reg.get("region_id", "?")),
                    "translated_text": _strip_tags(str(reg.get("translated_text") or ""))[:70],
                })
            if (
                orig_bgr is not None
                and not reg.get("skip_region")
                and int(reg.get("rotation", 0) or 0) == 0
                and "<span" not in str(reg.get("translated_text") or "").lower()
                and len(_strip_tags(str(reg.get("translated_text") or "")).split()) >= 2
            ):
                mc = detect_multi_color_missing_span(orig_bgr, reg.get("bbox", []))
                if mc is not None:
                    multi_color_missing_span.append({
                        "xref": xref,
                        "pages": pages,
                        "region_id": str(reg.get("region_id", "?")),
                        **mc,
                        "translated_text": _strip_tags(str(reg.get("translated_text") or ""))[:70],
                    })
            if not reg.get("skip_region") and reg.get("translated_text"):
                mixed_words = {w.lower() for item in res["mixed_english"] for w in item.get("words", [])}
                bad_sp = check_pt_br_spelling(
                    str(reg.get("translated_text") or ""),
                    source_text=str(reg.get("source_text") or ""),
                    extra_whitelist=spell_wl | mixed_words,
                )
                if bad_sp:
                    spelling_warnings.append({
                        "xref": xref,
                        "pages": pages,
                        "region_id": str(reg.get("region_id", "?")),
                        "words": bad_sp,
                    })

    rendered_english: List[Dict[str, Any]] = []
    unrendered_images: List[Dict[str, Any]] = []
    ocr_errors: List[Dict[str, Any]] = []
    ui_widget_loss: List[Dict[str, Any]] = []
    ocr_engine_used = "none"

    # Checagem visual ultrarrápida (OpenCV/NumPy) de integridade de botões/widgets coloridos nas imagens já renderizadas
    for img in images:
        if not img.get("has_translatable_text") or img.get("skip_image") or img.get("is_cover_candidate"):
            continue
        of = img.get("original_file")
        tf = img.get("translated_file")
        if of and tf and (images_dir / of).exists() and (images_dir / tf).exists():
            losses = check_rendered_image_visual_integrity(
                images_dir / of,
                images_dir / tf,
                regions=img.get("regions"),
            )
            if losses:
                ui_widget_loss.append({
                    "xref": int(img.get("xref", 0)),
                    "pages": img.get("pages", []),
                    "lost_widgets_count": len(losses),
                    "widgets": losses[:5],
                })

    def _collect_scan_item(item: Optional[Dict[str, Any]]) -> None:
        if item is None:
            return
        kind = item.pop("kind", "rendered_english")
        if kind == "unrendered":
            unrendered_images.append(item)
        elif kind == "ocr_error":
            ocr_errors.append(item)
        else:
            rendered_english.append(item)

    if scan_rendered:
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        candidates = [img for img in images if img.get("has_translatable_text") and not img.get("is_cover_candidate")]
        if max_ocr_images is not None:
            candidates = candidates[:max_ocr_images]
        use_rapid = False
        if ocr_engine in ("auto", "rapidocr"):
            from .image_pipeline import get_rapidocr_engine

            use_rapid = get_rapidocr_engine() is not None
        ocr_engine_used = "rapidocr" if use_rapid else "tesseract"
        if use_rapid:
            # ONNX Runtime já paraleliza internamente em CPU; iterar sequencialmente evita contenção de threads
            for img in candidates:
                _collect_scan_item(_scan_single_rendered_image((img, images_dir, "rapidocr")))
        else:
            with ThreadPoolExecutor(max_workers=4) as ex:
                for item in ex.map(_scan_single_rendered_image, [(img, images_dir, "tesseract") for img in candidates]):
                    _collect_scan_item(item)
        rendered_english.sort(key=lambda d: -d["english_word_count"])

    severe_widget_losses = sum(
        1
        for item in ui_widget_loss
        if any(w.get("kind") == "colored_widget_loss" for w in item.get("widgets", []))
    )
    hard_errors_count = (
        len(mixed_english)
        + len(duplicate_words)
        + len(number_mismatches)
        + len(span_markup)
        + len(ocr_errors)
        + severe_widget_losses
    )
    warnings_count = (
        len(suspicious_skips)
        + len(injected_bullets)
        + len(editorial_br_warnings)
        + len(suspicious_center_align)
        + len(multi_color_missing_span)
        + len(zero_regions_top_text)
        + len(rendered_english)
        + len(spelling_warnings)
        + len(unrendered_images)
        + len(ui_widget_loss)
    )

    return {
        "book_id": book_id,
        "status": "PASSED" if hard_errors_count == 0 else "FAILED",
        "total_images": len(images),
        "ocr_engine_used": ocr_engine_used,
        "auto_fixed_regions_count": auto_fixed_regions_count,
        "hard_errors_count": hard_errors_count,
        "warnings_count": warnings_count,
        "counts": {
            "mixed_english": len(mixed_english),
            "duplicate_words": len(duplicate_words),
            "number_mismatches": len(number_mismatches),
            "span_markup": len(span_markup),
            "suspicious_skips": len(suspicious_skips),
            "injected_bullets": len(injected_bullets),
            "editorial_br_warnings": len(editorial_br_warnings),
            "suspicious_center_align": len(suspicious_center_align),
            "multi_color_missing_span": len(multi_color_missing_span),
            "zero_regions_top_text": len(zero_regions_top_text),
            "rendered_english": len(rendered_english),
            "unrendered_images": len(unrendered_images),
            "ocr_errors": len(ocr_errors),
            "spelling_warnings": len(spelling_warnings),
            "ui_widget_loss": len(ui_widget_loss),
        },
        "mixed_english": mixed_english[:30],
        "duplicate_words": duplicate_words[:30],
        "number_mismatches": number_mismatches[:30],
        "span_markup": span_markup[:30],
        "suspicious_skips": suspicious_skips[:30],
        "injected_bullets": injected_bullets[:30],
        "editorial_br_warnings": editorial_br_warnings[:30],
        "suspicious_center_align": suspicious_center_align[:30],
        "multi_color_missing_span": multi_color_missing_span[:30],
        "zero_regions_top_text": zero_regions_top_text[:30],
        "rendered_english": rendered_english[:30],
        "unrendered_images": unrendered_images[:30],
        "ocr_errors": ocr_errors[:30],
        "spelling_warnings": spelling_warnings[:30],
        "ui_widget_loss": ui_widget_loss[:30],
    }
