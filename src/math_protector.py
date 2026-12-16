"""
Proteção cirúrgica de fórmulas matemáticas inline e auditoria de integridade simbólica.

Responsabilidades:
1. Detectar clusters matemáticos vetoriais inline (operadores grandes ∑/∫/∏/√ com limites,
   símbolos de fontes puramente matemáticas como SymbolMT/CMMI/CMSY/STIX — ex.: ∂, ∇, ∞ —
   e frações empilhadas com barra vetorial horizontal).
2. Subtrair geometricamente esses retângulos protegidos da `redact_bbox` de parágrafos
   vizinhos antes de `page.add_redact_annot`, evitando que redactions retangulares apaguem
   símbolos matemáticos originais do PDF.
3. Auditar página a página a preservação de símbolos matemáticos críticos entre o PDF
   original (EN) e o PDF traduzido (PT-BR).
"""
from collections import Counter
import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .config import PDF_EXTRACT_TEXT_FLAGS
from .font_manager import MATH_FONT_KEYWORDS, strip_subset_prefix

BIG_MATH_OPERATORS = frozenset("∑∫∏√∮⋃⋂⋁⋀")
CRITICAL_MATH_SYMBOLS = frozenset("∑∫∏√∮∂∇∞")
PROTECTED_MATH_FONT_SYMBOLS = frozenset(
    "∑∫∏√∮∂∇∞≠≤≥≈∈∉⊂⊃∪∩→⇒⇔∀∃⊗⊕⊥∥∝≡≅≃"
)

# Tabela oficial Adobe Standard Symbol Encoding (usada por Symbol, SymbolMT, EuclidSymbol, MT-Symbol)
# que mapeia letras ASCII latinas e bytes 0xA2..0xF2 para letras gregas e símbolos matemáticos Unicode reais
# (ex.: h→η, l→λ, s→σ, b→β, ¢→′, Ç→∩, ³→≥, ¥→∞, £→≤, ¶→∂, Ñ→∇, Ö→√, å→∑, ò→∫).
_ADOBE_SYMBOL_GREEK_MAP = str.maketrans({
    "A": "Α", "B": "Β", "G": "Γ", "D": "Δ", "E": "Ε", "Z": "Ζ", "H": "Η", "Q": "Θ",
    "I": "Ι", "K": "Κ", "L": "Λ", "M": "Μ", "N": "Ν", "X": "Ξ", "O": "Ο", "P": "Π",
    "R": "Ρ", "S": "Σ", "T": "Τ", "U": "Υ", "F": "Φ", "C": "Χ", "Y": "Ψ", "W": "Ω",
    "a": "α", "b": "β", "g": "γ", "d": "δ", "e": "ε", "z": "ζ", "h": "η", "q": "θ",
    "i": "ι", "k": "κ", "l": "λ", "m": "μ", "n": "ν", "x": "ξ", "o": "ο", "p": "π",
    "r": "ρ", "s": "σ", "t": "τ", "u": "υ", "f": "φ", "c": "χ", "y": "ψ", "w": "ω",
    "V": "ς", "J": "ϑ", "j": "ϕ", "v": "ϖ",
    # Símbolos matemáticos de bytes altos (0xA2..0xF2) no Adobe Standard Symbol Encoding
    "\xa2": "′", "\xa3": "≤", "\xa4": "⁄", "\xa5": "∞", "\xa6": "ƒ",
    "\xab": "↔", "\xac": "←", "\xad": "↑", "\xae": "→", "\xaf": "↓",
    "\xb2": "″", "\xb3": "≥", "\xb4": "×", "\xb5": "∝", "\xb6": "∂",
    "\xb7": "•", "\xb8": "÷", "\xb9": "≠", "\xba": "≡", "\xbb": "≈", "\xbc": "…",
    "\xc4": "⊗", "\xc5": "⊕", "\xc6": "∅", "\xc7": "∩", "\xc8": "∪",
    "\xc9": "⊃", "\xca": "⊇", "\xcb": "⊄", "\xcc": "⊂", "\xcd": "⊆",
    "\xce": "∈", "\xcf": "∉", "\xd1": "∇", "\xd5": "∏", "\xd6": "√",
    "\xd7": "⋅", "\xd8": "¬", "\xd9": "∧", "\xda": "∨",
    "\xdb": "⇔", "\xdc": "⇐", "\xdd": "⇑", "\xde": "⇒", "\xdf": "⇓",
    "\xe5": "∑", "\xf2": "∫",
})

_ADOBE_SYMBOL_FONT_TOKENS = (
    "euclidsymbol",
    "symbolmt",
    "mt-symbol",
    "mtsymbol",
    "pssymbol",
    "standardsym",
)

# Mapas verificados para fontes TeX Computer Modern usadas por Cambridge University Press / LaTeX
# (TeXCMMathsSymbols, TeXCMMathsExtension, TeXCMMathsItalic, TeXCMRoman).
_TEXCM_SYMBOLS_MAP = str.maketrans({
    "\x01": "−",
    "\x02": "−",
    "\x03": "×",
    "\x04": "≥",
    "\x05": "≈",
    "¼": "=",
    "þ": "+",
    "ð": "(",
    "Þ": ")",
    "j": "|",
    "½": "[",
    "p": "√",
})
_TEXCM_EXTENSION_MAP = str.maketrans({
    "P": "∑",
    "X": "∑",
    "p": "√",
    ".": "/",
})
_TEXCM_ITALIC_MAP = str.maketrans({
    ":": ".",
    ";": ",",
    "=": "/",
})
_TEXCM_ROMAN_ACCENT_MAP = str.maketrans({
    "\x01": "",
    "\x02": "",
})


def is_adobe_symbol_font(font_name: str) -> bool:
    """Retorna True se a fonte usa Adobe Standard Symbol Encoding (letras ASCII mapeadas para grego)."""
    clean = strip_subset_prefix(font_name or "").lower()
    if clean == "symbol" or clean.startswith("symbol-") or clean.endswith("-symbol"):
        return True
    return any(tok in clean for tok in _ADOBE_SYMBOL_FONT_TOKENS)


def is_texcm_math_font(font_name: str) -> bool:
    """Retorna True se a fonte pertence à família TeXCMMaths* / TeXCMRoman ou AdvP4C4E74/59 com encoding customizado."""
    clean = strip_subset_prefix(font_name or "").lower()
    return clean.startswith("texcm") or "advp4c4e74" in clean or "advp4c4e59" in clean


def decode_adobe_symbol_font_text(font_name: str, text: str) -> str:
    """
    Decodifica letras ASCII latinas extraídas de fontes Adobe Symbol (`EuclidSymbol`, `SymbolMT`, `Symbol`)
    para suas letras gregas Unicode reais (ex.: `h`→`η`, `l`→`λ`, `s`→`σ`, `b`→`β`, `q`→`θ`).
    Jamais altera texto de fontes normais nem palavras técnicas comuns.
    """
    if not text or not is_adobe_symbol_font(font_name):
        return text
    return text.translate(_ADOBE_SYMBOL_GREEK_MAP)


def decode_texcm_math_font_text(font_name: str, text: str) -> str:
    """
    Decodifica glifos de fontes TeX Computer Modern / AdvP4C4E* com encoding customizado (`TeXCMMathsSymbols`,
    `TeXCMMathsExtension`, `TeXCMMathsItalic`, `TeXCMRoman`, `AdvP4C4E74`, `AdvP4C4E59`) para Unicode matemático real
    (ex.: `¼`→`=`, `þ`→`+`, `ð`/`Þ`→`(` / `)`, `P`/`X`→`∑`, `:`→`.`, `\\x02`→`−`).
    """
    if not text or not is_texcm_math_font(font_name):
        return text
    clean = strip_subset_prefix(font_name or "").lower()
    if "texcmmathssymbols" in clean or "advp4c4e74" in clean:
        return text.replace("6¼", "≠").translate(_TEXCM_SYMBOLS_MAP)
    if "texcmmathsextension" in clean or "advp4c4e59" in clean:
        return text.translate(_TEXCM_EXTENSION_MAP)
    if "texcmmathsitalic" in clean:
        return text.translate(_TEXCM_ITALIC_MAP)
    if "texcmroman" in clean:
        return text.translate(_TEXCM_ROMAN_ACCENT_MAP)
    return text


def decode_math_font_text(font_name: str, text: str) -> str:
    """Aplica decodificação segura para fontes matemáticas com encoding customizado (Adobe Symbol e TeXCM*)."""
    if not text:
        return text
    if is_adobe_symbol_font(font_name):
        return decode_adobe_symbol_font_text(font_name, text)
    if is_texcm_math_font(font_name):
        return decode_texcm_math_font_text(font_name, text)
    return text


def _is_math_font(font_name: str) -> bool:
    clean = strip_subset_prefix(font_name or "").lower()
    return any(k in clean for k in MATH_FONT_KEYWORDS)


def collect_protected_inline_math_clusters(
    page: pymupdf.Page,
    raw_dict: Dict[str, Any],
) -> List[Tuple[pymupdf.Rect, str]]:
    """
    Identifica clusters matemáticos inline na página que devem ser preservados durante
    a redaction de blocos de prosa vizinhos.

    Retorna uma lista de tuplas `(rect_protegido, marcadores_simbolicos)`.
    """
    all_raw_spans: List[Dict[str, Any]] = [
        sp
        for rb in raw_dict.get("blocks", [])
        if rb.get("type") == 0
        for ln in rb.get("lines", [])
        for sp in ln.get("spans", [])
        if (sp.get("text") or "").strip() and sp.get("bbox")
    ]
    clusters: List[Tuple[pymupdf.Rect, str]] = []

    # 1. Operadores matemáticos grandes (∑, ∫, ∏, √, ∮, ⋃, ⋂) + limites superiores/inferiores anexos
    for sp in all_raw_spans:
        stxt = decode_math_font_text(sp.get("font", ""), sp.get("text") or "").strip()
        ssz = float(sp.get("size", 10.0))
        big_syms = [ch for ch in stxt if ch in BIG_MATH_OPERATORS]
        if big_syms and (ssz >= 11.5 or _is_math_font(sp.get("font", ""))):
            m_rect = pymupdf.Rect(sp["bbox"])
            for lim in all_raw_spans:
                if lim is sp:
                    continue
                lsz = float(lim.get("size", 10.0))
                ltxt = decode_math_font_text(lim.get("font", ""), lim.get("text") or "").strip()
                if lsz <= 8.5 and len(ltxt) <= 8:
                    lr = pymupdf.Rect(lim["bbox"])
                    if (
                        lr.x0 >= m_rect.x0 - 4.0
                        and lr.x0 <= m_rect.x1 + 16.0
                        and lr.y1 >= m_rect.y0 - 5.0
                        and lr.y0 <= m_rect.y1 + 5.0
                    ):
                        m_rect |= lr
            clusters.append((
                pymupdf.Rect(m_rect.x0 - 0.6, m_rect.y0 - 0.6, m_rect.x1 + 0.6, m_rect.y1 + 0.6),
                "".join(dict.fromkeys(big_syms)),
            ))

    # 2. Símbolos matemáticos de fontes puramente matemáticas (ex.: ∂, ∇, ∞ em SymbolMT/CMMI/CMSY/STIX/TeXCM)
    for sp in all_raw_spans:
        stxt = decode_math_font_text(sp.get("font", ""), sp.get("text") or "").strip()
        if not _is_math_font(sp.get("font", "")):
            continue
        math_syms = [ch for ch in stxt if ch in PROTECTED_MATH_FONT_SYMBOLS and ch not in BIG_MATH_OPERATORS]
        if not math_syms:
            continue
        sr = pymupdf.Rect(sp["bbox"])
        # Evita duplicar se já está coberto por um cluster de operador grande
        if any(cr.contains(sr) for cr, _ in clusters):
            continue
        clusters.append((
            pymupdf.Rect(sr.x0 - 0.5, sr.y0 - 0.5, sr.x1 + 0.5, sr.y1 + 0.5),
            "".join(dict.fromkeys(math_syms)),
        ))

    # 3. Frações empilhadas com barra vetorial horizontal (numerador acima + barra + denominador abaixo)
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    v_segs: List[Tuple[float, float, float]] = []
    h_segs: List[Tuple[float, float, float]] = []
    for d in drawings:
        r = d.get("rect")
        if not r:
            continue
        rw = float(r.width)
        rh = float(r.height)
        if rw <= 2.5 and rh >= 8.0:
            v_segs.append(((float(r.x0) + float(r.x1)) * 0.5, float(r.y0), float(r.y1)))
        elif rh <= 2.5 and rw >= 4.0:
            h_segs.append((float(r.x0), float(r.x1), (float(r.y0) + float(r.y1)) * 0.5))

    span_rects: List[pymupdf.Rect] = [pymupdf.Rect(sp["bbox"]) for sp in all_raw_spans]
    for d in drawings:
        dr = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        if not (4.0 <= dr.width <= 95.0 and dr.height <= 1.8):
            continue
        dcol = d.get("fill") or d.get("color")
        if not (dcol and len(dcol) >= 3 and max(dcol[:3]) < 0.55):
            continue
        # Ignora bordas de células de tabela: barras que tocam linhas verticais de grade
        # ou se conectam colinearmente ponta a ponta a outras bordas horizontais da mesma linha.
        dr_y = (dr.y0 + dr.y1) * 0.5
        touches_vertical_grid = any(
            (abs(vx - dr.x0) <= 3.0 or abs(vx - dr.x1) <= 3.0)
            and (vy0 - 3.0) <= dr_y <= (vy1 + 3.0)
            for vx, vy0, vy1 in v_segs
        )
        if touches_vertical_grid:
            continue
        abuts_sibling_hrule = any(
            abs(hy - dr_y) <= 1.5
            and not (abs(hx0 - dr.x0) <= 1.0 and abs(hx1 - dr.x1) <= 1.0)
            and (abs(hx1 - dr.x0) <= 3.0 or abs(hx0 - dr.x1) <= 3.0)
            for hx0, hx1, hy in h_segs
        )
        if abuts_sibling_hrule:
            continue
        num_spans = [
            sr
            for sr in span_rects
            if (
                sr.x1 > dr.x0 - 3.0
                and sr.x0 < dr.x1 + 3.0
                and sr.width <= dr.width + 14.0
                and (dr.y0 - 15.0) <= sr.y1 <= (dr.y0 + 3.5)
                and sr.y0 < dr.y0
            )
        ]
        den_spans = [
            sr
            for sr in span_rects
            if (
                sr.x1 > dr.x0 - 3.0
                and sr.x0 < dr.x1 + 3.0
                and sr.width <= dr.width + 14.0
                and (dr.y1 - 3.5) <= sr.y0 <= (dr.y1 + 15.0)
                and sr.y1 > dr.y1
            )
        ]
        if num_spans and den_spans:
            frac_rect = pymupdf.Rect(dr.x0, dr.y0 - 0.5, dr.x1, dr.y1 + 0.5)
            for nr in num_spans:
                frac_rect |= nr
            for dr_s in den_spans:
                frac_rect |= dr_s
            # Só protege frações compactas (altura <= 42pt), jamais separadores de tabela
            if frac_rect.height <= 42.0:
                clusters.append((
                    pymupdf.Rect(frac_rect.x0 - 0.5, frac_rect.y0 - 0.5, frac_rect.x1 + 0.5, frac_rect.y1 + 0.5),
                    "__FRAC__",
                ))

    return clusters


def should_preserve_math_cluster(cluster_symbols: str, translated_text: str) -> bool:
    """
    Retorna `True` quando o cluster matemático não está representado no texto traduzido
    e portanto deve ser preservado intacto (não redigido).
    """
    if not cluster_symbols:
        return False
    if cluster_symbols == "__FRAC__":
        # Se a tradução não reescreveu uma fração inline explícita com '/', preserva a fração vetorial
        return "/" not in (translated_text or "")
    trn = translated_text or ""
    return any(ch not in trn for ch in cluster_symbols)


def subtract_protected_rects(
    base: pymupdf.Rect,
    holes: List[pymupdf.Rect],
) -> List[pymupdf.Rect]:
    """
    Subtrai geometricamente uma lista de retângulos protegidos (`holes`) de `base`,
    retornando sub-retângulos disjuntos prontos para `page.add_redact_annot`.
    """
    pieces = [pymupdf.Rect(base)]
    for h in holes:
        next_pieces: List[pymupdf.Rect] = []
        for p in pieces:
            inter = p & h
            if inter.is_empty or inter.width <= 0.5 or inter.height <= 0.5:
                next_pieces.append(p)
                continue
            if p.y0 < inter.y0 - 0.5:
                next_pieces.append(pymupdf.Rect(p.x0, p.y0, p.x1, inter.y0))
            if p.y1 > inter.y1 + 0.5:
                next_pieces.append(pymupdf.Rect(p.x0, inter.y1, p.x1, p.y1))
            if p.x0 < inter.x0 - 0.5:
                next_pieces.append(pymupdf.Rect(p.x0, inter.y0, inter.x0, inter.y1))
            if p.x1 > inter.x1 + 0.5:
                next_pieces.append(pymupdf.Rect(inter.x1, inter.y0, p.x1, inter.y1))
        pieces = next_pieces
    return [p for p in pieces if not p.is_empty and p.width >= 1.0 and p.height >= 1.0]


def scan_compiled_pdf_for_lost_math_symbols(
    orig_pdf: Path,
    trans_pdf: Path,
    start_page: int = 1,
    end_page: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Auditoria rápida página a página: verifica se algum operador matemático crítico
    (`∑`, `∫`, `∏`, `√`, `∮`, `∂`, `∇`, `∞`) presente no PDF original desapareceu
    no PDF traduzido.
    """
    if not orig_pdf.is_file() or not trans_pdf.is_file():
        return []
    losses: List[Dict[str, Any]] = []
    with pymupdf.open(orig_pdf) as orig_doc, pymupdf.open(trans_pdf) as trans_doc:
        p_start = max(1, int(start_page))
        is_partial_trans = len(trans_doc) < len(orig_doc) and p_start > 1
        max_orig = len(orig_doc)
        if is_partial_trans:
            max_by_trans = p_start + len(trans_doc) - 1
            p_end = min(max_orig, max_by_trans, int(end_page)) if end_page else min(max_orig, max_by_trans)
        else:
            total = min(max_orig, len(trans_doc))
            p_end = min(total, int(end_page)) if end_page else total

        for pno in range(p_start, p_end + 1):
            trans_idx = (pno - p_start) if is_partial_trans else (pno - 1)
            if trans_idx < 0 or trans_idx >= len(trans_doc):
                continue
            co = Counter(
                ch for ch in orig_doc[pno - 1].get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS)
                if ch in CRITICAL_MATH_SYMBOLS
            )
            if not co:
                continue
            ct = Counter(
                ch for ch in trans_doc[trans_idx].get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS)
                if ch in CRITICAL_MATH_SYMBOLS
            )
            for sym, orig_cnt in co.items():
                if ct[sym] < orig_cnt:
                    losses.append({
                        "page": pno,
                        "symbol": sym,
                        "orig_count": orig_cnt,
                        "trans_count": ct[sym],
                    })
    return losses


def _dilate_bool_3x3(mask: "Any") -> "Any":
    """Dilatação morfológica 3x3 pura em NumPy (tolerância de 1px de rasterização subpixel MuPDF)."""
    import numpy as np

    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def scan_compiled_pdf_for_math_zone_pixel_damage(
    orig_pdf: Path,
    trans_pdf: Path,
    locked_math_zones: Optional[List[Dict[str, Any]]] = None,
    all_blocks: Optional[List[Dict[str, Any]]] = None,
    start_page: int = 1,
    end_page: Optional[int] = None,
    pages: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Guardião visual pixel-a-pixel (150 DPI, invariante a temas de leitura como sépia)
    para todas as zonas `MATH_BLOCK` travadas e clusters matemáticos vetoriais preservados:
    detecta expoentes, índices, sinais ou barras de fração mordidos por redactions vizinhas
    (`math_ink_erased`) ou invadidos por texto traduzido (`math_ink_intrusion`), mesmo em
    equações puramente algébricas/latinas sem `∑` ou `∫`.
    """
    import numpy as np

    if not orig_pdf.is_file() or not trans_pdf.is_file():
        return []

    damages: List[Dict[str, Any]] = []
    zones_by_page: Dict[int, List[Dict[str, Any]]] = {}
    if locked_math_zones:
        for z in locked_math_zones:
            zb = z.get("bbox")
            if zb and len(zb) == 4:
                zones_by_page.setdefault(int(z.get("page", 0) or 0), []).append(z)

    blocks_by_page: Dict[int, List[Dict[str, Any]]] = {}
    if all_blocks:
        for b in all_blocks:
            if b.get("bbox") or b.get("redact_bbox"):
                blocks_by_page.setdefault(int(b.get("page", 0) or 0), []).append(b)

    mat = pymupdf.Matrix(150.0 / 72.0, 150.0 / 72.0)
    pages_filter = {int(p) for p in pages} if pages else None

    with pymupdf.open(orig_pdf) as orig_doc, pymupdf.open(trans_pdf) as trans_doc:
        p_start = max(1, int(start_page))
        is_partial_trans = len(trans_doc) < len(orig_doc) and p_start > 1
        max_orig = len(orig_doc)
        if is_partial_trans:
            max_by_trans = p_start + len(trans_doc) - 1
            p_end = min(max_orig, max_by_trans, int(end_page)) if end_page else min(max_orig, max_by_trans)
        else:
            total = min(max_orig, len(trans_doc))
            p_end = min(total, int(end_page)) if end_page else total

        for pno in range(p_start, p_end + 1):
            if pages_filter is not None and pno not in pages_filter:
                continue
            trans_idx = (pno - p_start) if is_partial_trans else (pno - 1)
            if trans_idx < 0 or trans_idx >= len(trans_doc):
                continue

            orig_page = orig_doc[pno - 1]
            trans_page = trans_doc[trans_idx]
            page_zones = list(zones_by_page.get(pno, []))
            if locked_math_zones is None:
                raw_dict = orig_page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
                for cr, markers in collect_protected_inline_math_clusters(orig_page, raw_dict):
                    page_zones.append({
                        "page": pno,
                        "bbox": [cr.x0, cr.y0, cr.x1, cr.y1],
                        "kind": "inline_cluster",
                        "markers": markers,
                    })
            if not page_zones:
                continue

            p_blocks = blocks_by_page.get(pno, [])
            for z in page_zones:
                mx0, my0, mx1, my1 = (float(v) for v in z["bbox"])
                if (mx1 - mx0) < 5.0 or (my1 - my0) < 4.0:
                    continue
                z_rect = pymupdf.Rect(mx0, my0, mx1, my1)
                z_kind = str(z.get("kind") or "math_block")
                markers = str(z.get("markers") or "")

                # Se um cluster inline (`__FRAC__` / operador) foi reescrito intencionalmente no texto traduzido,
                # o texto refluiu por design e não é zona estática travada.
                if z_kind == "inline_cluster" and markers and p_blocks:
                    rewritten = False
                    for b in p_blocks:
                        trn = str(b.get("translated_text") or "").strip()
                        if not trn or trn in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]") or b.get("skip_redact"):
                            continue
                        rb = pymupdf.Rect(b.get("redact_bbox") or b["bbox"])
                        if rb.intersects(z_rect) and not should_preserve_math_cluster(markers, trn):
                            rewritten = True
                            break
                    if rewritten:
                        continue

                clip_r = pymupdf.Rect(mx0 + 0.3, my0 + 0.3, mx1 - 0.3, my1 - 0.3) & orig_page.rect
                if clip_r.is_empty or clip_r.width < 4.0 or clip_r.height < 4.0:
                    continue

                pix_o = orig_page.get_pixmap(matrix=mat, clip=clip_r, colorspace=pymupdf.csGRAY, alpha=False)
                pix_t = trans_page.get_pixmap(matrix=mat, clip=clip_r, colorspace=pymupdf.csGRAY, alpha=False)
                if pix_o.width != pix_t.width or pix_o.height != pix_t.height or pix_o.width < 3 or pix_o.height < 3:
                    continue

                arr_o = np.frombuffer(pix_o.samples, dtype=np.uint8).reshape(pix_o.height, pix_o.width).astype(np.float32)
                arr_t = np.frombuffer(pix_t.samples, dtype=np.uint8).reshape(pix_t.height, pix_t.width).astype(np.float32)
                bg_o = float(np.median(arr_o))
                bg_t = float(np.median(arr_t))
                ink_o = np.abs(arr_o - bg_o) > 28.0
                ink_t = np.abs(arr_t - bg_t) > 28.0

                orig_ink_px = int(ink_o.sum())
                if orig_ink_px < 12:
                    continue

                ink_t_dil = _dilate_bool_3x3(ink_t)
                ink_o_dil = _dilate_bool_3x3(ink_o)
                lost_ink_px = int((ink_o & (~ink_t_dil)).sum())
                added_ink_px = int((ink_t & (~ink_o_dil)).sum())
                lost_ratio = lost_ink_px / float(orig_ink_px)
                added_ratio = added_ink_px / float(orig_ink_px)

                if lost_ink_px >= 10 and lost_ratio >= 0.06:
                    damages.append({
                        "page": pno,
                        "kind": "math_ink_erased",
                        "zone_kind": z_kind,
                        "bbox": [round(mx0, 1), round(my0, 1), round(mx1, 1), round(my1, 1)],
                        "lost_ink_px": lost_ink_px,
                        "lost_ratio": round(lost_ratio, 3),
                    })
                elif added_ink_px >= 16 and added_ratio >= 0.10:
                    damages.append({
                        "page": pno,
                        "kind": "math_ink_intrusion",
                        "zone_kind": z_kind,
                        "bbox": [round(mx0, 1), round(my0, 1), round(mx1, 1), round(my1, 1)],
                        "added_ink_px": added_ink_px,
                        "added_ratio": round(added_ratio, 3),
                    })

    return damages


_POST_GLYPH_TO_UNICODE: Dict[str, str] = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "epsilonsymbol": "ϵ", "zeta": "ζ", "eta": "η", "theta": "θ", "thetasymbol": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "phisymbol": "ϕ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Alpha": "Α", "Beta": "Β", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
    "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "element": "∈", "notelement": "∉", "summation": "∑", "product": "∏", "integral": "∫",
    "infinity": "∞", "partialdiff": "∂", "gradient": "∇", "radical": "√",
    "lessequal": "≤", "greaterequal": "≥", "notequal": "≠", "approxequal": "≈",
    "equivalence": "≡", "proportional": "∝", "multiply": "×", "dotmath": "⋅",
    "arrowright": "→", "arrowleft": "←", "arrowboth": "↔", "dblarrowright": "⇒",
    "intersection": "∩", "union": "∪", "propersubset": "⊂", "reflexsubset": "⊆",
    "universal": "∀", "existential": "∃", "emptyset": "∅",
}
_SURROGATE_BFCHAR_RE = re.compile(r"<\s*([0-9A-Fa-f]{2,4})\s*>\s*<\s*([Dd][89AaBbCcDdEeFf][0-9A-Fa-f]{2})\s*>")
_TOUNICODE_XREF_RE = re.compile(r"/ToUnicode\s+(\d+)\s+0\s+R")
_DESCENDANT_XREF_RE = re.compile(r"/DescendantFonts\s*\[\s*(\d+)\s+0\s+R")
_FONTDESC_XREF_RE = re.compile(r"/FontDescriptor\s+(\d+)\s+0\s+R")
_FONTFILE2_XREF_RE = re.compile(r"/FontFile2\s+(\d+)\s+0\s+R")


def _glyph_name_to_unicode(gname: str) -> Optional[str]:
    if not gname:
        return None
    if gname in _POST_GLYPH_TO_UNICODE:
        return _POST_GLYPH_TO_UNICODE[gname]
    base = re.sub(r"(?:_it|_bf|_bi|_italic|_bold|\.math|\.it)$", "", gname, flags=re.IGNORECASE)
    if base in _POST_GLYPH_TO_UNICODE:
        return _POST_GLYPH_TO_UNICODE[base]
    low = base.lower()
    if low in _POST_GLYPH_TO_UNICODE:
        return _POST_GLYPH_TO_UNICODE[low]
    return None


def repair_unpaired_surrogate_math_spans(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    raw_dict: Dict[str, Any],
) -> int:
    """
    Recupera spans com `\\ufffd` () causados por CMaps `/ToUnicode` que truncaram pares
    substitutos UTF-16BE (ex.: `<1459>< d835>` para `epsilonsymbol_it` → `ϵ` na fonte `Symbola`),
    consultando o nome real do glifo na tabela `post` da fonte TrueType embutida.
    """
    fffd_fonts = set()
    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                if "\ufffd" in (sp.get("text") or ""):
                    fffd_fonts.add(strip_subset_prefix(sp.get("font", "")))
    if not fffd_fonts:
        return 0

    # Rastreia candidatos por família normalizada para jamais compartilhar substituições
    # entre subsets conflitantes (ex.: ABCDEF+Symbola vs GHIJKL+Symbola).
    candidates_by_font: Dict[str, List[Optional[str]]] = {}
    try:
        from fontTools.ttLib import TTFont
    except Exception:
        return 0

    for f_entry in page.get_fonts(full=True):
        fxref = int(f_entry[0])
        fname_clean = strip_subset_prefix(str(f_entry[3] or ""))
        if fname_clean not in fffd_fonts:
            continue
        try:
            fobj = doc.xref_object(fxref)
            tu_m = _TOUNICODE_XREF_RE.search(fobj)
            if not tu_m:
                continue
            tu_stream = doc.xref_stream(int(tu_m.group(1))).decode("latin1", errors="replace")
            cids = [int(m.group(1), 16) for m in _SURROGATE_BFCHAR_RE.finditer(tu_stream)]
            if not cids:
                continue
            # Só indexa glyph_order[cid] diretamente quando Encoding é Identity-H/V e
            # /CIDToGIDMap está ausente ou é explicitamente /Identity.
            if not re.search(r"/Encoding\s+/Identity-[HV]\b", fobj):
                candidates_by_font.setdefault(fname_clean, []).append(None)
                continue
            desc_m = _DESCENDANT_XREF_RE.search(fobj)
            cid_obj = doc.xref_object(int(desc_m.group(1))) if desc_m else fobj
            if re.search(r"/CIDToGIDMap\b", cid_obj) and not re.search(r"/CIDToGIDMap\s+/Identity\b", cid_obj):
                candidates_by_font.setdefault(fname_clean, []).append(None)
                continue
            fd_m = _FONTDESC_XREF_RE.search(cid_obj)
            if not fd_m:
                candidates_by_font.setdefault(fname_clean, []).append(None)
                continue
            fd_obj = doc.xref_object(int(fd_m.group(1)))
            ff2_m = _FONTFILE2_XREF_RE.search(fd_obj)
            if not ff2_m:
                candidates_by_font.setdefault(fname_clean, []).append(None)
                continue
            tt = TTFont(io.BytesIO(doc.xref_stream(int(ff2_m.group(1)))))
            glyph_order = tt.getGlyphOrder()
            resolved_chars: List[str] = []
            all_resolved = True
            for cid in cids:
                if 0 <= cid < len(glyph_order):
                    ch = _glyph_name_to_unicode(glyph_order[cid])
                    if ch:
                        resolved_chars.append(ch)
                    else:
                        all_resolved = False
                        break
                else:
                    all_resolved = False
                    break
            # Só substitui deterministicamente quando TODOS os CIDs truncados da fonte
            # resolvem e convergem para um único símbolo Unicode inequívoco.
            uniq = list(dict.fromkeys(resolved_chars))
            if all_resolved and len(uniq) == 1:
                candidates_by_font.setdefault(fname_clean, []).append(uniq[0])
            else:
                candidates_by_font.setdefault(fname_clean, []).append(None)
        except Exception:
            candidates_by_font.setdefault(fname_clean, []).append(None)
            continue

    font_replacement: Dict[str, str] = {}
    for fname_clean, cands in candidates_by_font.items():
        if cands and all(c is not None for c in cands) and len(set(cands)) == 1:
            font_replacement[fname_clean] = str(cands[0])

    if not font_replacement:
        return 0

    fixed = 0
    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                stxt = sp.get("text") or ""
                if "\ufffd" in stxt:
                    fn = strip_subset_prefix(sp.get("font", ""))
                    rep = font_replacement.get(fn)
                    if rep:
                        sp["text"] = stxt.replace("\ufffd", rep)
                        fixed += 1
    return fixed
