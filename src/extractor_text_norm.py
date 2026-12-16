"""
Normalização textual, proteção de tokens técnicos inline e construção de marcação HTML leve
para blocos extraídos de PDFs técnicos e acadêmicos.
"""
import html
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .classifier import (
    CODE_SYNTAX_PATTERNS,
    MATH_UNICODE_CHARS,
    extract_code_comment,
)
from .font_manager import (
    detect_font_category,
    detect_span_style,
    int_color_to_hex,
)

BULLET_START_RE = re.compile(
    r"^\s*(?:[•▪▸◦‣¡■□●○◆◇\uf0a1\uf0b7]\s*|(?:[\-–—*]|\d+\.|[a-zA-Z]\)|\([0-9a-zA-Z]+\))\s+)"
)

# Tabela de desligadura Unicode e mapeamento PUA (Symbol/Wingdings -> Unicode) para PDFs LaTeX/InDesign/Manning
_PDF_LIGATURE_MAP = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\x80": "ff",
    "\x81": "fi",
    "\x82": "fl",
    "\x83": "ffi",
    "\x84": "ffl",
    "\uf0a1": "■",  # Wingdings solid square
    "\uf0b7": "•",  # Symbol bullet
    "\uf061": "α",  # Symbol alpha
    "\uf062": "β",  # Symbol beta
    "\uf064": "δ",  # Symbol delta
    "\uf065": "ε",  # Symbol epsilon
    "\uf068": "θ",  # Symbol theta
    "\uf06c": "λ",  # Symbol lambda
    "\uf06d": "μ",  # Symbol mu
    "\uf070": "π",  # Symbol pi
    "\uf073": "σ",  # Symbol sigma
    "\uf077": "ω",  # Symbol omega
    "\uf044": "Δ",  # Symbol Delta
    "\uf053": "Σ",  # Symbol Sigma
    "\uf0b4": "×",  # Symbol multiply
    "\uf0b1": "±",  # Symbol plus-minus
    "\uf0a3": "≤",  # Symbol leq
    "\uf0b3": "≥",  # Symbol geq
    "\uf0b9": "≠",  # Symbol neq
    "\uf0bb": "≈",  # Symbol approx
    "\u00ad": "",   # soft-hyphen residual do inglês
    "\u200b": "",   # zero-width space
    "\ufeff": "",   # BOM
    "\u2009": " ",  # thin space
    "\u200a": " ",  # hair space
    "\u202f": " ",  # narrow no-break space
})

_PROTECTED_OR_HTML_SPLIT_RE = re.compile(
    r"(<c\b[^>]*>.*?</c>|<code\b[^>]*>.*?</code>|<m\b[^>]*>.*?</m>|<[^>]+>)",
    re.IGNORECASE | re.DOTALL,
)

# Identificadores técnicos inequívocos em fonte proporcional:
# snake_case, chamadas func(), flags --cli-flag, caminhos /etc/hosts ou variáveis ENV_VAR
_INLINE_TECH_TOKEN_RE = re.compile(
    r"(?<!\S)--[a-z][a-z0-9\-]{1,}\b"
    r"|(?<!\S)/(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+"
    r"|\b[A-Za-z_][A-Za-z0-9_.]*\([A-Za-z0-9_.,\s='\"\-]*\)"
    r"|\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b"
)
_PLURAL_PAREN_RE = re.compile(r"^[A-Za-z]+\(s\)$", re.IGNORECASE)
_FOOTNOTE_START_RE = re.compile(r"^(?:<sup>\d{1,3}</sup>|[¹²³⁴⁵⁶⁷⁸⁹⁰]+|\d{1,2}\s+[A-Z]|[*†‡]\s+)")

# Expressões matemáticas e assintóticas inequívocas impressas em fonte proporcional comum:
# `Var(X)`, `Cov(R_i, R_j)`, `Corr(X, Y)`, `E[R_t]`, `E[X^2]`, `P(A|B)`, `P(y = 1 | x)`, `O(n log n)`, `O(n^2)`.
_INLINE_MATH_PROTECT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:Var|Cov|Corr)\(\s*[A-Za-zα-ωΑ-Ω][A-Za-zα-ωΑ-Ω0-9_,\s|+\-*/^]{0,24}\)"
    r"|(?<![A-Za-z0-9_])E\[\s*[A-Za-zα-ωΑ-Ω][A-Za-zα-ωΑ-Ω0-9_,\s|+\-*/^]{0,24}\]"
    r"|(?<![A-Za-z0-9_])P\(\s*[A-Za-zα-ωΑ-Ω][A-Za-zα-ωΑ-Ω0-9_=\s]{0,16}\|\s*[A-Za-zα-ωΑ-Ω0-9_=\s,]{1,18}\)"
    r"|(?<![A-Za-z0-9_])O\(\s*(?:1|n|m|k|V|E|d)(?:\s*(?:log\s*[nmkVEd2]?|\^[0-9]+|[+*]\s*[nmkVEd]))*\s*\)"
)


def auto_protect_inline_math_tokens(
    rich_text: str,
    protected: Dict[str, str],
    next_m_idx: int = 1,
) -> Tuple[str, Dict[str, str]]:
    """
    Envolve preventivamente expressões matemáticas e assintóticas inequívocas (`Var(X)`, `Cov(X, Y)`,
    `E[R_t]`, `P(A|B)`, `O(n log n)`) em `<m id="mN">...</m>` mesmo quando diagramadas na fonte normal do corpo.
    Executa antes de `auto_protect_inline_technical_tokens` para evitar que `Var(X)` ou `E[R_t]` virem código `<c>`.
    """
    if not rich_text:
        return (rich_text, protected)

    m_idx = max(next_m_idx, 1)
    while f"m{m_idx}" in protected:
        m_idx += 1

    parts = _PROTECTED_OR_HTML_SPLIT_RE.split(rich_text)
    out: List[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<"):
            out.append(part)
            continue

        def _wrap_math(m: re.Match) -> str:
            nonlocal m_idx
            raw_tok = m.group(0)
            unesc = html.unescape(raw_tok)
            while f"m{m_idx}" in protected:
                m_idx += 1
            mid = f"m{m_idx}"
            m_idx += 1
            protected[mid] = unesc
            return f'<m id="{mid}">{html.escape(unesc)}</m>'

        out.append(_INLINE_MATH_PROTECT_RE.sub(_wrap_math, part))

    return ("".join(out), protected)


def normalize_extracted_pdf_ligatures(text: str) -> str:
    """
    Normaliza ligaduras tipográficas Unicode (`ﬁ`, `ﬂ`, `ﬀ`, `ﬃ`, `ﬄ`, `ﬅ`, `ﬆ`), soft-hyphens residuais
    e espaços invisíveis de PDFs gerados por LaTeX/InDesign antes da classificação, TM e glossário.
    """
    if not text:
        return ""
    return text.translate(_PDF_LIGATURE_MAP)


def auto_protect_inline_technical_tokens(
    rich_text: str,
    protected: Dict[str, str],
    next_c_idx: int = 1,
) -> Tuple[str, Dict[str, str]]:
    """
    Envolve automaticamente tokens técnicos inequívocos (`snake_case`, `func()`, `--cli-flag`, `/path/to/file`,
    `ENV_VAR_NAME`) em `<c id="cN">...</c>` mesmo quando o autor os imprimiu em fonte proporcional (não monoespaçada).
    Ignora qualquer conteúdo já dentro de `<c>`, `<code>`, `<m>` ou tags HTML e ignora plurais como `chunk(s)`.
    """
    if not rich_text:
        return (rich_text, protected)

    c_idx = max(next_c_idx, len([k for k in protected if k.startswith("c")]) + 1)
    parts = _PROTECTED_OR_HTML_SPLIT_RE.split(rich_text)
    out: List[str] = []

    for part in parts:
        if not part:
            continue
        if part.startswith("<"):
            out.append(part)
            continue

        def _wrap_tok(m: re.Match) -> str:
            nonlocal c_idx
            raw_tok = m.group(0)
            unesc = html.unescape(raw_tok)
            if _PLURAL_PAREN_RE.match(unesc):
                return raw_tok
            if len(unesc) < 3:
                return raw_tok
            cid = f"c{c_idx}"
            c_idx += 1
            protected[cid] = unesc
            return f'<c id="{cid}">{html.escape(unesc)}</c>'

        out.append(_INLINE_TECH_TOKEN_RE.sub(_wrap_tok, part))

    return ("".join(out), protected)


def _is_neutral_body_color(hex_col: str) -> bool:
    """Retorna True para cores neutras/escuras de corpo de texto (preto, cinza escuro, grafite)."""
    h = hex_col.lstrip("#").lower()
    if len(h) != 6:
        return True
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return True
    return max(r, g, b) <= 120 and (max(r, g, b) - min(r, g, b)) <= 28


def _select_block_base_color(group: List[Dict[str, Any]]) -> str:
    """
    Escolhe a cor base do bloco evitando que links coloridos (ex: vermelho #d3002d ou azul #0000ee)
    contaminem o parágrafo inteiro quando coexistem com texto preto/neutro.
    """
    color_counts: Counter = Counter()
    for ln in group:
        for sp in ln.get("spans", []):
            txt = sp.get("text", "").strip()
            if not txt:
                continue
            col = int_color_to_hex(sp.get("color", 0)).lower()
            color_counts[col] += len(txt)
    if not color_counts:
        return "#000000"
    neutral_counts = {c: n for c, n in color_counts.items() if _is_neutral_body_color(c)}
    if neutral_counts:
        return max(neutral_counts.items(), key=lambda kv: kv[1])[0]
    return color_counts.most_common(1)[0][0]


def _merge_adjacent_tags(tagged_text: str) -> str:
    """Limpa tags adjacentes idênticas como <b>foo </b><b>bar</b> -> <b>foo bar</b> e spans de mesma cor."""
    cleaned = re.sub(r"</b>(\s*)<b>", r"\1", tagged_text)
    cleaned = re.sub(r"</i>(\s*)<i>", r"\1", cleaned)
    prev_cleaned = None
    while prev_cleaned != cleaned:
        prev_cleaned = cleaned
        cleaned = re.sub(
            r'(<span style="([^"]+)">[^<]*)</span>(\s*)<span style="\2">',
            r"\1\3",
            cleaned,
        )
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    return cleaned


def _should_underline_link_color(color_hex: str) -> bool:
    """Links vermelhos estilo O'Reilly (`#990000`) não usam sublinhado no original; links azuis (ex.: Manning) preservam."""
    h = (color_hex or "").lstrip("#")
    if len(h) == 6:
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            if r > 110 and g < 60 and b < 60:
                return False
        except ValueError:
            pass
    return True


def _build_rich_prose_payload(
    lines: List[Dict[str, Any]],
    base_bold: bool,
    base_italic: bool,
    base_mono: bool = False,
    base_color: str = "#000000",
    link_rects: Optional[List[pymupdf.Rect]] = None,
) -> Tuple[str, Dict[str, str]]:
    """
    Constrói o texto com marcação inline leve (<b>, <i>, <span style="color:...">, <c id="c1">...</c>, <m id="m1">...</m>)
    e o dicionário de tokens protegidos, preservando fielmente cores de hyperlinks e destaques por span.
    """
    protected: Dict[str, str] = {}
    c_counter = 1
    m_counter = 1
    parts: List[str] = []
    base_col_norm = (base_color or "#000000").lower()
    page_links = link_rects or []

    for line_idx, ln in enumerate(lines):
        line_spans = [sp for sp in ln.get("spans", []) if sp.get("text", "")]
        if not line_spans:
            continue
        line_dom_size = max((float(sp.get("size", 10.0)) for sp in line_spans), default=10.0)
        normal_cys = [
            (sp["bbox"][1] + sp["bbox"][3]) / 2.0
            for sp in line_spans
            if sp.get("bbox") and float(sp.get("size", 10.0)) > line_dom_size * 0.85 and sp.get("text", "").strip()
        ]
        line_cy = (sum(normal_cys) / len(normal_cys)) if normal_cys else ((ln["bbox"][1] + ln["bbox"][3]) / 2.0)

        line_parts: List[str] = []
        for sp in line_spans:
            raw_t = sp.get("text", "")
            if not raw_t:
                continue
            cat = detect_font_category(sp.get("font", ""), sp.get("flags", 0))
            st = detect_span_style(sp.get("font", ""), sp.get("flags", 0))
            sp_size = float(sp.get("size", line_dom_size))
            sp_bbox = sp.get("bbox")
            sp_cy = ((sp_bbox[1] + sp_bbox[3]) / 2.0) if sp_bbox else line_cy

            stripped_t = raw_t.strip()
            if not stripped_t:
                line_parts.append(" ")
                continue

            # 0. Detecção geométrica de subscrito / sobrescrito e bullets reduzidos
            is_bullet_or_dingbat = stripped_t in ("■", "▪", "•", "◆", "▲", "►", "★", "¡") or "dingbat" in sp.get("font", "").lower()
            is_small_script = (not is_bullet_or_dingbat) and sp_size <= line_dom_size * 0.80 and len(stripped_t) <= 8
            if is_bullet_or_dingbat and sp_size <= line_dom_size * 0.72:
                sp_col = int_color_to_hex(sp.get("color", 0)).lower()
                lead = " " if raw_t[0].isspace() else ""
                trail = " "
                sz_pt = max(3.5, round(sp_size, 1))
                col_css = f"color:{sp_col};" if sp_col != base_col_norm else ""
                glyph_ch = "■" if stripped_t == "¡" else html.escape(stripped_t)
                line_parts.append(f'{lead}<span style="{col_css}font-size:{sz_pt}pt">{glyph_ch}</span>{trail}')
                continue
            if is_small_script:
                if sp_cy > line_cy + 1.5:
                    tag_inner = html.escape(stripped_t)
                    if stripped_t.isalpha() and st["italic"]:
                        tag_inner = f"<i>{tag_inner}</i>"
                    lead = " " if raw_t[0].isspace() else ""
                    trail = " " if raw_t[-1].isspace() else ""
                    line_parts.append(f"{lead}<sub>{tag_inner}</sub>{trail}")
                    continue
                if sp_cy < line_cy - 1.5 or st["superscript"]:
                    tag_inner = html.escape(stripped_t)
                    if stripped_t.isalpha() and st["italic"]:
                        tag_inner = f"<i>{tag_inner}</i>"
                    lead = " " if raw_t[0].isspace() else ""
                    trail = " " if raw_t[-1].isspace() else ""
                    line_parts.append(f"{lead}<sup>{tag_inner}</sup>{trail}")
                    continue

            # 1. Código inline (fonte monoespaçada dentro de parágrafo de prosa proporcional)
            if cat == "mono" and not base_mono and len(stripped_t) >= 1:
                from .classifier import _is_natural_language_mono_prose
                if _is_natural_language_mono_prose(stripped_t):
                    escaped = html.escape(raw_t)
                    sp_col_m = int_color_to_hex(sp.get("color", 0)).lower()
                    is_mono_link = False
                    if sp_bbox and page_links:
                        sp_r = pymupdf.Rect(sp_bbox)
                        for lr in page_links:
                            inter = sp_r & lr
                            if not inter.is_empty and (inter.height / max(min(sp_r.height, lr.height), 1.0)) >= 0.35 and (
                                (inter.width / max(sp_r.width, 1.0)) >= 0.45 or (inter.width >= 14.0 and lr.width >= 20.0)
                            ):
                                is_mono_link = True
                                break
                    if is_mono_link or (sp_col_m != base_col_norm and not _is_neutral_body_color(sp_col_m)):
                        lead = " " if raw_t[0].isspace() else ""
                        trail = " " if raw_t[-1].isspace() else ""
                        style_m = (
                            f"color:{sp_col_m};text-decoration:underline"
                            if (is_mono_link and _should_underline_link_color(sp_col_m))
                            else f"color:{sp_col_m}"
                        )
                        line_parts.append(f'{lead}<code><span style="{style_m}">{escaped.strip()}</span></code>{trail}')
                    else:
                        line_parts.append(f"<code>{escaped}</code>")
                    continue
                cid = f"c{c_counter}"
                c_counter += 1
                protected[cid] = stripped_t
                lead = " " if raw_t[0].isspace() else ""
                trail = " " if raw_t[-1].isspace() else ""
                line_parts.append(f'{lead}<c id="{cid}">{html.escape(stripped_t)}</c>{trail}')
                continue

            # 2. Matemática inline
            if (cat == "math" or any(ch in MATH_UNICODE_CHARS for ch in stripped_t)) and len(re.findall(r"[A-Za-z]{4,}", stripped_t)) <= 1:
                if cat == "math" and stripped_t.isalpha() and not any(ch in MATH_UNICODE_CHARS for ch in stripped_t):
                    escaped = html.escape(raw_t)
                    is_math_var = len(stripped_t) <= 3 and stripped_t.lower() not in ("log", "sin", "cos", "tan", "exp", "min", "max", "det", "dim")
                    if not base_italic and (st["italic"] or ("type3" in sp.get("font", "").lower() and is_math_var)):
                        escaped = f"<i>{escaped}</i>"
                    line_parts.append(escaped)
                    continue
                mid = f"m{m_counter}"
                m_counter += 1
                protected[mid] = stripped_t
                lead = " " if raw_t[0].isspace() else ""
                trail = " " if raw_t[-1].isspace() else ""
                line_parts.append(f'{lead}<m id="{mid}">{html.escape(stripped_t)}</m>{trail}')
                continue

            # 2b. Chamada de nota de rodapé sobrescrita
            if st["superscript"] and stripped_t.isdigit() and len(stripped_t) <= 3:
                line_parts.append(f"<sup>{html.escape(stripped_t)}</sup>")
                continue

            # 3. Texto normal com negrito / itálico / cor de link inline
            # Regra 2.2 AGENTS.md: <span style="color:#HEX"> DEVE ser sempre a tag mais interna
            escaped = html.escape(raw_t)
            use_b = st["bold"] and not base_bold
            use_i = st["italic"] and not base_italic

            sp_col = int_color_to_hex(sp.get("color", 0)).lower()
            is_link_span = False
            if sp_bbox and page_links:
                sp_r = pymupdf.Rect(sp_bbox)
                for lr in page_links:
                    inter = sp_r & lr
                    if inter.is_empty:
                        continue
                    w_cov = inter.width / max(sp_r.width, 1.0)
                    h_cov = inter.height / max(min(sp_r.height, lr.height), 1.0)
                    if h_cov >= 0.35 and (w_cov >= 0.45 or (inter.width >= 14.0 and lr.width >= 20.0)):
                        is_link_span = True
                        break

            has_color_span = (sp_col != base_col_norm) or (is_link_span and not _is_neutral_body_color(sp_col))
            if has_color_span:
                lead = " " if raw_t[0].isspace() else ""
                trail = " " if raw_t[-1].isspace() else ""
                inner = escaped.strip()
                style_str = (
                    f"color:{sp_col};text-decoration:underline"
                    if (is_link_span and _should_underline_link_color(sp_col))
                    else f"color:{sp_col}"
                )
                colored = f'<span style="{style_str}">{inner}</span>'
                if use_b and use_i:
                    colored = f"<b><i>{colored}</i></b>"
                elif use_b:
                    colored = f"<b>{colored}</b>"
                elif use_i:
                    colored = f"<i>{colored}</i>"
                escaped = f"{lead}{colored}{trail}"
            else:
                if use_b and use_i:
                    escaped = f"<b><i>{escaped}</i></b>"
                elif use_b:
                    escaped = f"<b>{escaped}</b>"
                elif use_i:
                    escaped = f"<i>{escaped}</i>"

            line_parts.append(escaped)

        line_str = "".join(line_parts)
        if line_str.rstrip().endswith("-") and line_idx < len(lines) - 1:
            line_str = line_str.rstrip()[:-1]
            parts.append(line_str)
        else:
            parts.append(line_str.rstrip())

    joined = " ".join(p for p in parts if p)
    merged = _merge_adjacent_tags(joined)
    if not base_mono:
        merged, protected = auto_protect_inline_math_tokens(merged, protected, next_m_idx=m_counter)
        merged, protected = auto_protect_inline_technical_tokens(merged, protected, next_c_idx=c_counter)
    return (merged, protected)


_WRAPPED_COMMENT_CODE_GUARD_RE = re.compile(
    r'"""|\'\'\'|[{}=;\\`~]|->|=>|::|"[A-Za-z0-9_\-]+"\s*:|^\s*(?:def|class|import|from\s+\S+\s+import|return|else\s*:|elif\s+|try\s*:|except\b|finally\s*:)\b'
)


def _is_wrapped_comment_continuation(
    prev_ln: Dict[str, Any],
    cur_ln: Dict[str, Any],
) -> bool:
    """Detecta linha de continuação quebrada pertencente ao comentário imediatamente anterior."""
    cur_txt = (cur_ln.get("text") or "").strip()
    prev_txt = (prev_ln.get("text") or "").strip()
    if not cur_txt or not prev_txt:
        return False
    if extract_code_comment(cur_txt) is not None:
        return False
    if cur_ln.get("color") != prev_ln.get("color"):
        return False
    prev_bb = prev_ln.get("bbox") or (0, 0, 0, 0)
    cur_bb = cur_ln.get("bbox") or (0, 0, 0, 0)
    line_h = max(6.0, float(prev_bb[3]) - float(prev_bb[1]))
    v_gap = float(cur_bb[1]) - float(prev_bb[3])
    if v_gap < -1.0 or v_gap > line_h * 1.15:
        return False
    if _WRAPPED_COMMENT_CODE_GUARD_RE.search(cur_txt):
        return False
    if any(pat.search(cur_txt) for pat in CODE_SYNTAX_PATTERNS):
        return False
    words = re.findall(r"[A-Za-z]{2,}", cur_txt)
    if len(words) < 2 and not (len(words) == 1 and cur_txt[0].islower() and cur_txt.endswith(".")):
        return False
    # Só aceita se a linha anterior não encerrou frase ou a atual começa em minúscula
    if prev_txt[-1] in ".!?" and not cur_txt[0].islower():
        return False
    return True


def _extract_code_comments_from_lines(
    lines: List[Dict[str, Any]],
    page_num: int,
    seq_start: int,
) -> List[Dict[str, Any]]:
    """
    Percorre as linhas de um bloco de código. O código executável fica 100% intocado,
    e apenas os comentários (# ..., // ..., -- ...) — incluindo suas linhas de continuação quebradas —
    viram blocos traduzíveis com a bbox exata do comentário.
    """
    comment_blocks: List[Dict[str, Any]] = []
    seq = seq_start
    idx = 0
    n_lines = len(lines)

    while idx < n_lines:
        ln = lines[idx]
        full_line = ln["text"]
        res = extract_code_comment(full_line)
        if not res:
            idx += 1
            continue
        prefix, marker, comment_body = res
        x0, y0, x1, y1 = ln["bbox"]
        total_len = max(len(full_line), 1)
        char_width = (x1 - x0) / total_len
        comment_start_x = x0 + len(prefix) * char_width

        # Coleta eventuais linhas de continuação imediatamente abaixo pertencentes ao mesmo comentário
        cont_lines: List[Dict[str, Any]] = []
        j = idx + 1
        prev_for_cont = ln
        while j < n_lines and _is_wrapped_comment_continuation(prev_for_cont, lines[j]):
            cont_lines.append(lines[j])
            prev_for_cont = lines[j]
            j += 1

        if cont_lines and not prefix.strip():
            # Comentário de linha inteira (# ... / // ...): mescla todas as linhas no mesmo bloco CODE_COMMENT
            merged_body = " ".join([comment_body] + [(c["text"] or "").strip() for c in cont_lines]).strip()
            all_lns = [ln] + cont_lines
            mx0 = min(float(c["bbox"][0]) for c in all_lns)
            my0 = min(float(c["bbox"][1]) for c in all_lns)
            mx1 = max(float(c["bbox"][2]) for c in all_lns)
            my1 = max(float(c["bbox"][3]) for c in all_lns)
            comment_blocks.append({
                "id": f"p{page_num:03d}_b{seq:03d}",
                "page": page_num,
                "type": "CODE_COMMENT",
                "source_text": merged_body,
                "translated_text": None,
                "comment_marker": marker,
                "orig_line_count": len(all_lns),
                "bbox": [round(max(mx0, comment_start_x - 1.0), 2), round(my0, 2), round(mx1 + 20.0, 2), round(my1 + 1.5, 2)],
                "redact_bbox": [round(max(mx0, comment_start_x - 0.5), 2), round(my0, 2), round(mx1 + 1.0, 2), round(my1, 2)],
                "font_category": "mono",
                "font_size": round(ln["size"], 2),
                "bold": False,
                "italic": True,
                "color": ln["color"],
                "align": "left",
                "line_height": 1.25,
                "first_line_indent": 0.0,
                "protected_tokens": {},
            })
            seq += 1
            idx = j
            continue

        comment_bbox = [
            round(max(x0, comment_start_x - 1.0), 2),
            round(y0, 2),
            round(max(x1 + 35.0, comment_start_x + (len(comment_body) + 8) * char_width), 2),
            round(y1 + 1.5, 2),
        ]
        comment_blocks.append({
            "id": f"p{page_num:03d}_b{seq:03d}",
            "page": page_num,
            "type": "CODE_COMMENT",
            "source_text": comment_body,
            "translated_text": None,
            "comment_marker": marker,
            "bbox": comment_bbox,
            "redact_bbox": [round(max(x0, comment_start_x - 0.5), 2), round(y0, 2), round(x1 + 1.0, 2), round(y1, 2)],
            "font_category": "mono",
            "font_size": round(ln["size"], 2),
            "bold": False,
            "italic": True,
            "color": ln["color"],
            "align": "left",
            "line_height": 1.15,
            "first_line_indent": 0.0,
            "protected_tokens": {},
        })
        seq += 1

        if cont_lines:
            # Comentário inline à direita (ex.: `"k": string, // texto...\ncontinuação.`): emite continuação sem apagar o código da linha 1
            cont_text = " ".join((c["text"] or "").strip() for c in cont_lines).strip()
            cx0 = min(float(c["bbox"][0]) for c in cont_lines)
            cy0 = min(float(c["bbox"][1]) for c in cont_lines)
            cx1 = max(float(c["bbox"][2]) for c in cont_lines)
            cy1 = max(float(c["bbox"][3]) for c in cont_lines)
            comment_blocks.append({
                "id": f"p{page_num:03d}_b{seq:03d}",
                "page": page_num,
                "type": "PROSE",
                "source_text": html.escape(cont_text),
                "translated_text": None,
                "orig_line_count": len(cont_lines),
                "source_char_count": len(cont_text),
                "target_char_budget": max(1, int(round(len(cont_text) * 1.08))),
                "bbox": [round(cx0, 2), round(cy0, 2), round(cx1, 2), round(cy1, 2)],
                "redact_bbox": [round(cx0, 2), round(cy0, 2), round(cx1, 2), round(cy1, 2)],
                "font_category": "mono",
                "font_size": round(cont_lines[0]["size"], 2),
                "bold": False,
                "italic": bool(cont_lines[0].get("italic", False)),
                "color": cont_lines[0]["color"],
                "align": "left",
                "line_height": 1.25 if len(cont_lines) >= 2 else 1.15,
                "first_line_indent": 0.0,
                "protected_tokens": {},
            })
            seq += 1
        idx = j

    return comment_blocks
