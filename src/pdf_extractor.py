"""
Orquestrador e fachada pública do Extrator Cirúrgico de PDFs (`Traduz_Livro`).

Arquitetura modular (Single Responsibility):
- `src/extractor_text_norm.py`: normalização de ligaduras/PUA, proteção de tokens inline e marcação HTML leve.
- `src/extractor_geometry.py`: análise vetorial, fusão colinear, segmentação de parágrafos/tabelas e ordenação de 2 colunas.
- `src/extractor_enrichment.py`: glossário automático de domínio, contexto estrutural, costura entre páginas e particionamento em lotes.
- `src/vector_math_detector.py`: equações em curvas vetoriais, sublinhados/tachados e texto em arco circular 360°.
"""
import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pymupdf

from .classifier import (
    CODE_SYNTAX_PATTERNS,
    MATH_UNICODE_CHARS,
    _is_natural_language_mono_prose,
    classify_block,
)
from .font_manager import detect_font_category
from .config import (
    AUTO_WATERMARK_PATTERNS,
    PDF_EXTRACT_TEXT_FLAGS,
    TARGET_EXPANSION_BUDGET_RATIO,
    WORK_DIR,
)
from .extractor_enrichment import (
    _enrich_blocks_with_context_and_cross_page_stitch,
    _extract_candidate_terms,
    _save_batch,
    partition_and_save_batches,
)
from .extractor_geometry import (
    _detect_alignment,
    _find_table_col_for_bbox,
    _get_vector_bullets,
    _get_vector_diagram_regions,
    _has_table_column_peer,
    _has_vector_bullet_to_left,
    _is_table_cell_continuation,
    _line_metrics,
    _merge_collinear_lines,
    _rect_intersects_any,
    _segment_block_into_logical_paragraphs,
    _split_span_for_midline_superscript,
    extract_page_table_regions,
    sort_page_blocks_column_aware,
)
from .layout_vision import (
    detect_page_layout_zones,
    ensure_doclayout_model,
    is_rect_in_vision_formula,
    page_needs_vision_layout,
)
from .extractor_text_norm import (
    BULLET_START_RE,
    _FOOTNOTE_START_RE,
    _build_rich_prose_payload,
    _extract_code_comments_from_lines,
    _is_neutral_body_color,
    _merge_adjacent_tags,
    _select_block_base_color,
    auto_protect_inline_math_tokens,
    auto_protect_inline_technical_tokens,
    normalize_extracted_pdf_ligatures,
)
from .font_manager import (
    detect_span_style,
    int_color_to_hex,
    strip_subset_prefix,
)
from .publisher_profiles import detect_publisher_profile
from .math_protector import (
    collect_protected_inline_math_clusters,
    decode_math_font_text,
    repair_unpaired_surrogate_math_spans,
    subtract_protected_rects,
)
from .tm_store import FuzzyTMIndex, is_synthetic_test_stem as _is_synthetic_test_stem, load_tm_cache
from .vector_math_detector import (
    annotate_inline_vector_underlines_and_strikethroughs,
    detect_and_merge_circular_arc_blocks,
    detect_vector_outlined_equations_on_page,
)

_LIST_BULLET_GLYPHS = {"•", "◦", "▪", "■", "▸", "‣", "◆", "◇", "○", "●", "□", "¡", "\uf0a1", "\uf0b7"}
_LIST_SYM_LEAD_RE = re.compile(r"^\s*[•◦▪■▸‣◆◇○●□¡\uf0a1\uf0b7]\s+\S")
_LIST_NUM_MARKER_RE = re.compile(r"^(?:\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))$")
_LIST_NUM_LEAD_RE = re.compile(r"^\s*(?:\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))\s+\S")


def _extract_math_block_prose_labels(
    group: List[Dict[str, Any]],
    page_num: int,
    seq: int,
    tm_cache: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Modo MATH_BLOCK Híbrido: mantém toda a equação e operadores intocados, mas extrai
    sub-spans que sejam frases puras em inglês (2+ palavras de 4+ letras sem símbolos matemáticos).
    """
    extracted: List[Dict[str, Any]] = []
    for m_ln in group:
        for m_sp in m_ln.get("spans", []):
            m_txt = (m_sp.get("text") or "").strip()
            has_math_parens = bool(re.search(r"\b[A-Za-z]{1,3}\s*\(|\([^A-Za-z]{0,4}\)", m_txt))
            if (
                len(re.findall(r"\b[A-Za-z]{4,}\b", m_txt)) >= 2
                and not any(c in MATH_UNICODE_CHARS for c in m_txt)
                and not any(op in m_txt for op in ("=", "+", "<", ">", "[", "]", "/", "*"))
                and not has_math_parens
            ):
                sb = [round(float(x), 2) for x in m_sp.get("bbox", m_ln["bbox"])]
                st = detect_span_style(m_sp.get("font", ""), m_sp.get("flags", 0))
                extracted.append({
                    "id": f"p{page_num:03d}_b{seq:03d}",
                    "page": page_num,
                    "type": "DIAGRAM_LABEL",
                    "source_text": html.escape(m_txt),
                    "translated_text": tm_cache.get(html.escape(m_txt)),
                    "orig_line_count": 1,
                    "source_char_count": len(m_txt),
                    "target_char_budget": int(round(len(m_txt) * TARGET_EXPANSION_BUDGET_RATIO)),
                    "bbox": sb,
                    "redact_bbox": sb,
                    "font_category": "serif",
                    "orig_font_name": strip_subset_prefix(m_sp.get("font", "")),
                    "font_size": round(float(m_sp.get("size", 10.0)), 2),
                    "bold": st["bold"],
                    "italic": st["italic"],
                    "color": int_color_to_hex(m_sp.get("color", 0)),
                    "align": "left",
                    "line_height": 1.15,
                    "first_line_indent": 0.0,
                    "dir": m_ln.get("dir", [1.0, 0.0]),
                    "origin": [round(float(x), 2) for x in m_sp.get("origin", (sb[0], sb[3]))],
                    "protected_tokens": {},
                })
                seq += 1
    return (extracted, seq)


_BROKEN_SMALLCAPS_WORD_RE = re.compile(
    r"\b(?:[a-z]+[A-Z][a-zA-Z]*|[A-Z][a-z]+[A-Z][a-zA-Z]*|[A-Z]{2,}[a-z]+[A-Z][a-zA-Z]*)\b"
)
_KNOWN_CAMEL_TERMS = {
    "iOS", "macOS", "iPadOS", "iPhone", "PyTorch", "TensorFlow", "JavaScript", "TypeScript",
    "GraphQL", "PostgreSQL", "MySQL", "MongoDB", "DuckDB", "PySpark", "MLflow", "LakeFlow",
    "GenAI", "OpenAI", "LangChain", "LangGraph", "LlamaIndex", "AutoML", "DevOps", "MLOps",
    "DataOps", "FinOps", "GitHub", "GitLab", "BigQuery", "PowerBI", "ChatGPT", "DeepSeek",
    "HuggingFace", "FastAPI", "NumPy", "SciPy", "Polars", "OneLake", "DeltaLake",
}


def _normalize_broken_smallcaps_line(r_ln: Dict[str, Any]) -> None:
    """
    Normaliza cabeçalhos correntes em versalete cujas fontes Apress/Springer possuem ToUnicode
    com capitalização corrompida ao ignorar /ActualText (ex: 'abouT The auThors',
    'Table of ConTenTs', 'Chapter 2  Generative ai on DatabriCks: FounDations...').
    """
    bbox = r_ln.get("bbox") or (0, 0, 0, 0)
    if float(bbox[1]) >= 85.0:
        return
    spans = r_ln.get("spans") or []
    if not spans:
        return
    if any(detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono" for s in spans):
        return
    max_sz = max(float(s.get("size", 10.0)) for s in spans)
    if max_sz > 11.8:
        return
    full_txt = "".join(s.get("text", "") for s in spans).strip()
    if len(full_txt) < 4:
        return
    weird_hits = [
        w for w in _BROKEN_SMALLCAPS_WORD_RE.findall(full_txt)
        if w not in _KNOWN_CAMEL_TERMS
    ]
    if weird_hits:
        for r_sp in spans:
            if r_sp.get("text"):
                r_sp["text"] = r_sp["text"].upper()


def deduplicate_contained_overlapping_blocks(
    page_blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Remove blocos filhos curtos (<= 4 palavras) extraídos em duplicidade dentro da bbox de um
    bloco pai maior na mesma página (comum em PDFs exportados do Google Docs com linhas justificadas).
    Só descarta quando >= 80% da área do filho está contida no pai e todas as palavras do filho
    já constam no texto do pai.
    """
    if len(page_blocks) < 2:
        return page_blocks

    drop_indices = set()
    plain_texts = [
        re.sub(r"<[^>]+>", "", str(b.get("source_text") or "")).strip().lower()
        for b in page_blocks
    ]
    word_lists = [re.findall(r"[a-zà-ÿ0-9]+", t) for t in plain_texts]

    for i, child in enumerate(page_blocks):
        if child.get("type", "PROSE") != "PROSE":
            continue
        c_words = word_lists[i]
        if not c_words or len(c_words) > 4:
            continue
        cb = child.get("bbox")
        if not cb or len(cb) != 4:
            continue
        cx0, cy0, cx1, cy1 = [float(v) for v in cb]
        c_area = max(1e-3, (cx1 - cx0) * (cy1 - cy0))
        c_len = len(plain_texts[i])
        c_fs = child.get("font_size")

        for j, parent in enumerate(page_blocks):
            if i == j or parent.get("type", "PROSE") != "PROSE":
                continue
            if len(plain_texts[j]) <= max(c_len * 2, c_len + 12):
                continue
            p_fs = parent.get("font_size")
            if c_fs is not None and p_fs is not None and abs(float(c_fs) - float(p_fs)) > 2.0:
                continue
            pb = parent.get("bbox")
            if not pb or len(pb) != 4:
                continue
            px0, py0, px1, py1 = [float(v) for v in pb]
            ix = max(0.0, min(cx1, px1) - max(cx0, px0))
            iy = max(0.0, min(cy1, py1) - max(cy0, py0))
            if (ix * iy) / c_area < 0.80:
                continue
            p_word_set = set(word_lists[j])
            if all(w in p_word_set for w in c_words):
                drop_indices.add(i)
                break

    if not drop_indices:
        return page_blocks
    return [b for idx, b in enumerate(page_blocks) if idx not in drop_indices]


def _promote_contrasting_medium_fonts_to_bold(text_dict: Dict[str, Any]) -> None:
    """
    Em editoras como a O'Reilly (ex.: `GuardianSans-Medium` vs `GuardianSans-Regular`/`GuardianSans-Light`),
    o peso `-Medium` atua visualmente como negrito (títulos de bullets, nomes de autores, créditos),
    mas o PDF não marca o bit `flags & 16`. Promove `-Medium` para `bold` (`flags |= 16`) apenas quando
    a mesma família de fonte também aparece em `-Regular`/`-Light`/`-Book` na mesma página — evitando
    marcar em negrito citações inteiras em `Gilroy-Medium` sem variante regular contrastante.
    """
    family_has_light_or_reg: set = set()
    family_has_medium: set = set()
    all_spans: List[Dict[str, Any]] = []

    for rb in text_dict.get("blocks", []):
        if rb.get("type") != 0:
            continue
        for ln in rb.get("lines", []):
            for sp in ln.get("spans", []):
                if not (sp.get("text") or "").strip():
                    continue
                all_spans.append(sp)
                fn = strip_subset_prefix(str(sp.get("font") or "")).lower()
                if "-" in fn:
                    fam, weight = fn.split("-", 1)
                else:
                    continue
                if any(k in weight for k in ("regular", "light", "book", "roman", "thin")):
                    family_has_light_or_reg.add(fam)
                elif "medium" in weight or weight == "med":
                    family_has_medium.add(fam)

    contrasting_families = family_has_light_or_reg & family_has_medium
    if not contrasting_families:
        return

    for sp in all_spans:
        fn = strip_subset_prefix(str(sp.get("font") or "")).lower()
        if "-" not in fn:
            continue
        fam, weight = fn.split("-", 1)
        if fam in contrasting_families and ("medium" in weight or weight == "med"):
            sp["flags"] = int(sp.get("flags", 0)) | 16


_FSTRING_VAR_RE = re.compile(
    r"\{(?![^{}\n]*['\"][A-Za-z0-9_\-]+['\"]\s*:)[^{}\n]{0,45}[A-Za-z_][A-Za-z0-9_]*[^{}\n]{0,55}\}"
)
_PROMPT_INLINE_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]*[^\s\"'<>)\].,;:!?]")
_PROMPT_ESCAPE_SEQ_RE = re.compile(r'\\[ntr"\'\\]')
_HARD_PROMPT_CODE_RE = re.compile(
    r'"""|\'\'\'|[{}]|\\(?![ntr"\'\\])|=>|::|==|!=|<=|>=|\+=|-=|"[A-Za-z0-9_\-]+"\s*:'
)
_PROMPT_PY_KEYWORD_LINE_RE = re.compile(
    r"(?m)^\s*(?:def|class|import|from\s+\S+\s+import|return|yield|raise|pass|break|continue|else\s*:|elif\s+|try\s*:|except\b|finally\s*:|with\s+.+\s+as\s+|async\s+def|await\s+\w+\(|SELECT\s+|INSERT\s+INTO|UPDATE\s+|DELETE\s+FROM|CREATE\s+TABLE)\b"
)
_PROMPT_ASSIGNMENT_LINE_RE = re.compile(r"(?m)^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*")
_PROMPT_ASSIGNMENT_SPACED_RE = re.compile(r"(?m)^\s*[A-Za-z_][A-Za-z0-9_]*\s+=\s+")
_PROMPT_SHORT_HEADER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\s\-&/]{0,42}:$")
_PROMPT_FSTRING_FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\s'\-&/]{1,48}:\s*(?:FVAR\s*)+$")
_PROMPT_LIST_START_RE = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+|#{2,6}\s+)")
_STRUCTURED_KV_ROW_RE = re.compile(r"^\s*[A-Z][A-Za-z0-9 '()/.\-&]{1,34}\s*:\s+\S")
_DARK_KV_TABLE_ROW_RE = re.compile(
    r"^\s*[A-Z][A-Za-z0-9 ()/.\-&]{1,26}\s+:\s+\S|^\s*[A-Z][A-Za-z]{1,16}(?:\s+(?:&|[A-Za-z()/.\-&]{2,16})){1,3}\s*:\s+\S"
)
_PROMPT_INLINE_CALL_RE = re.compile(
    r"\{(?![^{}\n]*['\"][A-Za-z0-9_\-]+['\"]\s*:)[^{}\n]{0,45}[A-Za-z_][A-Za-z0-9_]*[^{}\n]{0,55}\}"
    r"|https?://(?:(?!&(?:quot|lt|gt|#x27);)[^\s\"'<>)\]])+"
    r"|\\[ntr]"
    r"|`[A-Za-z0-9_.\-/: ]{1,56}`"
    r"|\b[A-Z][A-Z0-9_]{2,24}=[A-Za-z0-9_.\-]+\b"
    r"|\b[a-z][a-z0-9_]{1,24}=\d+(?:\.\d+)?\b"
    r"|\b[A-Za-z_][A-Za-z0-9_]*\[\]"
    r"|\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\([^()\n]{0,100}\)"
    r"|\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"
    r"|\b[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]+)+\b"
)
_TRIPLE_QUOTE_OPEN_PROSE_RE = re.compile(
    r'^(\s*(?:(?:[A-Za-z_][A-Za-z0-9_]*\s*=\s*(?:[A-Za-z_][A-Za-z0-9_.]*\s*\+\s*)?)|(?:\+\s*))?[frbuFRBU]{0,2}(?:"""["\']?|\'\'\'[\'"]?))[ \t]*(\S.*)$',
    re.DOTALL,
)
_TRIPLE_QUOTE_CLOSE_PROSE_RE = re.compile(
    r'^(.*?\S)[ \t]*((?:"""|\'\'\')\s*,?\s*\)?\s*)$',
    re.DOTALL,
)
_NON_PROSE_CODE_VAR_NAMES = frozenset({
    "name", "model", "model_name", "model_id", "id", "uid", "uuid", "url", "uri",
    "endpoint", "base_url", "path", "filepath", "file_path", "filename", "file_name",
    "dir", "directory", "key", "api_key", "secret", "token", "role", "type", "ticker",
    "symbol", "symbols", "encoding", "format", "fmt", "date_format", "pattern", "regex",
    "cmd", "command", "sql", "table", "table_name", "column", "field", "header",
    "headers", "env", "method", "mode", "level", "status", "state", "version", "host",
    "hostname", "port", "region", "project", "dataset", "bucket", "index", "collection",
    "namespace", "provider", "vendor", "engine", "driver", "protocol", "scheme",
    "prefix", "suffix", "sep", "delimiter", "charset", "locale", "lang", "language",
    "timezone", "tz", "currency", "unit", "units", "color", "colour", "font", "style",
    "class", "tag", "label_col", "target_col", "output_file", "input_file", "log_file",
    "db_path", "conn_str", "dsn", "final_decision", "final", "blocked_at",
})
_EXPLICIT_PROMPT_VAR_NAMES = frozenset({
    "input", "prompt", "system_prompt", "user_prompt", "instructions", "instruction",
    "description", "tool_description", "message", "user_message", "system_message",
    "query", "user_query", "question", "help", "task", "goal", "backstory",
    "expected_output", "content", "q",
})
_QUOTED_ARG_PROMPT_LINE_RE = re.compile(
    r"""^(?P<prefix>\s*(?:(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\+)\s*)?[frbuFRBU]{0,2}(?P<q>['"])(?:\\[ntr])*)(?P<inner>(?:(?!(?P=q)|\\).|\\.)+)(?P<suffix>(?P=q)\s*,?\s*[\)\}\]]*\s*;?\s*)$"""
)
_DOCTEST_LINE_RE = re.compile(r"^\s*(?:>>>|\.\.\.)(?:\s|$)")
_STANDALONE_DOCSTRING_OPEN_RE = re.compile(r"^\s*(?:r|f|rf|fr)?(?:\"\"\"|''')\s*\S", re.IGNORECASE)
_DARK_JSON_KV_PROSE_RE = re.compile(
    r'^(\s*"[^"\n]{1,60}"\s*:\s*")((?:[^"\\]|\\u[0-9a-fA-F]{4})+)("\s*,?\s*)$',
    re.DOTALL,
)
_DARK_JSON_KV_OPEN_PROSE_RE = re.compile(
    r'^(\s*"[^"\n]{1,60}"\s*:\s*")((?:[^"\\{}]|\\u[0-9a-fA-F]{4}){18,})$',
    re.DOTALL,
)
_DARK_DICT_CONTENT_RE = re.compile(
    r'^(\s*\{[^{}\n]{0,90}[\'"]content[\'"]\s*:\s*[\'"])(.+?)([\'"]\s*\}\s*,?\s*)$',
    re.DOTALL,
)
_DARK_JSON_ARR_FULL_RE = re.compile(r'^(\s*")((?:[^"\\{}]|\\u[0-9a-fA-F]{4})+?)("\s*,?\s*)$', re.DOTALL)
_DARK_JSON_ARR_OPEN_RE = re.compile(r'^(\s*")((?:[^"\\{}]|\\u[0-9a-fA-F]{4}){18,})$', re.DOTALL)
_DARK_JSON_ARR_CLOSE_RE = re.compile(r'^((?:[^"\\{}]|\\u[0-9a-fA-F]{4}){10,}?)("\s*,?\s*)$', re.DOTALL)
_DARK_DICT_CLOSE_RE = re.compile(r"^((?:[^'\\{}]|\\u[0-9a-fA-F]{4}){12,}?)('\s*\}\s*\]?\s*,?\s*)$", re.DOTALL)
_DARK_DICT_OBJ_START_RE = re.compile(r"""^\s*\[?\{\s*['"][A-Za-z_][A-Za-z0-9_]{0,40}['"]\s*:""")
_DARK_PY_DICT_KEY_LINE_RE = re.compile(r"""^\s*['"][A-Za-z_][A-Za-z0-9_]{0,40}['"]\s*:""")
_DARK_JSON_STRUCT_ONLY_RE = re.compile(r"^\s*[\{\}\[\]],?\s*$")
_DARK_JSON_KEY_LINE_RE = re.compile(r'^\s*"[^"\n]{1,60}"\s*:')


def _strip_prompt_fstring_and_urls(txt: str) -> str:
    """Remove placeholders `{expr}` de f-strings, URLs inline e escapes `\n`/`\t` antes de validar sintaxe de código em prompts."""
    out = _FSTRING_VAR_RE.sub("FVAR", txt)
    out = _PROMPT_INLINE_URL_RE.sub("FURL", out)
    out = _PROMPT_ESCAPE_SEQ_RE.sub(" ", out)
    return out


def _has_uniform_chromatic_string_color(
    spans: List[Dict[str, Any]],
    allow_fstring_var_spans: bool = True,
) -> bool:
    """Retorna True se os spans visíveis fora de `{...}` compartilham uma mesma cor cromática de string literal (ex.: verde #50a14f), permitindo expressões `{var['k']}` multi-span."""
    full_raw = "".join((sp.get("text") or "") for sp in spans)
    f_ranges: List[Tuple[int, int]] = (
        [(m.start(), m.end()) for m in _FSTRING_VAR_RE.finditer(full_raw)]
        if (allow_fstring_var_spans and "{" in full_raw and "}" in full_raw)
        else []
    )
    rgb_list: List[Tuple[int, int, int]] = []
    pos = 0
    for sp in spans:
        raw_s = sp.get("text") or ""
        sp_start = pos
        pos += len(raw_s)
        st = raw_s.strip()
        if not st:
            continue
        l_trim = len(raw_s) - len(raw_s.lstrip())
        r_trim = len(raw_s.rstrip())
        ts, te = sp_start + l_trim, sp_start + r_trim
        if allow_fstring_var_spans and (
            _FSTRING_VAR_RE.fullmatch(st)
            or any(fs <= ts and te <= fe for fs, fe in f_ranges)
        ):
            continue
        if re.fullmatch(r'(?:\\[ntr"\'\\])+', st):
            continue
        col_int = int(sp.get("color", 0) or 0)
        r_c = (col_int >> 16) & 255
        g_c = (col_int >> 8) & 255
        b_c = col_int & 255
        if (max(r_c, g_c, b_c) - min(r_c, g_c, b_c)) < 40:
            return False
        rgb_list.append((r_c, g_c, b_c))
    if not rgb_list:
        return False
    r0, g0, b0 = rgb_list[0]
    return all(
        abs(r - r0) <= 25 and abs(g - g0) <= 25 and abs(b - b0) <= 25
        for r, g, b in rgb_list[1:]
    )


def _match_quoted_arg_prompt_line(
    all_spans: List[Dict[str, Any]],
    group_text: str,
) -> Optional[Tuple[str, str]]:
    """
    Detecta argumento posicional/nomeado ou atribuição Python de 1 linha com prompt/descrição
    em prosa natural dentro de string cromática (ex.: `input="What is today's date...?",`,
    `prompt = "Who was..."`, `description="Get fundamental ratios..."`, `'Provide Apple fundamentals')`).
    Ignora identificadores técnicos (`name=`, `model=`, `url=`, `sql=`, etc.).
    """
    raw = group_text.rstrip("\n")
    if "\n" in raw.strip():
        return None
    m = _QUOTED_ARG_PROMPT_LINE_RE.match(raw)
    if not m:
        return None
    prefix = m.group("prefix")
    var_name = (m.group("var") or "").strip().lower()
    inner = m.group("inner").strip()
    suffix = m.group("suffix")
    if not inner or len(inner) < 12 or " " not in inner:
        return None
    if var_name and var_name in _NON_PROSE_CODE_VAR_NAMES:
        return None
    # Bloqueia URLs, caminhos de arquivo, SQL, JSON embutido e setas de log de debug
    if re.search(
        r"https?://|\b(?:SELECT|INSERT|UPDATE|DELETE|CREATE\s+TABLE)\b|\{\s*['\"]|->|[A-Za-z]+-[A-Za-z0-9]+-[A-Za-z0-9]+",
        inner,
    ):
        return None
    if re.search(r"(?:^|\s)/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", inner):
        return None
    is_explicit_prompt_var = bool(
        var_name
        and (
            var_name in _EXPLICIT_PROMPT_VAR_NAMES
            or var_name.startswith(("prompt_", "input_", "query_", "question_", "system_prompt", "user_prompt"))
            or var_name.endswith(("_prompt", "_instructions", "_description", "_question", "_query", "_message"))
        )
    )
    if not is_explicit_prompt_var and re.search(r"[A-Za-z0-9]_[A-Za-z0-9]", inner):
        return None
    # Sem variável explícita, rejeita string solta sem fechamento de chamada/vírgula/espaço de prosa clara
    if not var_name and not re.search(r"[,)\]}]", suffix):
        return None
    has_chromatic_str = False
    for sp in all_spans:
        st = (sp.get("text") or "").strip()
        if not st or len(re.findall(r"[A-Za-z]{2,}", st)) < 2:
            continue
        col_int = int(sp.get("color", 0) or 0)
        r_c, g_c, b_c = (col_int >> 16) & 255, (col_int >> 8) & 255, col_int & 255
        if (max(r_c, g_c, b_c) - min(r_c, g_c, b_c)) >= 40:
            has_chromatic_str = True
            break
    if not has_chromatic_str:
        return None
    cleaned = _strip_prompt_fstring_and_urls(inner)
    if _HARD_PROMPT_CODE_RE.search(cleaned) or _PROMPT_PY_KEYWORD_LINE_RE.search(cleaned):
        return None
    words = [w for w in re.findall(r"[A-Za-z]{2,}", cleaned) if w not in ("FVAR", "FURL")]
    if len(words) < 3:
        return None
    if _is_natural_language_mono_prose(cleaned) or (is_explicit_prompt_var and len(words) >= 3):
        return (prefix, suffix)
    return None


def _is_quoted_arg_prompt_line(ln: Dict[str, Any]) -> bool:
    return _match_quoted_arg_prompt_line(ln.get("spans", []), ln.get("text") or "") is not None


def _is_triple_quote_boundary_prompt_line(ln: Dict[str, Any]) -> bool:
    """Detecta linha de abertura/fechamento `\"\"\"` que traz prosa em cor cromática de string (ex.: `input_user_1 = \"\"\"Current Market Situation:` ou `What rebalancing action should I take?\"\"\"`)."""
    txt = (ln.get("text") or "").strip()
    if '"""' not in txt and "'''" not in txt:
        return False
    # Exige ao menos um span cromático com prosa real
    has_chromatic_prose = False
    for sp in ln.get("spans", []):
        st = (sp.get("text") or "").strip()
        if not st:
            continue
        col_int = int(sp.get("color", 0) or 0)
        r_c, g_c, b_c = (col_int >> 16) & 255, (col_int >> 8) & 255, col_int & 255
        if (max(r_c, g_c, b_c) - min(r_c, g_c, b_c)) >= 40 and len(re.findall(r"[A-Za-z]{2,}", st)) >= 2:
            has_chromatic_prose = True
            break
    if not has_chromatic_prose:
        # Permite também abertura isolada de docstring monocromática (`"""A node in...`, sem atribuição `=`)
        if not _STANDALONE_DOCSTRING_OPEN_RE.match(txt):
            return False
    inner = txt
    m_open = _TRIPLE_QUOTE_OPEN_PROSE_RE.match(inner)
    if m_open:
        inner = m_open.group(2).strip()
    m_close = _TRIPLE_QUOTE_CLOSE_PROSE_RE.match(inner)
    if m_close:
        inner = m_close.group(1).strip()
    if not inner or inner == txt:
        return False
    cleaned_inner = _strip_prompt_fstring_and_urls(inner)
    if _HARD_PROMPT_CODE_RE.search(cleaned_inner) or _PROMPT_PY_KEYWORD_LINE_RE.search(cleaned_inner):
        return False
    words = [w for w in re.findall(r"[A-Za-z]{2,}", cleaned_inner) if w not in ("FVAR", "FURL")]
    return len(words) >= 2


def _is_pure_quoted_code_literal(txt: str) -> bool:
    """Rejeita literais curtos entre aspas sem prosa real (ex.: '\"gpt-4o-mini\"', '\"AAPL\"', '\"strong|neutral|weak\"')."""
    s = txt.strip().rstrip(",").strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        inner = s[1:-1].strip()
        if " " not in inner or len(re.findall(r"[A-Za-z]{2,}", inner)) < 3:
            return True
    return False


def _split_code_box_prompt_groups(
    logical_groups: List[List[Dict[str, Any]]],
    code_bg_boxes: List[pymupdf.Rect],
) -> List[List[Dict[str, Any]]]:
    """
    Em caixas de código com destaque de sintaxe (ex.: prompts Python em verde dentro de `\"\"\"...\"\"\"`),
    separa linhas de código executável / delimitadores `\"\"\"` das linhas puramente de texto colorido,
    e preserva quebras entre cabeçalhos curtos (`Tasks:`, `Steps to follow:`) e itens de lista (`- ...`, `1. ...`).
    Não altera grupos sem texto cromático em caixas de código.
    """
    if not code_bg_boxes:
        return logical_groups
    out_groups: List[List[Dict[str, Any]]] = []
    for group in logical_groups:
        g_rect = pymupdf.Rect(
            min(ln["bbox"][0] for ln in group),
            min(ln["bbox"][1] for ln in group),
            max(ln["bbox"][2] for ln in group),
            max(ln["bbox"][3] for ln in group),
        )
        if not any(cb.intersects(g_rect) for cb in code_bg_boxes):
            out_groups.append(group)
            continue
        all_sp = [sp for ln in group for sp in ln.get("spans", [])]
        tot_c = sum(len((s.get("text") or "").strip()) for s in all_sp) or 1
        mon_c = sum(
            len((s.get("text") or "").strip())
            for s in all_sp
            if detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono"
        )
        if (mon_c / tot_c) < 0.65:
            out_groups.append(group)
            continue

        def _is_pure_prompt_str_line(ln: Dict[str, Any]) -> bool:
            txt = (ln.get("text") or "").strip()
            if not txt:
                return False
            if re.fullmatch(r"[\-=_*~#\u2500\u2501\u2550]{5,}", txt):
                return False
            if not _has_uniform_chromatic_string_color(ln.get("spans", [])):
                return False
            cleaned_txt = _strip_prompt_fstring_and_urls(txt)
            if _HARD_PROMPT_CODE_RE.search(cleaned_txt) or _PROMPT_PY_KEYWORD_LINE_RE.search(cleaned_txt):
                return False
            if _PROMPT_ASSIGNMENT_LINE_RE.search(cleaned_txt) or _is_pure_quoted_code_literal(cleaned_txt):
                return False
            if not any(w not in ("FVAR", "FURL") for w in re.findall(r"[A-Za-z]{2,}", cleaned_txt)):
                return False
            return True

        flags = [_is_pure_prompt_str_line(ln) for ln in group]
        tq_flags = [_is_triple_quote_boundary_prompt_line(ln) or _is_quoted_arg_prompt_line(ln) for ln in group]
        if not any(flags) and not any(tq_flags):
            out_groups.append(group)
            continue

        # Se a linha anterior (no grupo já encerrado) era código/JSON não finalizado e este grupo
        # é uma continuação em minúscula no meio da frase (ex.: `input_user_2="... 35%\nand cash to 15%."`),
        # reanexa ao bloco de código para jamais traduzir metade de uma string quebrada.
        if (
            all(flags)
            and out_groups
            and not _is_pure_prompt_str_line(out_groups[-1][-1])
            and not (_is_triple_quote_boundary_prompt_line(out_groups[-1][-1]) or _is_quoted_arg_prompt_line(out_groups[-1][-1]))
        ):
            prev_last = out_groups[-1][-1]
            cur_first = group[0]
            prev_t = (prev_last.get("text") or "").strip()
            cur_t = (cur_first.get("text") or "").strip()
            v_gap = float(cur_first["bbox"][1]) - float(prev_last["bbox"][3])
            line_h = max(6.0, float(prev_last["bbox"][3]) - float(prev_last["bbox"][1]))
            same_box = any(
                cb.intersects(pymupdf.Rect(prev_last["bbox"])) and cb.intersects(pymupdf.Rect(cur_first["bbox"]))
                for cb in code_bg_boxes
            )
            prev_clean_opener = prev_t.endswith(('"""', "'''", "(", "[", "{", ",", ":")) and "//" not in prev_t
            cur_is_param_doc = bool(re.match(r"^[a-z][a-z0-9_]*:\s+[A-Z]", cur_t))
            cur_is_quoted_line = bool(re.match(r'^[frbuFRBU]?["\']', cur_t))
            if (
                same_box
                and -1.0 <= v_gap <= line_h * 1.15
                and not prev_clean_opener
                and cur_t
                and cur_t[0].islower()
                and not cur_is_param_doc
                and not cur_is_quoted_line
            ):
                out_groups[-1].extend(group)
                continue

        # Re-costura continuação órfã de linha quebrada dentro de prompt colorido (ex.: '... with 2-3' + '\nsentence justification.')
        if (
            all(flags)
            and out_groups
            and all(_is_pure_prompt_str_line(ln) or _is_triple_quote_boundary_prompt_line(ln) for ln in out_groups[-1])
        ):
            prev_last = out_groups[-1][-1]
            cur_first = group[0]
            prev_txt_end = (prev_last.get("text") or "").strip()
            cur_txt_start = (cur_first.get("text") or "").strip()
            v_gap = float(cur_first["bbox"][1]) - float(prev_last["bbox"][3])
            line_h = max(6.0, float(prev_last["bbox"][3]) - float(prev_last["bbox"][1]))
            same_box = any(
                cb.intersects(pymupdf.Rect(prev_last["bbox"])) and cb.intersects(pymupdf.Rect(cur_first["bbox"]))
                for cb in code_bg_boxes
            )
            if (
                same_box
                and -1.0 <= v_gap <= line_h * 1.15
                and prev_txt_end
                and prev_txt_end[-1] not in ".!?:;)"
                and not prev_txt_end.endswith(('"""', "'''", '""",', "''',"))
                and not _PROMPT_LIST_START_RE.match(cur_txt_start)
                and not _PROMPT_SHORT_HEADER_RE.match(cur_txt_start)
                and not _STRUCTURED_KV_ROW_RE.match(cur_txt_start)
            ):
                out_groups[-1].extend(group)
                continue

        if len(group) < 2:
            out_groups.append(group)
            continue

        # Classifica cada linha em: 'code', 'tq' (abertura/fechamento """ com prosa), ou 'str' (linha puramente cromática)
        tags: List[str] = []
        for is_str, is_tq in zip(flags, tq_flags):
            if is_tq:
                tags.append("tq")
            elif is_str:
                tags.append("str")
            else:
                tags.append("code")

        # Mantém continuações em minúscula de meio de frase presas à linha imediatamente anterior
        for _i in range(1, len(tags)):
            if tags[_i] == "str" and tags[_i - 1] in ("code", "tq"):
                _prev_t = (group[_i - 1].get("text") or "").strip()
                _cur_t = (group[_i].get("text") or "").strip()
                _prev_clean_opener = _prev_t.endswith(('"""', "'''", "(", "[", "{", ",", ":")) and "//" not in _prev_t
                _cur_is_param_doc = bool(re.match(r"^[a-z][a-z0-9_]*:\s+[A-Z]", _cur_t))
                _cur_is_quoted_line = bool(re.match(r'^[frbuFRBU]?["\']', _cur_t))
                if (
                    not _prev_clean_opener
                    and _cur_t
                    and _cur_t[0].islower()
                    and not _cur_is_param_doc
                    and not _cur_is_quoted_line
                ):
                    tags[_i] = tags[_i - 1]

        runs: List[Tuple[str, List[Dict[str, Any]]]] = []
        for ln, tag in zip(group, tags):
            if tag == "tq":
                # Cada linha de fronteira """ abre seu próprio bloco (exceto continuação minúscula já marcada como 'tq')
                if runs and runs[-1][0] == "tq" and not (_is_triple_quote_boundary_prompt_line(ln) or _is_quoted_arg_prompt_line(ln)):
                    runs[-1][1].append(ln)
                else:
                    runs.append(("tq", [ln]))
            elif runs and runs[-1][0] == tag:
                runs[-1][1].append(ln)
            else:
                runs.append((tag, [ln]))

        for tag, run in runs:
            if tag != "str" or len(run) < 2:
                out_groups.append(run)
                continue
            sub: List[Dict[str, Any]] = [run[0]]
            for ln in run[1:]:
                cur_txt = (ln.get("text") or "").strip()
                prev_txt = (sub[-1].get("text") or "").strip()
                starts_item = bool(_PROMPT_LIST_START_RE.match(cur_txt)) or bool(_PROMPT_SHORT_HEADER_RE.match(cur_txt))
                prev_is_hdr = bool(_PROMPT_SHORT_HEADER_RE.match(prev_txt))
                both_kv = bool(_STRUCTURED_KV_ROW_RE.match(cur_txt)) and bool(_STRUCTURED_KV_ROW_RE.match(prev_txt))
                if starts_item or prev_is_hdr or both_kv:
                    out_groups.append(sub)
                    sub = [ln]
                else:
                    sub.append(ln)
            if sub:
                out_groups.append(sub)
    return out_groups


def _split_dark_box_json_groups(
    logical_groups: List[List[Dict[str, Any]]],
    dark_bg_boxes: List[pymupdf.Rect],
) -> List[List[Dict[str, Any]]]:
    """
    Em caixas escuras de saída de LLM contendo JSON ou dict Python (`"highlights": [ ... ]`,
    `"conversation_summary": "..."`, `{'role': 'assistant', 'content': '...'}`), separa cada
    item lógico de JSON mantendo linhas quebradas da mesma string unidas no mesmo grupo.
    """
    if not dark_bg_boxes:
        return logical_groups
    out_groups: List[List[Dict[str, Any]]] = []
    for group in logical_groups:
        if len(group) < 2:
            out_groups.append(group)
            continue
        g_rect = pymupdf.Rect(
            min(ln["bbox"][0] for ln in group),
            min(ln["bbox"][1] for ln in group),
            max(ln["bbox"][2] for ln in group),
            max(ln["bbox"][3] for ln in group),
        )
        if not any(db.intersects(g_rect) for db in dark_bg_boxes):
            out_groups.append(group)
            continue
        texts = [(ln.get("text") or "").strip() for ln in group]
        has_json_struct = any(
            _DARK_JSON_STRUCT_ONLY_RE.match(t)
            or _DARK_JSON_KEY_LINE_RE.match(t)
            or _DARK_PY_DICT_KEY_LINE_RE.match(t)
            or _DARK_DICT_CONTENT_RE.match(t)
            or _DARK_DICT_OBJ_START_RE.match(t)
            or _DARK_JSON_ARR_FULL_RE.match(t)
            or _DARK_JSON_ARR_OPEN_RE.match(t)
            or _DARK_JSON_ARR_CLOSE_RE.match(t)
            for t in texts
        )
        if not has_json_struct:
            out_groups.append(group)
            continue

        sub: List[Dict[str, Any]] = [group[0]]
        for ln in group[1:]:
            cur_t = (ln.get("text") or "").strip()
            prev_t = (sub[-1].get("text") or "").strip()
            prev_closed = (
                bool(_DARK_JSON_STRUCT_ONLY_RE.match(prev_t))
                or prev_t.endswith(("{", "[", '",', '"', "}", "]", "},", "],", '"}', '"},', '"}]', "'}", "'},", "'}]"))
                or bool(re.search(r":\s*(?:-?\d+(?:\.\d+)?|true|false|null),?\s*$", prev_t))
            )
            cur_new_item = (
                bool(_DARK_JSON_STRUCT_ONLY_RE.match(cur_t))
                or bool(_DARK_JSON_KEY_LINE_RE.match(cur_t))
                or bool(_DARK_PY_DICT_KEY_LINE_RE.match(cur_t))
                or bool(_DARK_DICT_CONTENT_RE.match(cur_t))
                or bool(_DARK_DICT_OBJ_START_RE.match(cur_t))
                or (cur_t.startswith('"') and prev_closed)
            )
            if cur_new_item or bool(_DARK_JSON_STRUCT_ONLY_RE.match(prev_t)) or prev_t.endswith(("{", "[")):
                out_groups.append(sub)
                sub = [ln]
            else:
                sub.append(ln)
        if sub:
            out_groups.append(sub)
    return out_groups


_DARK_BOX_REACT_PREFIX_RE = re.compile(
    r"^\s*(?:Thought|Action|Action Input|Observation|Answer|Final Answer|Reasoning|Summary|Conclusion|Verdict|Rationale)\s*:",
    re.IGNORECASE,
)


def _split_dark_box_react_groups(
    logical_groups: List[List[Dict[str, Any]]],
    dark_bg_boxes: List[pymupdf.Rect],
) -> List[List[Dict[str, Any]]]:
    """
    Em caixas escuras de saída de agente/terminal (ex.: traces ReAct com Thought/Action/Action Input/Answer),
    separa cada campo rotulado para que `Thought:` / `Answer:` virem PROSE traduzível enquanto
    `Action: get_latest_price` e `Action Input: {...}` permaneçam travados como CODE_BLOCK.
    """
    if not dark_bg_boxes:
        return logical_groups
    out_groups: List[List[Dict[str, Any]]] = []
    for group in logical_groups:
        if len(group) < 2:
            out_groups.append(group)
            continue
        g_rect = pymupdf.Rect(
            min(ln["bbox"][0] for ln in group),
            min(ln["bbox"][1] for ln in group),
            max(ln["bbox"][2] for ln in group),
            max(ln["bbox"][3] for ln in group),
        )
        if not any(db.intersects(g_rect) for db in dark_bg_boxes):
            out_groups.append(group)
            continue
        hits = sum(1 for ln in group if _DARK_BOX_REACT_PREFIX_RE.match((ln.get("text") or "").strip()))
        if hits < 2:
            out_groups.append(group)
            continue
        sub: List[Dict[str, Any]] = [group[0]]
        for ln in group[1:]:
            if _DARK_BOX_REACT_PREFIX_RE.match((ln.get("text") or "").strip()):
                out_groups.append(sub)
                sub = [ln]
            else:
                sub.append(ln)
        if sub:
            out_groups.append(sub)
    return out_groups


_DARK_CONSOLE_LOG_LINE_RE = re.compile(
    r"^\s*(?:"
    r"={6,}\s*$|-{6,}\s*$"
    r"|={2,}\s+\S.*?\s*={2,}\s*$"
    r"|\[(?:token usage|Tool|FunctionCall|FunctionExecutionResult)\b"
    r"|\[[A-Za-z][A-Za-z0-9_]*\]\s*\[(?:Tool|FunctionCall|FunctionExecutionResult)\b"
    r"|(?:arguments|content|args)\s*=\s*['\"{\[]"
    r")"
    r"|\binput\s*=\s*[\d,]+\s+output\s*=\s*[\d,]+",
    re.IGNORECASE,
)


def _split_dark_box_console_groups(
    logical_groups: List[List[Dict[str, Any]]],
    dark_bg_boxes: List[pymupdf.Rect],
) -> List[List[Dict[str, Any]]]:
    """
    Em caixas escuras de console/terminal que misturam logs técnicos (`[Tool: ...]`, `[FunctionCall(...)]`,
    `[token usage] input=...`, separadores `====`) com linhas de saída em prosa/resumo (`Running agent...`,
    `Investment memo...`, `Summary`, `Takeaway`), separa os blocos técnicos dos blocos de prosa para que
    apenas a prosa seja extraída para tradução, mantendo chamadas de ferramenta e métricas de tokens travadas,
    e preserva linhas individuais de tabelas de resumo `Key : Value` sem colapsá-las em um único parágrafo.
    """
    if not dark_bg_boxes:
        return logical_groups
    stage1_groups: List[List[Dict[str, Any]]] = []
    for group in logical_groups:
        if len(group) < 2:
            stage1_groups.append(group)
            continue
        g_rect = pymupdf.Rect(
            min(ln["bbox"][0] for ln in group),
            min(ln["bbox"][1] for ln in group),
            max(ln["bbox"][2] for ln in group),
            max(ln["bbox"][3] for ln in group),
        )
        if not any(db.intersects(g_rect) for db in dark_bg_boxes):
            stage1_groups.append(group)
            continue
        flags = [bool(_DARK_CONSOLE_LOG_LINE_RE.search((ln.get("text") or "").strip())) for ln in group]
        if not any(flags) or all(flags):
            stage1_groups.append(group)
            continue
        sub: List[Dict[str, Any]] = [group[0]]
        prev_is_log = flags[0]
        for ln, is_log in zip(group[1:], flags[1:]):
            if is_log != prev_is_log:
                stage1_groups.append(sub)
                sub = [ln]
                prev_is_log = is_log
            else:
                sub.append(ln)
        if sub:
            stage1_groups.append(sub)

    out_groups: List[List[Dict[str, Any]]] = []
    for group in stage1_groups:
        if len(group) < 2:
            out_groups.append(group)
            continue
        g_rect = pymupdf.Rect(
            min(ln["bbox"][0] for ln in group),
            min(ln["bbox"][1] for ln in group),
            max(ln["bbox"][2] for ln in group),
            max(ln["bbox"][3] for ln in group),
        )
        if not any(db.intersects(g_rect) for db in dark_bg_boxes):
            out_groups.append(group)
            continue
        kv_flags = [bool(_DARK_KV_TABLE_ROW_RE.match((ln.get("text") or "").strip())) for ln in group]
        if sum(1 for f in kv_flags if f) < 2:
            out_groups.append(group)
            continue
        sub_kv: List[Dict[str, Any]] = []
        for ln, is_kv in zip(group, kv_flags):
            if is_kv:
                if sub_kv:
                    out_groups.append(sub_kv)
                    sub_kv = []
                out_groups.append([ln])
            else:
                sub_kv.append(ln)
        if sub_kv:
            out_groups.append(sub_kv)
    return out_groups


def _match_triple_quote_boundary_prompt(
    all_spans: List[Dict[str, Any]],
    group_text: str,
    *,
    allow_monochrome: bool = False,
) -> Optional[Tuple[str, str]]:
    """
    Se o bloco é uma linha/parágrafo de fronteira `\"\"\"` com prosa (ex.: `input_user_1 = \"\"\"Current Market Situation:`,
    `\"\"\"A node in the LATS search tree.` ou `What rebalancing action should I take?\"\"\"`), retorna
    `(prefix_to_protect, suffix_to_protect)` para proteger deterministicamente os delimitadores em `<c>`
    sem jamais quebrar sintaxe Python.
    """
    raw = group_text
    if '"""' not in raw and "'''" not in raw:
        return None
    if not allow_monochrome:
        has_chromatic_prose = False
        for sp in all_spans:
            st = (sp.get("text") or "").strip()
            if not st:
                continue
            col_int = int(sp.get("color", 0) or 0)
            r_c, g_c, b_c = (col_int >> 16) & 255, (col_int >> 8) & 255, col_int & 255
            if (max(r_c, g_c, b_c) - min(r_c, g_c, b_c)) >= 40 and len(re.findall(r"[A-Za-z]{2,}", st)) >= 2:
                has_chromatic_prose = True
                break
        if not has_chromatic_prose:
            return None

    prefix = ""
    suffix = ""
    inner = raw
    m_open = _TRIPLE_QUOTE_OPEN_PROSE_RE.match(inner)
    if m_open:
        prefix = m_open.group(1)
        inner = m_open.group(2)
    m_close = _TRIPLE_QUOTE_CLOSE_PROSE_RE.match(inner)
    if m_close:
        inner = m_close.group(1)
        suffix = m_close.group(2)
    inner_stripped = inner.strip()
    if not inner_stripped or (not prefix and not suffix):
        return None
    cleaned = _strip_prompt_fstring_and_urls(inner_stripped)
    if (
        _HARD_PROMPT_CODE_RE.search(cleaned)
        or _PROMPT_PY_KEYWORD_LINE_RE.search(cleaned)
        or _PROMPT_ASSIGNMENT_LINE_RE.search(cleaned)
    ):
        return None
    probe_no_calls = _PROMPT_INLINE_CALL_RE.sub("tool", cleaned)
    probe_no_brackets = re.sub(r"\[([^\[\]]{1,40})\]", r" \1 ", probe_no_calls)
    if any(pat.search(ln) for ln in probe_no_brackets.splitlines() for pat in CODE_SYNTAX_PATTERNS):
        return None
    plain_words = [w for w in re.findall(r"[A-Za-z]{2,}", probe_no_brackets) if w not in ("tool", "FVAR", "FURL")]
    if len(plain_words) >= 3 and _is_natural_language_mono_prose(probe_no_brackets):
        return (prefix, suffix)
    if len(plain_words) >= 2 and _PROMPT_SHORT_HEADER_RE.match(cleaned):
        return (prefix, suffix)
    return None


def _is_open_docstring_prose_block(
    raw_group_text: str,
    open_quote: str,
) -> Optional[Tuple[str, str]]:
    """
    Quando um bloco está no interior de uma docstring multi-parágrafo aberta (`\"\"\"` ou `'''`)
    dentro de uma caixa de código (colorida ou monocromática), valida se contém prosa natural
    traduzível — rejeitando doctests (`>>>`), fechamento isolado (`\"\"\"`) e código executável —
    e retorna `("", suffix_to_protect)` para manter qualquer fechamento `\"\"\"` travado em `<c>`.
    """
    raw = raw_group_text
    if not raw or not raw.strip():
        return None
    suffix = ""
    inner = raw
    m_close = re.match(rf"^(.+?)(\s*{re.escape(open_quote)}\s*)$", raw, flags=re.DOTALL)
    if m_close:
        inner = m_close.group(1)
        suffix = m_close.group(2)
    inner_stripped = inner.strip()
    if not inner_stripped or inner_stripped in ('"""', "'''"):
        return None
    lines = [ln for ln in inner_stripped.splitlines() if ln.strip()]
    if any(_DOCTEST_LINE_RE.match(ln) for ln in lines):
        return None
    cleaned = _strip_prompt_fstring_and_urls(inner_stripped)
    if (
        _HARD_PROMPT_CODE_RE.search(cleaned)
        or _PROMPT_PY_KEYWORD_LINE_RE.search(cleaned)
        or _PROMPT_ASSIGNMENT_LINE_RE.search(cleaned)
    ):
        return None
    probe_no_calls = _PROMPT_INLINE_CALL_RE.sub("tool", cleaned)
    if any(pat.search(ln) for ln in probe_no_calls.splitlines() for pat in CODE_SYNTAX_PATTERNS):
        return None
    probe_no_calls = re.sub(r"\[([^\[\]]{1,400})\]", r" \1 ", probe_no_calls)
    plain_words = [w for w in re.findall(r"[A-Za-z]{2,}", probe_no_calls) if w != "tool"]
    if len(plain_words) >= 3 and _is_natural_language_mono_prose(probe_no_calls):
        return ("", suffix)
    ws_alpha_words = [
        t for t in probe_no_calls.split()
        if re.search(r"[A-Za-z]{2,}", t) and "/" not in t and t.strip(".,;:!?()[]\"'") != "tool"
    ]
    if len(ws_alpha_words) >= 4:
        from .lang_detector import detect_residual_english

        if detect_residual_english(probe_no_calls, min_confidence=0.90, min_words=4) is not None:
            return ("", suffix)
    return None


def _match_dark_box_json_prose(group_text: str) -> Optional[Tuple[str, str]]:
    """
    Em caixas escuras de resposta JSON/dict de LLM, identifica campos/itens cujos VALORES são prosa
    em inglês traduzível (>= 3 palavras) e retorna `(prefix_to_protect, suffix_to_protect)` para
    envolver chaves, aspas e vírgulas em `<c>`, preservando 100% da sintaxe JSON/dict intacta.
    """
    raw = group_text.rstrip("\n")
    stripped = raw.strip()
    if not stripped or _DARK_JSON_STRUCT_ONLY_RE.match(stripped):
        return None
    # Rejeita JSON escapado aninhado (`\"market\": ...`) ou código executável
    if '\\"' in stripped or _PROMPT_PY_KEYWORD_LINE_RE.search(stripped):
        return None

    for pat, min_words in (
        (_DARK_DICT_CONTENT_RE, 4),
        (_DARK_JSON_KV_PROSE_RE, 3),
        (_DARK_JSON_KV_OPEN_PROSE_RE, 4),
        (_DARK_JSON_ARR_FULL_RE, 3),
        (_DARK_JSON_ARR_OPEN_RE, 4),
        (_DARK_JSON_ARR_CLOSE_RE, 3),
        (_DARK_DICT_CLOSE_RE, 3),
    ):
        m = pat.match(raw)
        if not m:
            continue
        if pat in (_DARK_JSON_ARR_OPEN_RE, _DARK_JSON_KV_OPEN_PROSE_RE):
            prefix, val, suffix = m.group(1), m.group(2), ""
        elif pat in (_DARK_JSON_ARR_CLOSE_RE, _DARK_DICT_CLOSE_RE):
            prefix, val, suffix = "", m.group(1), m.group(2)
        else:
            prefix, val, suffix = m.group(1), m.group(2), m.group(3)
        # Em itens de array, garante que não é um campo chave:valor não casado
        if pat in (_DARK_JSON_ARR_FULL_RE, _DARK_JSON_ARR_OPEN_RE, _DARK_JSON_ARR_CLOSE_RE) and ('":' in val or "':" in val):
            continue
        val_clean = val.replace("\\u2019", "'").replace("\\u2018", "'").replace("\\n", " ")
        words = re.findall(r"[A-Za-z]{2,}", val_clean)
        if len(words) < min_words:
            continue
        # Evita valores puramente técnicos/URLs/paths/identificadores
        if re.search(r"https?://|/[a-z0-9_\-]+/|_[a-z0-9]+", val_clean):
            continue
        return (prefix, suffix)
    return None


def _apply_boundary_delim_protection(
    rich_text: str,
    protected: Dict[str, str],
    prefix_raw: str,
    suffix_raw: str,
) -> Tuple[str, Dict[str, str]]:
    """Envolve deterministicamente prefixo/sufixo sintático (`"key": "`, `input_user_1 = \"\"\"`, `\",`) em `<c id="cN">` preservando indentação."""
    next_idx = 1
    while f"c{next_idx}" in protected:
        next_idx += 1

    out = rich_text
    if prefix_raw:
        # Preserva espaços iniciais reais com NBSP para manter a indentação exata no insert_htmlbox
        lead_spaces = len(prefix_raw) - len(prefix_raw.lstrip(" "))
        nbsp_prefix = "\u00a0" * lead_spaces
        core_prefix = prefix_raw.lstrip(" ")
        esc_prefix = html.escape(core_prefix)
        # Trata caso onde _build_rich_prose_payload já envolveu o prefixo (ou múltiplos spans coloridos dele)
        # em `<span style="color:#HEX">...</span>`, preservando 100% das cores de syntax highlighting.
        plain_out = re.sub(r"<[^>]+>", "", out)
        if plain_out.startswith(esc_prefix) or plain_out.lstrip().startswith(esc_prefix):
            cursor_str = out.lstrip()
            rem_prefix = esc_prefix
            wrapped_parts: List[str] = []
            consumed_ok = True
            while rem_prefix:
                m_lead_sp = re.match(r'^<span\s+style="color:(#[0-9a-fA-F]{6})">(.*?)</span>(.*)$', cursor_str, re.DOTALL)
                if m_lead_sp:
                    sp_col, sp_txt, after_sp = m_lead_sp.group(1), m_lead_sp.group(2), m_lead_sp.group(3)
                    if rem_prefix.startswith(sp_txt) and sp_txt:
                        cid = f"c{next_idx}"
                        next_idx += 1
                        protected[cid] = html.unescape(sp_txt)
                        wrapped_parts.append(f'<span style="color:{sp_col}"><c id="{cid}">{sp_txt}</c></span>')
                        rem_prefix = rem_prefix[len(sp_txt):]
                        cursor_str = after_sp
                    elif sp_txt.startswith(rem_prefix):
                        cid = f"c{next_idx}"
                        next_idx += 1
                        protected[cid] = html.unescape(rem_prefix)
                        wrapped_parts.append(
                            f'<span style="color:{sp_col}"><c id="{cid}">{rem_prefix}</c>{sp_txt[len(rem_prefix):]}</span>'
                        )
                        rem_prefix = ""
                        cursor_str = after_sp
                    else:
                        consumed_ok = False
                        break
                else:
                    next_tag_idx = cursor_str.find("<")
                    plain_chunk = cursor_str if next_tag_idx == -1 else cursor_str[:next_tag_idx]
                    after_chunk = "" if next_tag_idx == -1 else cursor_str[next_tag_idx:]
                    if not plain_chunk:
                        consumed_ok = False
                        break
                    if plain_chunk.startswith(rem_prefix):
                        cid = f"c{next_idx}"
                        next_idx += 1
                        protected[cid] = html.unescape(rem_prefix)
                        wrapped_parts.append(f'<c id="{cid}">{rem_prefix}</c>')
                        cursor_str = plain_chunk[len(rem_prefix):] + after_chunk
                        rem_prefix = ""
                    elif rem_prefix.startswith(plain_chunk):
                        cid = f"c{next_idx}"
                        next_idx += 1
                        protected[cid] = html.unescape(plain_chunk)
                        wrapped_parts.append(f'<c id="{cid}">{plain_chunk}</c>')
                        rem_prefix = rem_prefix[len(plain_chunk):]
                        cursor_str = after_chunk
                    else:
                        consumed_ok = False
                        break
            if consumed_ok and wrapped_parts:
                out = f"{nbsp_prefix}{''.join(wrapped_parts)}{cursor_str}"

    if suffix_raw:
        core_suffix = suffix_raw.rstrip()
        esc_suffix = html.escape(core_suffix)
        m_end_span = re.match(r'^(.*)(<span\s+style="color:(#[0-9a-fA-F]{6})">)(.*?)(</span>\s*)$', out, re.DOTALL)
        m_out_span = re.match(r'^(.*)(</span>)(\s*[^<]+?)\s*$', out, re.DOTALL)
        if m_end_span and (m_end_span.group(1) + m_end_span.group(4)).rstrip().endswith(esc_suffix):
            body_before = m_end_span.group(1)
            sp_col = m_end_span.group(3)
            sp_txt = m_end_span.group(4)
            rem_len = len(esc_suffix) - len(sp_txt)
            if rem_len >= 0 and body_before.endswith(esc_suffix[:rem_len]):
                c_end = f"c{next_idx}"
                next_idx += 1
                protected[c_end] = html.unescape(sp_txt)
                part_end = f'<span style="color:{sp_col}"><c id="{c_end}">{sp_txt}</c></span>'
                if rem_len > 0:
                    pre_esc = esc_suffix[:rem_len]
                    c_pre = f"c{next_idx}"
                    next_idx += 1
                    protected[c_pre] = html.unescape(pre_esc)
                    out = f'{body_before[:-rem_len]}<c id="{c_pre}">{pre_esc}</c>{part_end}'
                else:
                    out = f"{body_before}{part_end}"
            elif sp_txt.rstrip().endswith(esc_suffix):
                sp_trim = sp_txt.rstrip()[:-len(esc_suffix)]
                c_end = f"c{next_idx}"
                next_idx += 1
                protected[c_end] = html.unescape(esc_suffix)
                out = f'{body_before}<span style="color:{sp_col}">{sp_trim}<c id="{c_end}">{esc_suffix}</c></span>'
        elif out.rstrip().endswith(esc_suffix):
            trimmed = out.rstrip()[:-len(esc_suffix)]
            cid = f"c{next_idx}"
            next_idx += 1
            protected[cid] = core_suffix
            out = f'{trimmed}<c id="{cid}">{esc_suffix}</c>'
        elif m_out_span:
            body_in_span = m_out_span.group(1)
            tail_raw = m_out_span.group(3)
            tail_no_ws = tail_raw.strip()
            esc_no_ws = re.sub(r"\s+", "", esc_suffix)
            tail_comp = re.sub(r"\s+", "", tail_no_ws)
            if tail_comp and esc_no_ws.endswith(tail_comp) and len(esc_no_ws) > len(tail_comp):
                pre_comp = esc_no_ws[:-len(tail_comp)]
                if body_in_span.rstrip().endswith(pre_comp):
                    trimmed_in = body_in_span.rstrip()[:-len(pre_comp)]
                    c_pre = f"c{next_idx}"
                    next_idx += 1
                    protected[c_pre] = html.unescape(pre_comp)
                    c_tail = f"c{next_idx}"
                    next_idx += 1
                    protected[c_tail] = html.unescape(tail_no_ws)
                    lead_ws = " " if tail_raw[0].isspace() else ""
                    out = f'{trimmed_in}<c id="{c_pre}">{pre_comp}</c></span>{lead_ws}<c id="{c_tail}">{tail_no_ws}</c>'

    return out, protected


_DARK_DICT_SYNTAX_ESCAPED_RE = re.compile(
    r"(?:"
    r"(?:^\s*|\[?\{\s*)(?:(?:&#x27;|&quot;)[A-Za-z_][A-Za-z0-9_]{0,40}(?:&#x27;|&quot;)\s*:\s*(?:-?\d+(?:\.\d+)?|true|false|null)\s*,\s*)*"
    r"(?:&#x27;|&quot;)[A-Za-z_][A-Za-z0-9_]{0,40}(?:&#x27;|&quot;)\s*:\s*(?:&#x27;|&quot;)"
    r"|(?:&#x27;|&quot;)\s*,\s*(?:&#x27;|&quot;)[A-Za-z_][A-Za-z0-9_]{0,40}(?:&#x27;|&quot;)\s*:\s*(?:&#x27;|&quot;)"
    r"|(?:&#x27;|&quot;)?\s*\}\s*\]?\s*,?\s*$"
    r"|(?:&#x27;|&quot;)\s*,\s*$"
    r")"
)


def _is_dark_dict_prose_object(raw_group_text: str) -> bool:
    """Detecta objetos dict Python ou JSON compacto (ou continuação de dict na virada de página) em caixas escuras contendo valores em prosa traduzível (>= 4 palavras)."""
    stripped = raw_group_text.strip()
    if not (_DARK_DICT_OBJ_START_RE.match(stripped) or _DARK_PY_DICT_KEY_LINE_RE.match(stripped)):
        return False
    if '\\"' in stripped or _PROMPT_PY_KEYWORD_LINE_RE.search(stripped):
        return False
    # Remove chaves e pontuação estrutural para contar palavras reais de prosa nos valores
    vals_only = re.sub(r"""['"][A-Za-z_][A-Za-z0-9_]{0,40}['"]\s*:""", " ", stripped)
    words = re.findall(r"[A-Za-z]{2,}", vals_only)
    return len(words) >= 4


def _protect_dark_dict_syntax(
    rich_text: str,
    protected: Dict[str, str],
) -> Tuple[str, Dict[str, str]]:
    """Envolve chaves, aspas estruturais, números de metadado (`"score":7`) e chaves/colchetes de dicts em caixas escuras com `<c id="cN">`."""
    if not rich_text:
        return rich_text, protected
    next_idx = 1
    while f"c{next_idx}" in protected:
        next_idx += 1

    def _wrap_syn(m: re.Match) -> str:
        nonlocal next_idx
        tok = m.group(0)
        cid = f"c{next_idx}"
        next_idx += 1
        protected[cid] = html.unescape(tok)
        return f'<c id="{cid}">{tok}</c>'

    parts = re.split(r"(<c\s+[^>]*>.*?</c>|<m\s+[^>]*>.*?</m>|<[^>]+>)", rich_text, flags=re.DOTALL)
    out_parts: List[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out_parts.append(part)
        else:
            out_parts.append(_DARK_DICT_SYNTAX_ESCAPED_RE.sub(_wrap_syn, part))
    return "".join(out_parts), protected


def _is_colored_prompt_prose_block(
    all_spans: List[Dict[str, Any]],
    group_text: str,
    b_type: str,
) -> Tuple[bool, bool]:
    """
    Identifica blocos de instrução/prompt em linguagem natural pintados com cor cromática uniforme de string literal
    dentro de caixas de código, sem jamais destravar código executável, JSON ou literais de configuração.
    Retorna `(is_prompt_prose, needs_inline_code_protection)`.
    """
    if not _has_uniform_chromatic_string_color(all_spans):
        return (False, False)
    stripped = group_text.strip()
    if not stripped:
        return (False, False)
    cleaned = _strip_prompt_fstring_and_urls(stripped)
    has_fstring_or_url = cleaned != stripped
    if (
        _HARD_PROMPT_CODE_RE.search(cleaned)
        or _PROMPT_PY_KEYWORD_LINE_RE.search(cleaned)
        or _PROMPT_ASSIGNMENT_LINE_RE.search(cleaned)
        or _is_pure_quoted_code_literal(cleaned)
    ):
        return (False, False)
    probe_clean = _PROMPT_INLINE_CALL_RE.sub("tool", cleaned)
    if any(pat.search(ln) for ln in probe_clean.splitlines() for pat in CODE_SYNTAX_PATTERNS):
        return (False, False)

    gt_words = [w for w in re.findall(r"[A-Za-z]{2,}", cleaned) if w not in ("FVAR", "FURL")]
    # Cabeçalhos curtos de seção dentro de prompts coloridos (ex.: 'Tasks:', 'Rules:', 'EXECUTIVE SUMMARY', 'What Worked: {var}')
    if len(gt_words) >= 1 and (_PROMPT_SHORT_HEADER_RE.match(cleaned) or _PROMPT_FSTRING_FIELD_RE.match(cleaned)):
        return (True, has_fstring_or_url)
    if (
        "\n" not in cleaned
        and re.fullmatch(r"[A-Z][A-Z0-9 &/\-]{3,48}", cleaned)
        and any(len(w) >= 4 for w in gt_words)
    ):
        return (True, has_fstring_or_url)
    if b_type in ("PROSE", "DIAGRAM_LABEL"):
        if len(gt_words) >= 2:
            return (True, has_fstring_or_url)
        if len(gt_words) >= 1 and _PROMPT_LIST_START_RE.match(cleaned):
            return (True, has_fstring_or_url)
        return (False, False)

    if b_type == "CODE_BLOCK":
        # Normaliza convenções de templates de prompt em strings verdes (`[2-3 sentences: ...]`,
        # `<title>`, `>2.0`, `<1.0`, `|`, `->`, ` / `) mantendo código executável/JSON 100% travado.
        probe_no_calls = _PROMPT_INLINE_CALL_RE.sub("tool", cleaned)
        probe_no_calls = re.sub(r"<[A-Za-z_][A-Za-z0-9_\-]{0,30}>", "slot", probe_no_calls)
        probe_no_calls = re.sub(r"\[([^\[\]]{1,400})\]", r" \1 ", probe_no_calls)
        probe_no_calls = re.sub(r"[<>]=?\s*\d+(?:\.\d+)?", " 1 ", probe_no_calls)
        probe_no_calls = re.sub(r"\s*(?:\||->|=>)\s*", " ", probe_no_calls)
        probe_no_calls = re.sub(r"\s+/\s+", " ", probe_no_calls)
        probe_no_calls = re.sub(r"\$\s*", "", probe_no_calls)
        plain_words = [
            w for w in re.findall(r"[A-Za-z]{2,}", probe_no_calls) if w not in ("tool", "slot", "FVAR", "FURL")
        ]
        if len(plain_words) >= 3 and _is_natural_language_mono_prose(probe_no_calls):
            return (True, True)
        ws_alpha_words = [
            t
            for t in probe_no_calls.split()
            if re.search(r"[A-Za-z]{2,}", t)
            and "/" not in t
            and t.strip(".,;:!?()[]\"'") not in ("tool", "slot", "FVAR", "FURL")
        ]
        if len(ws_alpha_words) >= 4:
            from .lang_detector import detect_residual_english

            if detect_residual_english(probe_no_calls, min_confidence=0.92, min_words=4) is not None:
                return (True, True)
    return (False, False)


_DARK_SHELL_CMD_RE = re.compile(
    r"^\s*(?:\$\s*)?(?:pip3?|uv|poetry|conda|python3?|node|npm|npx|yarn|pnpm|git|docker|kubectl|curl|wget|brew|apt(?:-get)?|chmod|mkdir|cd|ls|export|uvicorn|streamlit|pytest|bash|sh|make|cargo|go)\s+",
    re.IGNORECASE,
)
_DARK_TELEMETRY_OR_TRACE_RE = re.compile(
    r"(?m)(?:"
    r"^\s*\[\s*\]\s+(?:agent|tool|llm|span|step)\b"
    r"|^\s*(?:ticker|symbol)\s+verdict\b"
    r"|^\s*[A-Z]{2,5}\s+[A-Z_]{4,}\s+\d+"
    r"|^\s*Traceback\s+\(most recent call last\)"
    r"|^\s*File\s+\"[^\"]+\",\s+line\s+\d+"
    r"|^\s*[A-Za-z]+Error:\s+"
    r")"
)


def _is_dark_box_lingua_prose(raw_group_text: str) -> bool:
    """
    Rede de segurança estatística (`lingua-language-detector`) para blocos dentro de caixas escuras
    classificados como `CODE_BLOCK` por heurística rígida (ex.: nomes CamelCase como `ProfitabilityAgent`,
    árvores `└─`, colchetes `[~250 words ...]`, tokens `ACTION=BUY;`).
    Rejeita rigorosamente comandos shell, código executável, stack traces, JSON/dicts puros e telemetria.
    """
    stripped = raw_group_text.strip()
    if not stripped or _DARK_JSON_STRUCT_ONLY_RE.match(stripped):
        return False
    if (
        _DARK_JSON_KEY_LINE_RE.match(stripped)
        or _DARK_DICT_OBJ_START_RE.match(stripped)
        or '\\"' in stripped
        or _DARK_SHELL_CMD_RE.match(stripped)
        or _DARK_TELEMETRY_OR_TRACE_RE.search(stripped)
        or _PROMPT_PY_KEYWORD_LINE_RE.search(stripped)
        or _PROMPT_ASSIGNMENT_LINE_RE.match(stripped)
        or _PROMPT_ASSIGNMENT_SPACED_RE.search(stripped)
    ):
        return False
    from .lang_detector import detect_residual_english

    if "\n" not in stripped and re.fullmatch(r"[A-Z][A-Z0-9 &/\-]{6,55}", stripped):
        caps_words = re.findall(r"[A-Z]{3,}", stripped)
        if len(caps_words) >= 2 and detect_residual_english(stripped.title(), min_confidence=0.85, min_words=2) is not None:
            return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines or all(_DARK_CONSOLE_LOG_LINE_RE.search(ln) for ln in lines):
        return False
    if any(pat.search(ln) for ln in lines for pat in CODE_SYNTAX_PATTERNS):
        return False
    # Rejeita literais JSON/Python puros (`{"a": 1}`, `['x', 'y']`) ou resumos com dict de telemetria (`{'FAIRLY_VALUED': 5}`)
    if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]", "},", "],")) and re.search(r"""['"][A-Za-z0-9_]+['"]\s*:""", stripped):
        return False
    if re.search(r"""\{['"][A-Z0-9_]{2,}['"]\s*:\s*\d+\}""", stripped):
        return False

    probe = _PROMPT_INLINE_CALL_RE.sub(" ", stripped)
    probe = re.sub(r"[└├│─═]+", " ", probe)
    probe = re.sub(r"[\[\]<>|]", " ", probe)
    probe = re.sub(r"\s+", " ", probe).strip()
    ws_alpha_words = [
        t
        for t in probe.split()
        if re.search(r"[A-Za-z]{2,}", t) and "/" not in t
    ]
    if len(ws_alpha_words) < 4:
        return False
    return detect_residual_english(probe, min_confidence=0.92, min_words=4) is not None


_MULTI_SPAN_FSTRING_HTML_RE = re.compile(
    r'(<span\s+style="color:(#[0-9a-fA-F]{6})">\s*(?=\{))'
    r"(\{(?:<span\b[^>]*>|</span>|&#x27;|&quot;|&amp;|[^{}<>\n]){1,180}\})"
    r"(\s*</span>)"
    r"|(\{(?:<span\b[^>]*>|</span>|&#x27;|&quot;|&amp;|[^{}<>\n]){1,180}\})"
)


def _protect_prompt_inline_code_tokens(
    rich_text: str,
    protected: Dict[str, str],
) -> Tuple[str, Dict[str, str]]:
    """Protege expressões `{...}` de f-strings (mesmo multi-span) e chamadas snake_case/CamelCase inline em prompts via `<c id="cN">`."""
    if not rich_text:
        return rich_text, protected
    next_idx = 1
    while f"c{next_idx}" in protected:
        next_idx += 1

    def _coalesce_fstring(m: re.Match) -> str:
        nonlocal next_idx
        whole = m.group(0)
        if "<c " in whole or "<m " in whole:
            return whole
        if whole.count("<span") != whole.count("</span>"):
            return whole
        var_col = m.group(2)
        brace_html = m.group(3) if m.group(3) is not None else m.group(5)
        if not brace_html:
            return whole
        plain_expr = html.unescape(re.sub(r"<[^>]+>", "", brace_html))
        if not _FSTRING_VAR_RE.fullmatch(plain_expr):
            return whole
        cid = f"c{next_idx}"
        next_idx += 1
        protected[cid] = plain_expr
        esc_expr = html.escape(plain_expr)
        if var_col:
            return f'<span style="color:{var_col}"><c id="{cid}">{esc_expr}</c></span>'
        return f'<c id="{cid}">{esc_expr}</c>'

    coalesced = _MULTI_SPAN_FSTRING_HTML_RE.sub(_coalesce_fstring, rich_text) if "{" in rich_text else rich_text
    parts = re.split(r"(<c\s+[^>]*>.*?</c>|<m\s+[^>]*>.*?</m>|<[^>]+>)", coalesced, flags=re.DOTALL)
    out_parts: List[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out_parts.append(part)
            continue

        def _wrap(m: re.Match) -> str:
            nonlocal next_idx
            tok = m.group(0)
            if tok.startswith("_") or tok.endswith("_"):
                return tok
            trail = ""
            if tok.startswith(("http://", "https://")):
                while tok and tok[-1] in ".,;:!?":
                    trail = tok[-1] + trail
                    tok = tok[:-1]
            cid = f"c{next_idx}"
            next_idx += 1
            protected[cid] = html.unescape(tok)
            return f'<c id="{cid}">{tok}</c>{trail}'

        out_parts.append(_PROMPT_INLINE_CALL_RE.sub(_wrap, part))
    return "".join(out_parts), protected


def _extract_scanned_page_ocr_blocks(
    page: pymupdf.Page,
    page_num: int,
    tm_cache: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Fallback automático para páginas escaneadas somente-imagem (sem camada vetorial):
    detecta páginas dominadas por 1 única imagem raster de página inteira sobre papel claro,
    extrai regiões de prosa via RapidOCR/Tesseract e converte-as em blocos vetoriais traduzíveis
    (`is_scanned_ocr_block=True`). Preserva capas gráficas e ilustrações artísticas.
    """
    if page.parent is None:
        return []
    if len(page.get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS).strip()) >= 10:
        return []
    imgs = page.get_images(full=True)
    if len(imgs) != 1:
        return []
    xref = imgs[0][0]
    rects = page.get_image_rects(xref)
    if not rects:
        return []
    ir = rects[0]
    pw = float(page.rect.width)
    ph = float(page.rect.height)
    if ir.is_empty or pw <= 0 or ph <= 0:
        return []
    if ir.width < pw * 0.80 or ir.height < ph * 0.80 or (ir.width * ir.height) / (pw * ph) < 0.75:
        return []

    try:
        pix = pymupdf.Pixmap(page.parent, xref)
        if pix.colorspace is None or pix.colorspace.name not in ("DeviceRGB", "DeviceGray") or (pix.n - pix.alpha) > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
    except Exception:
        return []

    import numpy as np
    from PIL import Image
    from .image_pipeline import _detect_text_regions_ocr

    mode = "RGB" if pix.n == 3 else "L"
    pil_img = Image.frombytes(mode, [pix.width, pix.height], pix.samples).convert("RGB")
    arr = np.asarray(pil_img)
    if arr.size == 0:
        return []
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    paper_light_frac = float((gray >= 215.0).mean())
    if page_num == 1 and len(page.parent) > 1 and paper_light_frac < 0.85:
        return []
    if paper_light_frac < 0.70:
        return []

    raw_regs = _detect_text_regions_ocr(pil_img, is_cover=False)
    valid_regs = [
        r for r in raw_regs
        if not r.get("skip_region")
        and int(r.get("rotation", 0) or 0) == 0
        and abs(float(r.get("angle_deg", 0.0) or 0.0)) <= 8.0
        and (r.get("source_text") or "").strip()
    ]
    if not valid_regs:
        return []

    total_words = sum(
        len(re.findall(r"[A-Za-z]{2,}", re.sub(r"<[^>]+>", " ", str(r["source_text"]))))
        for r in valid_regs
    )
    if total_words < 6:
        return []
    bg_stds = sorted(float(r.get("bg_std", 0.0)) for r in valid_regs)
    if bg_stds[len(bg_stds) // 2] >= 18.0:
        return []

    sx = ir.width / float(max(1, pil_img.width))
    sy = ir.height / float(max(1, pil_img.height))
    cands: List[Dict[str, Any]] = []
    for r in valid_regs:
        rx1, ry1, rx2, ry2 = [float(v) for v in r["bbox"][:4]]
        bx0 = ir.x0 + rx1 * sx
        by0 = ir.y0 + ry1 * sy
        bx1 = ir.x0 + rx2 * sx
        by1 = ir.y0 + ry2 * sy
        lcnt = max(1, int(r.get("line_count", 1) or 1))
        lh_pt = max(6.0, (by1 - by0) / float(lcnt))
        raw_src = re.sub(r"</?span\b[^>]*>", "", str(r.get("source_text") or "")).strip()
        raw_src = re.sub(r"\s+", " ", raw_src).strip()
        if not raw_src:
            continue
        cands.append({
            "bx0": bx0,
            "by0": by0,
            "bx1": bx1,
            "by1": by1,
            "line_count": lcnt,
            "lh_pt": lh_pt,
            "text": raw_src,
            "bold": bool(r.get("bold", False)),
            "font_category": str(r.get("font_category") or "sans"),
            "align": str(r.get("align") or "left"),
            "bg_color": str(r.get("bg_color") or "#ffffff"),
            "fg_color": str(r.get("fg_color") or "#141414"),
        })

    if not cands:
        return []
    cands.sort(key=lambda c: (c["by0"], c["bx0"]))

    merged: List[Dict[str, Any]] = [cands[0]]
    for cur in cands[1:]:
        prev = merged[-1]
        lh_p = prev["lh_pt"]
        lh_c = cur["lh_pt"]
        same_col = abs(prev["bx0"] - cur["bx0"]) <= 12.0
        compat_h = 0.75 <= (lh_c / max(1.0, lh_p)) <= 1.25
        v_gap = cur["by0"] - prev["by1"]
        prev_plain = re.sub(r"<[^>]+>", "", prev["text"]).strip()
        prev_is_heading = prev["bold"] or lh_p >= 14.5
        prev_short_terminal = len(prev_plain) <= 70 and prev_plain.endswith((".", "!", "?", ":"))
        if (
            same_col
            and compat_h
            and -2.0 <= v_gap <= lh_p * 0.85
            and prev["bold"] == cur["bold"]
            and not prev_is_heading
            and not prev_short_terminal
        ):
            prev["bx0"] = min(prev["bx0"], cur["bx0"])
            prev["by1"] = max(prev["by1"], cur["by1"])
            prev["bx1"] = max(prev["bx1"], cur["bx1"])
            prev["line_count"] += cur["line_count"]
            prev["lh_pt"] = (prev["by1"] - prev["by0"]) / float(max(1, prev["line_count"]))
            prev["text"] = f"{prev['text']} {cur['text']}".strip()
        else:
            merged.append(cur)

    out_blocks: List[Dict[str, Any]] = []
    for seq, m in enumerate(merged, start=1):
        norm_src = normalize_extracted_pdf_ligatures(m["text"])
        rich_text, protected = auto_protect_inline_math_tokens(norm_src, {})
        rich_text, protected = auto_protect_inline_technical_tokens(rich_text, protected)
        plain_source = re.sub(r"<[^>]+>", "", rich_text).strip()
        if not plain_source:
            continue
        fsize = round(max(7.5, min(28.0, m["lh_pt"] * 0.78)), 2)
        b_type = "HEADING" if (fsize >= 14.0 or m["bold"]) and m["line_count"] <= 2 else "PROSE"
        tm_hit = tm_cache.get(rich_text) or tm_cache.get(plain_source)
        bbox_r = [round(m["bx0"], 2), round(m["by0"], 2), round(m["bx1"], 2), round(m["by1"], 2)]
        out_blocks.append({
            "id": f"p{page_num:03d}_b{seq:03d}",
            "page": page_num,
            "type": b_type,
            "source_text": rich_text,
            "translated_text": tm_hit,
            "orig_line_count": m["line_count"],
            "source_char_count": len(plain_source),
            "target_char_budget": int(round(len(plain_source) * TARGET_EXPANSION_BUDGET_RATIO)),
            "bbox": bbox_r,
            "redact_bbox": list(bbox_r),
            "font_category": "serif" if m["font_category"] == "serif" else ("mono" if m["font_category"] == "mono" else "sans"),
            "orig_font_name": "ScannedOCR",
            "font_size": fsize,
            "bold": m["bold"],
            "italic": False,
            "color": m["fg_color"],
            "align": m["align"] if m["align"] in ("left", "center", "right") else "left",
            "line_height": 1.20,
            "first_line_indent": 0.0,
            "dir": [1.0, 0.0],
            "origin": [round(m["bx0"], 2), round(m["by1"], 2)],
            "protected_tokens": protected,
            "is_scanned_ocr_block": True,
            "scanned_bg_color": m["bg_color"],
        })
    return out_blocks


def _extract_single_page_blocks(
    page: pymupdf.Page,
    page_num: int,
    tm_cache: Dict[str, str],
    skipped_stats: Dict[str, int],
    vision_model_path: Optional[Path] = None,
    locked_math_zones_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extrai, classifica e normaliza todos os blocos traduzíveis de uma única página do PDF."""
    vector_regions = _get_vector_diagram_regions(page)
    vector_bullets = _get_vector_bullets(page)
    table_regions = extract_page_table_regions(page)
    vision_zones = (
        detect_page_layout_zones(page, model_path=vision_model_path)
        if (vision_model_path is not None and page_needs_vision_layout(page))
        else []
    )
    # Ignora âncoras invisíveis de navegadores/plataformas (ex.: Manning LiveBook `?potentialInternalRefId=...`
    # ou âncoras estreitas `?refid=...` coladas à borda de títulos) sem descartar links reais largos.
    link_rects: List[pymupdf.Rect] = []
    for lnk in page.get_links():
        if not lnk.get("from") or not lnk.get("uri"):
            continue
        uri_str = str(lnk.get("uri") or "")
        lr = pymupdf.Rect(lnk["from"])
        if lr.width < 8.0 or lr.height < 3.0:
            continue
        if "potentialInternalRefId=" in uri_str or ("?refid=" in uri_str and lr.width < 20.0):
            continue
        link_rects.append(lr)
    text_dict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
    if page.parent is not None:
        repair_unpaired_surrogate_math_spans(page.parent, page, text_dict)
    _promote_contrasting_medium_fonts_to_bold(text_dict)

    # Coleta divisórias verticais altas (ex: barra vermelha '|' em aberturas de capítulo da Manning)
    # para impedir que o título à esquerda e o número gigante do capítulo à direita sejam fundidos na mesma linha.
    page_drawings = page.get_drawings()
    vertical_dividers = [
        pymupdf.Rect(dr["rect"])
        for dr in page_drawings
        if dr.get("rect")
        and (dr["rect"][2] - dr["rect"][0]) <= 3.0
        and (dr["rect"][3] - dr["rect"][1]) >= 20.0
    ]
    horizontal_rules = [
        (float(dr["rect"][0]), float(dr["rect"][2]), (float(dr["rect"][1]) + float(dr["rect"][3])) * 0.5)
        for dr in page_drawings
        if dr.get("rect")
        and (dr["rect"][3] - dr["rect"][1]) <= 2.5
        and (dr["rect"][2] - dr["rect"][0]) >= 20.0
    ]

    page_raw_lines: List[Dict[str, Any]] = []
    for raw_b in text_dict.get("blocks", []):
        if raw_b.get("type") != 0:
            continue
        for r_ln in raw_b.get("lines", []):
            # Ignora spans invisíveis (ex.: âncoras idx_<hex> da Packt com alpha=0 ou size < 1pt)
            # e números decorativos gigantes de abertura de capítulo (size >= 70pt, dígitos puros)
            # que nunca devem ser traduzidos nem fundidos com bullets/prosa adjacente.
            r_ln["spans"] = [
                sp for sp in r_ln.get("spans", [])
                if int(sp.get("alpha", 255)) > 0
                and float(sp.get("size", 10.0)) >= 1.0
                and not (
                    float(sp.get("size", 10.0)) >= 70.0
                    and re.fullmatch(r"\d{1,3}", (sp.get("text") or "").strip())
                )
            ]
            for r_sp in r_ln["spans"]:
                if r_sp.get("text"):
                    r_sp["text"] = decode_math_font_text(
                        r_sp.get("font", ""),
                        normalize_extracted_pdf_ligatures(r_sp["text"]),
                    )
            # Remove espaços em branco iniciais/finais (ex: '\u2003', ' ', '\t') do bbox da linha
            # para evitar deslocar x0 para a esquerda sobre logos/margens (ex: página de copyright Manning).
            non_ws_spans = [
                sp for sp in r_ln["spans"]
                if (sp.get("text") or "").strip() and sp.get("bbox")
            ]
            if not non_ws_spans:
                continue
            # Se a linha cruza uma divisória vertical (ex: título | 1 gigante) ou tem salto de fonte >=2x
            # para um número/letra de capítulo isolado à direita, divide em 2 linhas independentes!
            split_done = False
            if len(non_ws_spans) >= 2:
                lx0 = min(float(sp["bbox"][0]) for sp in non_ws_spans)
                ly0 = min(float(sp["bbox"][1]) for sp in non_ws_spans)
                lx1 = max(float(sp["bbox"][2]) for sp in non_ws_spans)
                ly1 = max(float(sp["bbox"][3]) for sp in non_ws_spans)
                split_x = None
                for vd in vertical_dividers:
                    if lx0 + 4.0 < vd.x0 < lx1 - 4.0 and min(ly1, vd.y1) - max(ly0, vd.y0) >= 8.0:
                        split_x = vd.x0
                        break
                if split_x is not None:
                    # Só divide se nenhum span único atravessar a barra com folga relevante nos dois lados;
                    # particiona de forma mutuamente exclusiva pelo ponto médio X (sem duplicar nem descartar spans).
                    straddling = any(
                        float(sp["bbox"][0]) < split_x - 4.0 and float(sp["bbox"][2]) > split_x + 4.0
                        for sp in non_ws_spans
                    )
                    if not straddling:
                        left_sp = [
                            sp for sp in non_ws_spans
                            if ((float(sp["bbox"][0]) + float(sp["bbox"][2])) / 2.0) < split_x
                        ]
                        right_sp = [
                            sp for sp in non_ws_spans
                            if ((float(sp["bbox"][0]) + float(sp["bbox"][2])) / 2.0) >= split_x
                        ]
                    else:
                        left_sp, right_sp = [], []
                    if left_sp and right_sp:
                        for sub_spans in (left_sp, right_sp):
                            sub_ln = dict(r_ln)
                            sub_ln["spans"] = sub_spans
                            sub_ln["bbox"] = (
                                min(float(sp["bbox"][0]) for sp in sub_spans),
                                min(float(sp["bbox"][1]) for sp in sub_spans),
                                max(float(sp["bbox"][2]) for sp in sub_spans),
                                max(float(sp["bbox"][3]) for sp in sub_spans),
                            )
                            _normalize_broken_smallcaps_line(sub_ln)
                            page_raw_lines.append(sub_ln)
                        split_done = True
            if split_done:
                continue
            if non_ws_spans:
                r_ln["bbox"] = (
                    min(float(sp["bbox"][0]) for sp in non_ws_spans),
                    min(float(sp["bbox"][1]) for sp in non_ws_spans),
                    max(float(sp["bbox"][2]) for sp in non_ws_spans),
                    max(float(sp["bbox"][3]) for sp in non_ws_spans),
                )
            _normalize_broken_smallcaps_line(r_ln)
            page_raw_lines.append(r_ln)

    merged_page_lines = _merge_collinear_lines(page_raw_lines, table_regions=table_regions)
    page_left_margin = min((ln["bbox"][0] for ln in merged_page_lines), default=72.0)
    body_sizes = [
        round(float(sp.get("size", 10.0)), 1)
        for ln in merged_page_lines
        if len("".join(s.get("text", "") for s in ln.get("spans", []))) >= 25
        for sp in ln.get("spans", [])
        if sp.get("text", "").strip()
    ]
    page_body_fsize = Counter(body_sizes).most_common(1)[0][0] if body_sizes else 10.0
    logical_groups = _segment_block_into_logical_paragraphs(
        {"lines": merged_page_lines},
        vector_bullets=vector_bullets,
        all_page_lines=merged_page_lines,
        table_regions=table_regions,
        horizontal_rules=horizontal_rules,
    )

    # Detecta caixas de fundo neutro claro de listagens de código (ex.: Packt/O'Reilly/Manning)
    # para impedir que parágrafos de strings multi-linha (ex.: `VALUATION_INSTRUCTIONS = """..."""`)
    # separados por linha em branco dentro do mesmo bloco de código sejam traduzidos pela metade como PROSE.
    _code_bg_boxes: List[pymupdf.Rect] = []
    _dark_bg_boxes: List[pymupdf.Rect] = []
    _page_h = float(page.rect.height) or 1.0
    for _dr in page.get_drawings():
        _r = _dr.get("rect")
        _fill = _dr.get("fill")
        if (
            _r
            and _fill
            and len(_fill) == 3
            and _r.width >= 150.0
            and 16.0 <= _r.height < _page_h * 0.92
        ):
            _mn, _mx = min(_fill), max(_fill)
            if _r.width >= 180.0 and _r.height >= 16.0 and (_mx - _mn) <= 0.06 and 0.85 <= _mn <= 0.995:
                _code_bg_boxes.append(pymupdf.Rect(_r))
            elif _mx <= 0.35 and _r.height >= 20.0:
                _dark_bg_boxes.append(pymupdf.Rect(_r))

    logical_groups = _split_code_box_prompt_groups(logical_groups, _code_bg_boxes)
    logical_groups = _split_dark_box_react_groups(logical_groups, _dark_bg_boxes)
    logical_groups = _split_dark_box_console_groups(logical_groups, _dark_bg_boxes)
    logical_groups = _split_dark_box_json_groups(logical_groups, _dark_bg_boxes)

    # Pré-classificação leve para identificar quais caixas de fundo cinza abrigam código-fonte real (`CODE_BLOCK`)
    _pre_classified: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, pymupdf.Rect, bool, str]] = []
    _boxes_with_code: set[int] = set()
    for group in logical_groups:
        all_spans = [sp for ln in group for sp in ln.get("spans", [])]
        group_text = "\n".join(ln["text"] for ln in group).strip()
        if not group_text:
            continue
        x0 = min(ln["bbox"][0] for ln in group)
        y0 = min(ln["bbox"][1] for ln in group)
        x1 = max(ln["bbox"][2] for ln in group)
        y1 = max(ln["bbox"][3] for ln in group)
        group_rect = pymupdf.Rect(x0, y0, x1, y1)
        in_diagram = _rect_intersects_any(group_rect, vector_regions)
        b_type = classify_block(all_spans, group_text, in_vector_drawing_region=in_diagram)
        if b_type == "CODE_BLOCK" and _code_bg_boxes:
            for _bi, _cbox in enumerate(_code_bg_boxes):
                if _cbox.intersects(group_rect):
                    _boxes_with_code.add(_bi)
        _pre_classified.append((group, all_spans, group_text, group_rect, in_diagram, b_type))

    page_blocks: List[Dict[str, Any]] = []
    seq = 1
    # Estado por caixa de código: None | ("doc", quote) | ("locked", quote)
    # Rastrear também strings atribuídas monocromáticas ("locked") impede inversão de paridade no fechamento `"""`.
    _open_triple_state: Dict[int, Optional[Tuple[str, str]]] = {}
    for group, all_spans, group_text, group_rect, in_diagram, b_type in _pre_classified:
        x0, y0, x1, y1 = group_rect.x0, group_rect.y0, group_rect.x1, group_rect.y1
        _is_colored_prompt = False
        _protect_prompt_calls = False
        _protect_dark_dict = False
        _boundary_delims: Optional[Tuple[str, str]] = None
        raw_group_text = "\n".join(ln["text"] for ln in group)
        # Se um bloco predominantemente monoespaçado está dentro de uma caixa de código:
        # - Caixas com CODE_BLOCK mantêm linhas não-cromáticas travadas como CODE_BLOCK;
        # - Linhas puramente em linguagem natural de prompts/instruções de agente em cor cromática uniforme
        #   de string literal (ex.: verde #50a14f dentro de `"""..."""`), incluindo f-strings `{var}`,
        #   URLs inline e linhas de fronteira `"""` com prosa, são promovidas a PROSE com proteção `<c>`.
        # - Docstrings Python multi-parágrafo (`"""..."""` / `'''...'''`), mesmo em livros monocromáticos,
        #   têm o estado de abertura/fechamento rastreado por caixa de código para traduzir todos os parágrafos internos.
        if b_type in ("PROSE", "DIAGRAM_LABEL", "CODE_BLOCK") and _code_bg_boxes:
            _matching_cboxes = [_bi for _bi, _cbox in enumerate(_code_bg_boxes) if _cbox.intersects(group_rect)]
            if _matching_cboxes:
                _cbox_idx = _matching_cboxes[0]
                _cur_triple = _open_triple_state.get(_cbox_idx)
                _active_doc_q = _cur_triple[1] if (_cur_triple and _cur_triple[0] == "doc") else None
                _tot_c = sum(len((s.get("text") or "").strip()) for s in all_spans) or 1
                _mon_c = sum(
                    len((s.get("text") or "").strip())
                    for s in all_spans
                    if detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono"
                )
                if (_mon_c / _tot_c) >= 0.65:
                    _ok_prompt, _needs_call_prot = _is_colored_prompt_prose_block(all_spans, group_text, b_type)
                    if _ok_prompt:
                        b_type = "PROSE"
                        _is_colored_prompt = True
                        _protect_prompt_calls = _needs_call_prot
                    else:
                        _allow_mono_doc = bool(_cur_triple is None and _STANDALONE_DOCSTRING_OPEN_RE.match(raw_group_text))
                        _tq_delims = _match_triple_quote_boundary_prompt(
                            all_spans, raw_group_text, allow_monochrome=_allow_mono_doc
                        )
                        if _tq_delims is None and _cur_triple is None:
                            _tq_delims = _match_quoted_arg_prompt_line(all_spans, raw_group_text)
                        _has_code_box_signal = (
                            any(_bi in _boxes_with_code for _bi in _matching_cboxes)
                            or bool(_HARD_PROMPT_CODE_RE.search(raw_group_text))
                            or bool(_PROMPT_PY_KEYWORD_LINE_RE.search(raw_group_text))
                            or bool(_PROMPT_ASSIGNMENT_LINE_RE.search(raw_group_text))
                            or raw_group_text.lstrip().startswith((")", "]", "}"))
                        )
                        if _tq_delims is not None:
                            b_type = "PROSE"
                            _is_colored_prompt = True
                            _protect_prompt_calls = True
                            _boundary_delims = _tq_delims
                        elif _active_doc_q is not None:
                            _doc_delims = _is_open_docstring_prose_block(raw_group_text, _active_doc_q)
                            if _doc_delims is not None:
                                b_type = "PROSE"
                                _is_colored_prompt = True
                                _protect_prompt_calls = True
                                if _doc_delims[0] or _doc_delims[1]:
                                    _boundary_delims = _doc_delims
                            elif b_type in ("PROSE", "DIAGRAM_LABEL") and _has_code_box_signal:
                                b_type = "CODE_BLOCK"
                        elif b_type in ("PROSE", "DIAGRAM_LABEL") and _has_code_box_signal:
                            b_type = "CODE_BLOCK"
                # Atualiza estado de abertura/fechamento de aspas triplas (`"""` / `'''`) na caixa:
                # - Docstring isolada ou string colorida abre ("doc", q);
                # - Atribuição monocromática (`VAR = """`) abre ("locked", q) para fechar corretamente no `"""` final.
                if _cur_triple is None:
                    _opened_q: Optional[str] = None
                    if raw_group_text.count('"""') % 2 == 1:
                        _opened_q = '"""'
                    elif raw_group_text.count("'''") % 2 == 1:
                        _opened_q = "'''"
                    if _opened_q is not None:
                        _opens_standalone_doc = any(
                            _STANDALONE_DOCSTRING_OPEN_RE.match(ln.get("text") or "")
                            or (ln.get("text") or "").strip() in ('"""', "'''")
                            for ln in group
                        )
                        _opens_colored_doc = _is_colored_prompt or _has_uniform_chromatic_string_color(all_spans)
                        _open_triple_state[_cbox_idx] = (
                            "doc" if (_opens_standalone_doc or _opens_colored_doc) else "locked",
                            _opened_q,
                        )
                else:
                    if raw_group_text.count(_cur_triple[1]) % 2 == 1:
                        _open_triple_state[_cbox_idx] = None

        # Em caixas escuras de saída JSON/dict de LLM, extrai valores em prosa protegendo chaves/aspas em `<c>`
        # e trava campos JSON curtos/numéricos (`"company": "Apple",`) para jamais traduzir chaves ou literais de código.
        if b_type in ("CODE_BLOCK", "PROSE", "DIAGRAM_LABEL") and _dark_bg_boxes:
            if any(_db.intersects(group_rect) for _db in _dark_bg_boxes):
                _is_json_shape = (
                    bool(_DARK_JSON_KEY_LINE_RE.match(raw_group_text))
                    or bool(_DARK_PY_DICT_KEY_LINE_RE.match(raw_group_text))
                    or bool(_DARK_DICT_CONTENT_RE.match(raw_group_text))
                    or bool(_DARK_DICT_OBJ_START_RE.match(raw_group_text))
                    or raw_group_text.lstrip().startswith('"')
                    or raw_group_text.rstrip().endswith(('",', '"', '"}', '"},', '"}]', "'}", "'},", "'}]"))
                )
                if _is_json_shape:
                    _json_delims = _match_dark_box_json_prose(raw_group_text)
                    if _json_delims is not None:
                        b_type = "PROSE"
                        _is_colored_prompt = True
                        _boundary_delims = _json_delims
                    elif _is_dark_dict_prose_object(raw_group_text):
                        b_type = "PROSE"
                        _is_colored_prompt = True
                        _protect_dark_dict = True
                    elif _DARK_JSON_KEY_LINE_RE.match(raw_group_text) or _DARK_PY_DICT_KEY_LINE_RE.match(raw_group_text):
                        b_type = "CODE_BLOCK"
                elif (
                    b_type == "CODE_BLOCK"
                    and len(group) == 1
                    and _DARK_KV_TABLE_ROW_RE.match(raw_group_text)
                    and not _DARK_TELEMETRY_OR_TRACE_RE.search(raw_group_text)
                    and not _DARK_SHELL_CMD_RE.match(raw_group_text)
                ):
                    b_type = "PROSE"
                    _is_colored_prompt = True
                    _protect_prompt_calls = True
                elif b_type == "CODE_BLOCK" and _is_dark_box_lingua_prose(raw_group_text):
                    b_type = "PROSE"
                    _is_colored_prompt = True
                    _protect_prompt_calls = True
        if (
            b_type == "PROSE"
            and vision_zones
            and len(group_text) <= 220
            and len(re.findall(r"\b[A-Za-z]{4,}\b", group_text)) < 8
            and is_rect_in_vision_formula(group_rect, vision_zones)
        ):
            b_type = "MATH_BLOCK"
        if b_type == "SKIP":
            skipped_stats[b_type] += 1
            continue

        if b_type == "MATH_BLOCK":
            skipped_stats[b_type] += 1
            math_labels, seq = _extract_math_block_prose_labels(group, page_num, seq, tm_cache)
            page_blocks.extend(math_labels)
            if locked_math_zones_out is not None:
                label_holes = [
                    pymupdf.Rect(ml.get("redact_bbox") or ml["bbox"])
                    for ml in math_labels
                    if (ml.get("redact_bbox") or ml.get("bbox"))
                ]
                for mr in subtract_protected_rects(group_rect, label_holes):
                    if mr.width >= 6.0 and mr.height >= 5.0:
                        locked_math_zones_out.append({
                            "page": page_num,
                            "bbox": [round(mr.x0, 2), round(mr.y0, 2), round(mr.x1, 2), round(mr.y1, 2)],
                            "kind": "math_block",
                        })
            continue

        if b_type == "CODE_BLOCK":
            skipped_stats["CODE_BLOCK_LOCKED"] += 1
            comment_items = _extract_code_comments_from_lines(group, page_num, seq)
            page_blocks.extend(comment_items)
            seq += len(comment_items)
            continue

        dom_line = max(group, key=lambda ln: len(ln["text"]))
        dom_span = max((dom_line.get("spans") or [{}]), key=lambda s: len(s.get("text", "")), default={})
        orig_font_name = strip_subset_prefix(dom_span.get("font", ""))
        non_ws_group_spans = [
            sp
            for ln in group
            for sp in ln.get("spans", [])
            if (sp.get("text") or "").strip() and any(ch.isalnum() for ch in (sp.get("text") or ""))
        ]
        if non_ws_group_spans:
            base_bold = all(detect_span_style(sp.get("font", ""), sp.get("flags", 0))["bold"] for sp in non_ws_group_spans)
            base_italic = all(detect_span_style(sp.get("font", ""), sp.get("flags", 0))["italic"] for sp in non_ws_group_spans)
        else:
            base_bold = all(ln["bold"] for ln in group)
            base_italic = all(ln["italic"] for ln in group)
        base_color = _select_block_base_color(group)
        page_w = float(page.rect.width)
        if _is_colored_prompt:
            align, first_indent = "left", 0.0
        else:
            align, first_indent = _detect_alignment(
                group,
                [x0, y0, x1, y1],
                in_diagram,
                vector_regions=vector_regions,
                page_left_margin=page_left_margin,
                page_width=page_w,
            )

        rich_text, protected = _build_rich_prose_payload(
            group,
            base_bold=base_bold,
            base_italic=base_italic,
            base_mono=(dom_line["category"] == "mono"),
            base_color=base_color,
            link_rects=link_rects,
        )
        if _boundary_delims is not None:
            rich_text, protected = _apply_boundary_delim_protection(
                rich_text,
                protected,
                _boundary_delims[0],
                _boundary_delims[1],
            )
        if _protect_dark_dict:
            rich_text, protected = _protect_dark_dict_syntax(rich_text, protected)
        if _protect_prompt_calls:
            rich_text, protected = _protect_prompt_inline_code_tokens(rich_text, protected)
        if not rich_text.strip():
            continue

        if len(group) >= 2:
            v_dist = (group[-1]["bbox"][1] - group[0]["bbox"][1]) / (len(group) - 1)
            line_height = round(max(1.08, min(1.55, v_dist / max(dom_line["size"], 1.0))), 2)
        else:
            line_height = 1.20

        if (
            b_type == "PROSE"
            and y0 >= page.rect.height * 0.76
            and dom_line["size"] <= min(9.0, page_body_fsize - 0.8)
            and _FOOTNOTE_START_RE.match(rich_text.strip())
        ):
            b_type = "FOOTNOTE"
            line_height = min(line_height, 1.10)

        plain_source = re.sub(r"<[^>]+>", "", rich_text).strip()
        is_auto_watermark = any(pat in plain_source.lower() for pat in AUTO_WATERMARK_PATTERNS) and len(plain_source) <= 45
        tm_hit = tm_cache.get(rich_text)

        tcol_info = _find_table_col_for_bbox([x0, y0, x1, y1], table_regions)
        render_x0, render_x1 = x0, x1
        if (
            align == "center"
            and len(group) == 1
            and not in_diagram
            and tcol_info is None
            and abs(((x0 + x1) / 2.0) - (page_w / 2.0)) <= 8.0
        ):
            sym_margin = max(56.0, min(x0, 72.0))
            cand_x0 = min(x0, sym_margin)
            cand_x1 = max(x1, page_w - sym_margin)
            g0_bbox = group[0]["bbox"]
            has_same_band_peer = any(
                not (
                    abs(ln["bbox"][0] - g0_bbox[0]) <= 1.0
                    and abs(ln["bbox"][1] - g0_bbox[1]) <= 1.0
                    and abs(ln["bbox"][2] - g0_bbox[2]) <= 1.0
                    and abs(ln["bbox"][3] - g0_bbox[3]) <= 1.0
                )
                and ln["bbox"][3] >= y0 - 4.0
                and ln["bbox"][1] <= y1 + 4.0
                and ln["bbox"][2] > cand_x0
                and ln["bbox"][0] < cand_x1
                for ln in merged_page_lines
            )
            if not has_same_band_peer:
                render_x0, render_x1 = cand_x0, cand_x1
            else:
                # Há outro bloco na mesma faixa horizontal (ex.: 'Part I.' à esquerda do título da Parte):
                # não centralizar para evitar deslocamento visual em relação ao prefixo!
                align = "left"

        raw_last_line_txt = "".join(s.get("text", "") for s in group[-1].get("spans", []))
        has_toc_dots = bool(re.search(r"(?:\.\s*){3,}\s*(?:\d{1,4}|[ivxlcdm]{1,6})\s*$", raw_last_line_txt))
        has_wide_toc_gap = bool(re.search(r"\s{6,}(?:\d{1,4}|[ivxlcdm]{1,6})\s*$", raw_last_line_txt))
        is_toc_entry_block = (
            b_type == "PROSE"
            and len(group) <= 3
            and x1 >= page_w * 0.72
            and (has_toc_dots or has_wide_toc_gap)
        )

        hanging_indent = 0.0
        if b_type in ("PROSE", "LIST_ITEM") and not is_toc_entry_block:
            non_ws_g0 = sorted(
                [sp for sp in group[0].get("spans", []) if (sp.get("text") or "").strip()],
                key=lambda sp: float(sp["bbox"][0]),
            )
            g0_tok = non_ws_g0[0]["text"].strip() if non_ws_g0 else ""
            is_sym_tok = g0_tok in _LIST_BULLET_GLYPHS
            is_num_tok = (not is_sym_tok) and float(dom_line["size"]) <= 12.5 and bool(_LIST_NUM_MARKER_RE.match(g0_tok))
            if non_ws_g0 and (is_sym_tok or is_num_tok):
                if len(non_ws_g0) >= 2:
                    cand_h = float(non_ws_g0[1]["bbox"][0]) - float(render_x0)
                elif len(group) >= 2:
                    cand_h = float(group[1]["bbox"][0]) - float(render_x0)
                else:
                    cand_h = 0.0
                min_h = 8.0 if is_num_tok else 6.0
                max_h = 36.0 if is_num_tok else 32.0
                if min_h <= cand_h <= max_h:
                    hanging_indent = round(cand_h, 2)
                    first_indent = 0.0
            elif len(group) >= 2:
                is_sym_lead = bool(_LIST_SYM_LEAD_RE.match(plain_source))
                is_num_lead = (
                    (not is_sym_lead)
                    and float(dom_line["size"]) <= 12.5
                    and bool(_LIST_NUM_LEAD_RE.match(plain_source))
                )
                if is_sym_lead or is_num_lead:
                    cand_h = float(group[1]["bbox"][0]) - float(render_x0)
                    min_h = 8.0 if is_num_lead else 6.0
                    max_h = 36.0 if is_num_lead else 32.0
                    if min_h <= cand_h <= max_h:
                        hanging_indent = round(cand_h, 2)
                        first_indent = 0.0

        blk_entry: Dict[str, Any] = {
            "id": f"p{page_num:03d}_b{seq:03d}",
            "page": page_num,
            "type": b_type,
            "source_text": rich_text,
            "translated_text": "[REMOVE_WATERMARK]" if is_auto_watermark else tm_hit,
            "orig_line_count": len(group),
            "source_char_count": len(plain_source),
            "target_char_budget": int(round(len(plain_source) * TARGET_EXPANSION_BUDGET_RATIO)),
            "bbox": [round(render_x0, 2), round(y0, 2), round(render_x1, 2), round(y1, 2)],
            "redact_bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
            "font_category": dom_line["category"] if dom_line["category"] != "math" else "serif",
            "orig_font_name": orig_font_name,
            "font_size": round(dom_line["size"], 2),
            "bold": base_bold,
            "italic": base_italic,
            "color": base_color,
            "align": align,
            "line_height": line_height,
            "first_line_indent": round(first_indent, 2),
            "dir": dom_line.get("dir", [1.0, 0.0]),
            "origin": dom_line.get("origin", [round(x0, 2), round(y1, 2)]),
            "protected_tokens": protected,
        }
        if hanging_indent > 0.0:
            blk_entry["hanging_indent"] = hanging_indent
        if is_toc_entry_block:
            blk_entry["toc_entry"] = True
            blk_entry["toc_has_dots"] = has_toc_dots
        if tcol_info is not None:
            blk_entry["table_col_bounds"] = [round(tcol_info[2][0], 2), round(tcol_info[2][1], 2)]
        page_blocks.append(blk_entry)
        seq += 1

    annotate_inline_vector_underlines_and_strikethroughs(page, page_blocks)
    page_blocks = deduplicate_contained_overlapping_blocks(page_blocks)
    page_blocks = detect_and_merge_circular_arc_blocks(page_blocks)
    page_blocks = sort_page_blocks_column_aware(page_blocks, page_width=page.rect.width)

    vec_eq_blocks = detect_vector_outlined_equations_on_page(
        page, page_num, seq_start=seq, tm_cache=tm_cache
    )
    if vec_eq_blocks:
        page_blocks.extend(vec_eq_blocks)

    if locked_math_zones_out is not None:
        existing_page_mrects = [
            pymupdf.Rect(z["bbox"])
            for z in locked_math_zones_out
            if int(z.get("page", 0)) == page_num
        ]
        for cr, markers in collect_protected_inline_math_clusters(page, text_dict):
            if cr.width < 5.0 or cr.height < 4.0:
                continue
            if any(emr.contains(cr) for emr in existing_page_mrects):
                continue
            locked_math_zones_out.append({
                "page": page_num,
                "bbox": [round(cr.x0, 2), round(cr.y0, 2), round(cr.x1, 2), round(cr.y1, 2)],
                "kind": "inline_cluster",
                "markers": markers,
            })

    if not page_blocks and not page_raw_lines:
        page_blocks = _extract_scanned_page_ocr_blocks(page, page_num, tm_cache)

    return page_blocks


_UNEXTRACTED_PROSE_URL_FSTR_RE = re.compile(
    r"https?://\S+|www\.\S+|\{[^{}\n]{1,80}\}",
    re.IGNORECASE,
)
_UNEXTRACTED_CODE_STMT_RE = re.compile(
    r"^\s*(?:def|class|import|from\s+\S+\s+import|return|yield|raise|assert|if|elif|else\b|for\s+|while\s+|with\s+|"
    r"try\b|except\b|finally\b|async\s+|await\s+|print\s*\(|logger\.|logging\.|warnings\.|pytest\.|unittest\.|"
    r"SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b|[;]|\\\"",
)
_UNEXTRACTED_SHELL_OR_TRACE_RE = re.compile(
    r"^\s*(?:\$\s*)?(?:pip3?|uv|poetry|conda|python3?|node|npm|npx|yarn|pnpm|git|docker|kubectl|curl|wget|brew|"
    r"apt(?:-get)?|chmod|mkdir|cd|ls|export|uvicorn|streamlit|pytest)\s+|"
    r"^\s*\[\s*\]\s+(?:agent|tool|llm|span|step)\b|"
    r"^\s*(?:ticker|symbol)\s+verdict\b.*\b(?:tools|errs|cost\$?|ms)\b",
    re.IGNORECASE,
)
_UNEXTRACTED_MONO_CODE_EXPR_RE = re.compile(
    r"==|!=|<=|>=|\+=|-=|\*=|/=|->|=>|\*\*|//|\bself\.|\bcls\.|\blambda\b|Literal\[|"
    r"\b[A-Za-z_]\w*\s*\([^)]*\)|\b[A-Za-z_]\w*\.[A-Za-z_]\w*|\b[A-Za-z_]\w*\[[^\]]+\]"
)
_UNEXTRACTED_EN_FUNC_WORDS = frozenset({
    "the", "and", "with", "from", "that", "this", "which", "when", "where", "while",
    "why", "how", "what", "who", "because", "should", "would", "could", "must", "will",
    "into", "onto", "across", "between", "through", "without", "within", "before", "after",
    "under", "above", "below", "about", "against", "during", "their", "these", "those",
    "have", "has", "had", "are", "was", "were", "been", "being", "for", "your", "our",
    "they", "them", "not", "only", "also", "more", "most", "each", "every", "such",
    "other", "both", "than", "then", "over", "upon",
})


def scan_source_pdf_for_unextracted_prose(
    doc: pymupdf.Document,
    all_blocks: List[Dict[str, Any]],
    start_p: int,
    end_p: int,
) -> Dict[str, Any]:
    """
    Portão Zero-Leak na extração: compara todas as linhas textuais do PDF original no intervalo
    `[start_p, end_p]` contra a união das caixas extraídas (`redact_bbox` / `bbox`), sinalizando
    imediatamente qualquer frase de prosa natural em inglês (>= 6 palavras) que tenha escapado
    da extração, ignorando código-fonte executável travado, fórmulas, URLs, telemetria e folios.
    """
    empty = {
        "unextracted_prose_leaks_count": 0,
        "unextracted_prose_pages": [],
        "unextracted_prose_leaks": [],
    }
    if all_blocks and not any(b.get("bbox") or b.get("redact_bbox") for b in all_blocks):
        return empty

    from .lang_detector import detect_residual_english

    covered_by_page: Dict[int, List[pymupdf.Rect]] = {}
    for b in all_blocks:
        raw_box = b.get("redact_bbox") or b.get("bbox")
        if raw_box and len(raw_box) == 4:
            p_b = int(b.get("page", 0) or 0)
            covered_by_page.setdefault(p_b, []).append(pymupdf.Rect(raw_box) + (-2.5, -2.5, 2.5, 2.5))

    leaks: List[Dict[str, Any]] = []
    leak_pages: set[int] = set()
    p_lo = max(1, int(start_p))
    p_hi = min(len(doc), int(end_p))

    for pno in range(p_lo, p_hi + 1):
        try:
            page = doc[pno - 1]
            ph = float(page.rect.height)
            cov = covered_by_page.get(pno, [])
            tdict = page.get_text("dict", flags=PDF_EXTRACT_TEXT_FLAGS)
        except (IndexError, ValueError, RuntimeError):
            continue

        for blk in tdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                lr = pymupdf.Rect(ln.get("bbox", (0, 0, 0, 0)))
                if lr.is_empty or lr.width < 24.0 or lr.height < 4.0:
                    continue
                if ph > 0 and (lr.y1 < ph * 0.055 or lr.y0 > ph * 0.945):
                    continue

                uncovered_spans = []
                for sp in ln.get("spans", []):
                    stxt = sp.get("text") or ""
                    if not stxt.strip():
                        continue
                    sr = pymupdf.Rect(sp.get("bbox", lr))
                    s_area = max(1.0, sr.get_area())
                    if any(not (sr & cr).is_empty and ((sr & cr).get_area() / s_area) >= 0.50 for cr in cov):
                        continue
                    uncovered_spans.append(sp)
                if not uncovered_spans:
                    continue

                txt = re.sub(r"\s+", " ", "".join(s.get("text", "") for s in uncovered_spans)).strip()
                if not txt or (len(txt) <= 60 and any(pat in txt.lower() for pat in AUTO_WATERMARK_PATTERNS)):
                    continue
                if _UNEXTRACTED_CODE_STMT_RE.search(txt) or _UNEXTRACTED_SHELL_OR_TRACE_RE.search(txt):
                    continue
                if txt.strip(" \t,)\"'") == "":
                    continue

                tot_c = sum(len((s.get("text") or "").strip()) for s in uncovered_spans) or 1
                mono_c = sum(
                    len((s.get("text") or "").strip())
                    for s in uncovered_spans
                    if detect_font_category(s.get("font", ""), s.get("flags", 0)) == "mono"
                )
                is_mono = (mono_c / float(tot_c)) >= 0.60

                probe_txt = _UNEXTRACTED_PROSE_URL_FSTR_RE.sub(" ", txt)
                if "=" in probe_txt and '"""' not in probe_txt and "'''" not in probe_txt and not probe_txt.lstrip().startswith("#"):
                    continue
                if is_mono and not probe_txt.lstrip().startswith("#") and _UNEXTRACTED_MONO_CODE_EXPR_RE.search(probe_txt):
                    continue
                math_ops = sum(1 for ch in probe_txt if ch in MATH_UNICODE_CHARS or ch in "=+-*/^<>∑∏∫√≈≠≤≥")
                if math_ops >= 3:
                    continue

                words = re.findall(r"[A-Za-z]{2,}", probe_txt)
                if len(words) < 6:
                    continue
                en_func_hits = sum(1 for w in words if w.lower() in _UNEXTRACTED_EN_FUNC_WORDS)
                if en_func_hits < 1:
                    continue

                hit = detect_residual_english(probe_txt, min_confidence=0.90, min_words=6)
                if hit is not None:
                    leak_pages.add(pno)
                    leaks.append({
                        "page": pno,
                        "bbox": [round(lr.x0, 1), round(lr.y0, 1), round(lr.x1, 1), round(lr.y1, 1)],
                        "font_category": "mono" if is_mono else "prose",
                        "en_confidence": hit["en_confidence"],
                        "text": txt[:180],
                    })

    return {
        "unextracted_prose_leaks_count": len(leaks),
        "unextracted_prose_pages": sorted(leak_pages),
        "unextracted_prose_leaks": leaks[:50],
    }


def _compute_extraction_health(
    doc: pymupdf.Document,
    all_blocks: List[Dict[str, Any]],
    skipped_stats: Dict[str, int],
    start_p: int,
    end_p: int,
) -> Dict[str, Any]:
    """
    Preflight automático de saúde da extração:
    - Detecta se o PDF possui tags `/ActualText` corrompidas (típico de livros Apress/Springer)
      comparando uma amostra de até 12 páginas com e sem `TEXT_IGNORE_ACTUALTEXT`.
    - Alerta se a taxa de `MATH_BLOCK` exceder 5% do total de blocos (forte sinal de fonte/encoding anômalo).
    - Executa o Portão Zero-Leak (`scan_source_pdf_for_unextracted_prose`) sinalizando linhas de prosa em inglês omitidas.
    """
    sample_step = max(1, (end_p - start_p + 1) // 12)
    sample_pages = list(range(start_p, end_p + 1, sample_step))[:12]
    actualtext_corrupted_pages: List[int] = []
    default_flags = pymupdf.TEXTFLAGS_TEXT
    for pno in sample_pages:
        try:
            page = doc[pno - 1]
            raw_default = page.get_text("text", flags=default_flags)
            raw_clean = page.get_text("text", flags=PDF_EXTRACT_TEXT_FLAGS)
            if ("\x07" in raw_default or "\x08" in raw_default) and ("\x07" not in raw_clean and "\x08" not in raw_clean):
                actualtext_corrupted_pages.append(pno)
            elif abs(len(raw_clean) - len(raw_default)) >= max(25, int(len(raw_clean) * 0.08)):
                actualtext_corrupted_pages.append(pno)
        except Exception:
            continue

    math_skipped = int(skipped_stats.get("MATH_BLOCK", 0)) + int(skipped_stats.get("MATH_BLOCK_LOCKED", 0))
    total_considered = max(1, len(all_blocks) + math_skipped)
    math_ratio = round(math_skipped / float(total_considered), 4)
    warnings: List[str] = []
    if math_skipped >= 5 and math_ratio > 0.05:
        warnings.append(
            f"Taxa alta de MATH_BLOCK ({math_skipped}/{total_considered} = {math_ratio*100:.1f}%): verifique se há falsos positivos de títulos/prosa."
        )
    if actualtext_corrupted_pages:
        warnings.append(
            f"Tags /ActualText divergentes detectadas em {len(actualtext_corrupted_pages)} página(s) da amostra (mitigadas via TEXT_IGNORE_ACTUALTEXT)."
        )

    prose_leak_scan = scan_source_pdf_for_unextracted_prose(doc, all_blocks, start_p, end_p)
    leaks_count = int(prose_leak_scan["unextracted_prose_leaks_count"])
    if leaks_count > 0:
        warnings.append(
            f"Portão Zero-Leak: {leaks_count} linha(s) de prosa em inglês não coberta(s) pela extração nas páginas {prose_leak_scan['unextracted_prose_pages'][:10]}."
        )

    from .layout_vision import score_page_layout_confidence

    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        by_page.setdefault(int(b.get("page", 0)), []).append(b)
    low_conf_pages: List[Dict[str, Any]] = []
    for pno, pblks in sorted(by_page.items()):
        if pno < 1 or pno > len(doc):
            continue
        pw = float(doc[pno - 1].rect.width)
        sc = score_page_layout_confidence(pblks, page_width=pw)
        if sc["needs_layout_vision"]:
            low_conf_pages.append({"page": pno, "confidence": sc["confidence"], "reasons": sc["reasons"]})

    has_health_warning = (math_skipped >= 5 and math_ratio > 0.05) or leaks_count > 0
    scanned_ocr_pages = sorted({int(b.get("page", 0)) for b in all_blocks if b.get("is_scanned_ocr_block")})
    return {
        "status": "WARNING" if has_health_warning else "HEALTHY",
        "math_block_count": math_skipped,
        "math_block_ratio": math_ratio,
        "actualtext_corrupted_sample_pages": actualtext_corrupted_pages,
        "unextracted_prose_leaks_count": leaks_count,
        "unextracted_prose_pages": prose_leak_scan["unextracted_prose_pages"],
        "unextracted_prose_leaks": prose_leak_scan["unextracted_prose_leaks"],
        "scanned_ocr_pages_count": len(scanned_ocr_pages),
        "low_confidence_pages_count": len(low_conf_pages),
        "low_confidence_pages": low_conf_pages[:30],
        "warnings": warnings,
    }


def extract_pdf_project(
    pdf_path: Path,
    book_id: Optional[str] = None,
    page_range: Optional[Tuple[int, int]] = None,
    use_vision: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Desmonta o PDF completo em uma pasta de trabalho estruturada (`work/<book_id>/`),
    gerando lotes de tradução JSON com `batch_context`, estrutura de TOC, glossário e metadados tipográficos.
    Se `use_vision=True`, baixa/usa o modelo ONNX `DocLayout-YOLO` em CPU; se `None`, ativa automaticamente se o `.onnx` já existir.
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"Arquivo PDF não encontrado: {pdf_path}")

    if not book_id:
        book_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", pdf_path.stem).strip("_").lower()

    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    vision_model_path: Optional[Path] = None
    if use_vision is True:
        vision_model_path = ensure_doclayout_model(download=True)
    elif use_vision is None:
        vision_model_path = ensure_doclayout_model(download=False)

    all_blocks: List[Dict[str, Any]] = []
    locked_math_zones: List[Dict[str, Any]] = []
    skipped_stats = {"MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0, "SKIP": 0}
    tm_cache = load_tm_cache(pdf_path.stem)

    with pymupdf.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        start_p = page_range[0] if page_range else 1
        end_p = min(page_range[1], total_pages) if page_range else total_pages

        for page_idx in range(start_p - 1, end_p):
            page_blocks = _extract_single_page_blocks(
                doc[page_idx],
                page_idx + 1,
                tm_cache,
                skipped_stats,
                vision_model_path=vision_model_path,
                locked_math_zones_out=locked_math_zones,
            )
            all_blocks.extend(page_blocks)

        raw_toc = doc.get_toc(simple=True)
        toc_items = [
            {"index": idx, "level": item[0], "title_en": item[1], "title_pt_br": None, "page": item[2]}
            for idx, item in enumerate(raw_toc)
        ]
        extraction_health = _compute_extraction_health(doc, all_blocks, skipped_stats, start_p, end_p)

    _enrich_blocks_with_context_and_cross_page_stitch(all_blocks)
    # Injeta até 3 exemplos fuzzy (`tm_examples`, ordem crescente de similaridade) e `tm_hint` (score >= 88% ou paráfrase semântica)
    if tm_cache:
        from .tm_store import _merge_semantic_hit

        fuzzy_tm = FuzzyTMIndex(tm_cache)
        allow_sem_tm = not _is_synthetic_test_stem(book_id)
        sem_queries_used = 0
        for blk in all_blocks:
            if blk.get("translated_text"):
                continue
            src_txt = (blk.get("source_text") or "").strip()
            if 18 <= len(src_txt) <= 320:
                examples = fuzzy_tm.lookup_top_k(src_txt, k=3, min_score=80.0, use_semantic=False)
                if (
                    allow_sem_tm
                    and sem_queries_used < 120
                    and 24 <= len(src_txt) <= 300
                    and (not examples or float(examples[-1]["score"]) < 88.0)
                ):
                    sem_queries_used += 1
                    sem_hit = fuzzy_tm.lookup_semantic(
                        src_txt,
                        min_lexical_score=88.0,
                        min_cosine=0.86,
                        candidate_pool=16,
                    )
                    if sem_hit is not None:
                        examples = _merge_semantic_hit(examples, sem_hit, 3)
                if examples:
                    blk["tm_examples"] = examples
                    best_ex = examples[-1]
                    if float(best_ex["score"]) >= 88.0 or (
                        best_ex.get("match_type") == "semantic" and float(best_ex["score"]) >= 86.0
                    ):
                        blk["tm_hint"] = best_ex
    candidate_terms = _extract_candidate_terms(all_blocks)
    batches_meta = partition_and_save_batches(all_blocks, batches_dir, candidate_terms)

    (project_dir / "toc.json").write_text(json.dumps(toc_items, indent=2, ensure_ascii=False), encoding="utf-8")

    from .glossary_enforcer import build_or_load_glossary, inject_batch_glossary_hints
    build_or_load_glossary(
        project_dir,
        candidate_terms=candidate_terms,
        toc_items=toc_items,
        all_blocks=all_blocks,
    )
    inject_batch_glossary_hints(book_id, work_dir=project_dir.parent)

    style_guide_generated = False
    style_guide_error: Optional[str] = None
    try:
        from .quality_lab import build_pre_translation_brief
        build_pre_translation_brief(book_id, work_dir=project_dir.parent)
        style_guide_generated = (project_dir / "style_guide.json").is_file()
    except Exception as exc:
        import warnings
        style_guide_generated = False
        style_guide_error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"Falha ao gerar style_guide.json para '{book_id}': {style_guide_error}",
            RuntimeWarning,
            stacklevel=2,
        )

    import hashlib
    h_pdf = hashlib.sha256()
    with pdf_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h_pdf.update(chunk)
    source_sha256 = h_pdf.hexdigest()

    pub_profile = detect_publisher_profile(pdf_path)
    scanned_ocr_pages = sorted({int(b["page"]) for b in all_blocks if b.get("is_scanned_ocr_block")})
    manifest = {
        "book_id": book_id,
        "source_pdf": str(pdf_path),
        "source_sha256": source_sha256,
        "publisher_profile": pub_profile["profile_id"],
        "publisher_name": pub_profile["publisher_name"],
        "total_pages": total_pages,
        "extracted_page_range": [start_p, end_p],
        "scanned_ocr_pages": scanned_ocr_pages,
        "total_translatable_blocks": len(all_blocks),
        "total_batches": len(batches_meta),
        "toc_entries": len(toc_items),
        "style_guide_generated": style_guide_generated,
        "style_guide_error": style_guide_error,
        "protected_elements_preserved": skipped_stats,
        "locked_math_zones_count": len(locked_math_zones),
        "locked_math_zones": locked_math_zones,
        "extraction_health": extraction_health,
        "batches": batches_meta,
    }
    (project_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


__all__ = [
    "BULLET_START_RE",
    "extract_pdf_project",
    "scan_source_pdf_for_unextracted_prose",
    "normalize_extracted_pdf_ligatures",
    "auto_protect_inline_math_tokens",
    "auto_protect_inline_technical_tokens",
    "sort_page_blocks_column_aware",
    "load_tm_cache",
    "annotate_inline_vector_underlines_and_strikethroughs",
    "detect_and_merge_circular_arc_blocks",
    "detect_vector_outlined_equations_on_page",
    "_is_synthetic_test_stem",
    "_line_metrics",
    "_merge_collinear_lines",
    "_segment_block_into_logical_paragraphs",
    "_detect_alignment",
    "_extract_candidate_terms",
    "_enrich_blocks_with_context_and_cross_page_stitch",
    "_save_batch",
    "_rect_intersects_any",
    "_get_vector_bullets",
    "_has_vector_bullet_to_left",
    "_has_table_column_peer",
    "_split_span_for_midline_superscript",
    "_get_vector_diagram_regions",
    "_is_table_cell_continuation",
    "_is_neutral_body_color",
    "_select_block_base_color",
    "_merge_adjacent_tags",
    "_build_rich_prose_payload",
    "_extract_code_comments_from_lines",
]
