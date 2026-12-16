"""
Sincronizador Canônico de Títulos Editoriais (Sumário / TOC <-> Bookmarks <-> Títulos de Capítulo <-> Cabeçalhos Correntes):
- Em livros traduzidos por múltiplos subagentes em paralelo, garante que o título de cada capítulo e seção
  seja 100% consistente entre:
  1. Os cabeçalhos correntes do topo das páginas (`Running Headers`, `y0 < 46pt`, `font_size <= 9.5pt`),
  2. Os títulos de abertura de capítulo e seção no corpo do livro (`Headings`, `font_size >= 11.8pt`),
  3. Os favoritos / marcadores laterais do PDF (`toc.json`).
- Escolhe como título canônico a tradução PT-BR validada no título de abertura do capítulo/seção no corpo do livro
  (ou o consenso mais conciso dos cabeçalhos correntes que respeita o `target_char_budget`), garantindo zero
  estouro de caixa nos cabeçalhos de página.
"""
from collections import Counter
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import WORK_DIR

_PREFIX_EN_RE = re.compile(
    r"^((?:part|chapter|appendix|section)\s+\d+[\s\u2002\u2003:.\-–—]*|\d+(?:\.\d+)+[\s\u2002\u2003:.\-–—]+|\d+[\s\u2002\u2003]+)(.+)$",
    re.IGNORECASE,
)
_PREFIX_PT_RE = re.compile(
    r"^((?:parte|capítulo|apêndice|seção)\s+\d+[\s\u2002\u2003:.\-–—]*|\d+(?:\.\d+)+[\s\u2002\u2003:.\-–—]+|\d+[\s\u2002\u2003]+)(.+)$",
    re.IGNORECASE,
)
_TRAILING_PAGE_RE = re.compile(r"^(.*?\S)([\s\u2002\u2003.]+\d{1,4})$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_STANDARD_TOC_BOOKMARKS_PT: Dict[str, str] = {
    "cover": "Capa",
    "title page": "Folha de rosto",
    "copyright": "Direitos autorais",
    "contents": "Sumário",
    "table of contents": "Sumário",
    "brief contents": "Sumário resumido",
    "preface": "Prefácio",
    "foreword": "Apresentação",
    "acknowledgments": "Agradecimentos",
    "acknowledgements": "Agradecimentos",
    "about the author": "Sobre o autor",
    "about the authors": "Sobre os autores",
    "about the reviewers": "Sobre os revisores",
    "about this book": "Sobre este livro",
    "introduction": "Introdução",
    "summary": "Resumo",
    "conclusion": "Conclusão",
    "appendix": "Apêndice",
    "appendices": "Apêndices",
    "references": "Referências",
    "bibliography": "Bibliografia",
    "glossary": "Glossário",
    "index": "Índice",
}

_STRUCT_TOC_WORD_MAP: Dict[str, str] = {
    "part": "Parte",
    "chapter": "Capítulo",
    "appendix": "Apêndice",
    "section": "Seção",
}

_EN_PROSE_SECTION_XREF_RE = re.compile(
    r"\b(?:section|chapter)\s+(?:<i>([^<]{8,100})</i>|[“\"]([^”\"]{8,100})[”\"])",
    re.IGNORECASE,
)
_PT_PROSE_SECTION_XREF_RE = re.compile(
    r"\b(?:seção|capítulo)\s+(?:(<i>)([^<]{6,120})(</i>)|([“\"])([^”\"]{6,120})([”\"]))",
    re.IGNORECASE,
)


def _translate_structural_toc_prefix_en_to_pt(pre_en: str) -> str:
    if not pre_en:
        return ""
    return re.sub(
        r"^(part|chapter|appendix|section)\b",
        lambda m: _STRUCT_TOC_WORD_MAP.get(m.group(1).lower(), m.group(1)),
        pre_en,
        flags=re.IGNORECASE,
    )


def _strip_tags(text: str) -> str:
    return _HTML_TAG_RE.sub("", text or "").strip()


def _split_title_affixes(text: str, is_pt: bool = False) -> Tuple[str, str, str]:
    """
    Separa um título em `(prefixo_numerico, nucleo_do_titulo, sufixo_pagina)`.
    Ex: `'Chapter 9\\u2003 RAG development framework'` -> `('Chapter 9\\u2003 ', 'RAG development framework', '')`.
    """
    clean = _strip_tags(text)
    prefix = ""
    suffix = ""

    m_suf = _TRAILING_PAGE_RE.match(clean)
    if m_suf:
        clean = m_suf.group(1)
        suffix = m_suf.group(2)

    rx = _PREFIX_PT_RE if is_pt else _PREFIX_EN_RE
    m_pre = rx.match(clean)
    if m_pre:
        prefix = m_pre.group(1)
        clean = m_pre.group(2)

    return (prefix, clean.strip(), suffix)


def _norm_en_key(core_en: str) -> str:
    return re.sub(r"\s+", " ", core_en.strip()).lower()


def synchronize_book_titles(
    book_id: str,
    auto_fix: bool = False,
) -> Dict[str, Any]:
    """
    Cruza `toc.json`, títulos de abertura de capítulo/seção (`heading`) e cabeçalhos correntes (`running_header`)
    em todos os lotes de `work/<book_id>` para unificar títulos divergentes entre capítulos/páginas.
    """
    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    toc_path = project_dir / "toc.json"
    if not batches_dir.exists():
        raise FileNotFoundError(f"Diretório de lotes não encontrado: {batches_dir}")

    toc_entries: List[Dict[str, Any]] = []
    if toc_path.exists():
        toc_entries = json.loads(toc_path.read_text(encoding="utf-8"))

    # 1. Coleta todas as ocorrências de cada título inglês (em toc.json, headings e running headers)
    toc_en_keys = set()
    for item in toc_entries:
        _, core_en, _ = _split_title_affixes(item.get("title_en", ""), is_pt=False)
        k = _norm_en_key(core_en)
        if len(k) >= 4:
            toc_en_keys.add(k)

    heading_candidates: Dict[str, List[str]] = {}
    running_header_candidates: Dict[str, Counter] = {}
    min_running_budget: Dict[str, int] = {}

    batch_files = sorted(batches_dir.glob("batch_*.json"))
    batches_cache: List[Tuple[Path, Dict[str, Any]]] = []

    for bp in batch_files:
        bdata = json.loads(bp.read_text(encoding="utf-8"))
        batches_cache.append((bp, bdata))
        for b in bdata.get("blocks", []):
            src_raw = (b.get("source_text") or "").strip()
            trn_raw = (b.get("translated_text") or "").strip()
            if not src_raw or not trn_raw or trn_raw in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                continue

            role = b.get("context_hint", {}).get("layout_role", "")
            y0 = float(b.get("bbox", [0, 100, 0, 100])[1])
            fsize = float(b.get("font_size", 10.0))
            is_rh = (role == "running_header") or (y0 < 46.0 and int(b.get("orig_line_count", 1)) == 1 and fsize <= 9.5)
            is_hd = (role == "heading") or (not is_rh and 11.5 <= fsize <= 26.0 and int(b.get("orig_line_count", 1)) <= 2)

            if not (is_rh or is_hd):
                continue

            _, core_en, _ = _split_title_affixes(src_raw, is_pt=False)
            k = _norm_en_key(core_en)
            if len(k) < 10 and k not in toc_en_keys:
                continue

            pre_pt, core_pt, _ = _split_title_affixes(trn_raw, is_pt=True)
            if not core_pt:
                continue

            if is_rh:
                running_header_candidates.setdefault(k, Counter())[core_pt] += 1
                budget_core = max(12, int(b.get("target_char_budget", len(_strip_tags(trn_raw)))) - len(pre_pt))
                min_running_budget[k] = min(min_running_budget.get(k, 999), budget_core)
            elif is_hd:
                heading_candidates.setdefault(k, []).append(core_pt)

    # 2. Determina o título PT-BR canônico para cada chave inglesa que aparece em cabeçalhos, headings ou TOC
    canonical_map: Dict[str, str] = {}
    all_keys = (
        set(running_header_candidates.keys())
        | set(heading_candidates.keys())
        | (toc_en_keys & set(heading_candidates.keys()))
    )

    toc_pt_by_key: Dict[str, str] = {}
    for item in toc_entries:
        _, core_en, _ = _split_title_affixes(item.get("title_en", ""), is_pt=False)
        _, core_pt, _ = _split_title_affixes(item.get("title_pt_br", ""), is_pt=True)
        k = _norm_en_key(core_en)
        if len(k) >= 4 and core_pt:
            toc_pt_by_key[k] = core_pt

    for k in all_keys:
        rh_counter = running_header_candidates.get(k, Counter())
        hd_list = heading_candidates.get(k, [])
        budget = min_running_budget.get(k, 999)

        chosen: Optional[str] = None
        # Prioridade 1: Título de abertura da seção/capítulo no corpo do livro se couber no orçamento do cabeçalho
        for hd_pt in hd_list:
            if len(hd_pt) <= budget + 6:
                chosen = hd_pt
                break
        # Prioridade 2: O cabeçalho corrente mais frequente no capítulo que respeite o orçamento
        if not chosen and rh_counter:
            fitting_rh = [(pt, cnt) for pt, cnt in rh_counter.most_common() if len(pt) <= budget + 6]
            if fitting_rh:
                chosen = fitting_rh[0][0]
            else:
                chosen = rh_counter.most_common(1)[0][0]
        # Prioridade 3: Título do toc.json
        if not chosen and k in toc_pt_by_key:
            chosen = toc_pt_by_key[k]

        if chosen:
            canonical_map[k] = chosen

    # 3. Audita e (se auto_fix=True) sincroniza cabeçalhos correntes, headings, citações de seção na prosa e toc.json
    running_header_updates: List[Dict[str, Any]] = []
    heading_updates: List[Dict[str, Any]] = []
    prose_xref_updates: List[Dict[str, Any]] = []
    toc_json_updates: List[Dict[str, Any]] = []
    affected_pages = set()

    max_book_page = max((int(b.get("page", 1)) for _, bd in batches_cache for b in bd.get("blocks", [])), default=1)
    for bp, bdata in batches_cache:
        modified = False
        for b in bdata.get("blocks", []):
            src_raw = (b.get("source_text") or "").strip()
            trn_raw = (b.get("translated_text") or "").strip()
            if not src_raw or not trn_raw or trn_raw in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                continue
            page = int(b.get("page", 1))
            if max_book_page > 20 and page <= 12:
                # Preserva a paginação e espaçamento customizado das páginas do Sumário impresso em livros completos
                continue

            role = b.get("context_hint", {}).get("layout_role", "")
            y0 = float(b.get("bbox", [0, 100, 0, 100])[1])
            fsize = float(b.get("font_size", 10.0))
            is_rh = (role == "running_header") or (y0 < 46.0 and int(b.get("orig_line_count", 1)) == 1 and fsize <= 9.5)
            is_hd = (role == "heading") or (not is_rh and 11.5 <= fsize <= 26.0 and int(b.get("orig_line_count", 1)) <= 2)

            if not (is_rh or is_hd):
                if b.get("type") == "PROSE":
                    en_xrefs = list(_EN_PROSE_SECTION_XREF_RE.finditer(src_raw))
                    pt_xrefs = list(_PT_PROSE_SECTION_XREF_RE.finditer(trn_raw))
                    if len(en_xrefs) == 1 and len(pt_xrefs) == 1:
                        en_m = en_xrefs[0]
                        en_cited = _strip_tags((en_m.group(1) or en_m.group(2) or "").strip())
                        k_xr = _norm_en_key(en_cited)
                        if k_xr in canonical_map:
                            target_xr_pt = canonical_map[k_xr]
                            pt_m = pt_xrefs[0]
                            grp_idx = 2 if pt_m.group(2) is not None else 5
                            cur_xr_pt = pt_m.group(grp_idx) or ""
                            if (
                                cur_xr_pt.strip()
                                and "<" not in cur_xr_pt
                                and cur_xr_pt.strip() != target_xr_pt
                            ):
                                t_start, t_end = pt_m.span(grp_idx)
                                cand_trn = f"{trn_raw[:t_start]}{target_xr_pt}{trn_raw[t_end:]}"
                                budget = int(b.get("target_char_budget") or len(_strip_tags(trn_raw)))
                                if len(_strip_tags(cand_trn)) <= max(len(_strip_tags(trn_raw)) + 8, budget + 12):
                                    prose_xref_updates.append({
                                        "batch": bp.name,
                                        "id": b.get("id", ""),
                                        "page": page,
                                        "cited_en": en_cited,
                                        "before": cur_xr_pt,
                                        "after": target_xr_pt,
                                    })
                                    affected_pages.add(page)
                                    if auto_fix:
                                        b["translated_text"] = cand_trn
                                        modified = True
                continue

            if "<" in trn_raw:
                continue

            _, core_en, _ = _split_title_affixes(src_raw, is_pt=False)
            k = _norm_en_key(core_en)
            if k not in canonical_map:
                continue

            target_core_pt = canonical_map[k]
            pre_pt, cur_core_pt, suf_pt = _split_title_affixes(trn_raw, is_pt=True)
            if not cur_core_pt or cur_core_pt == target_core_pt:
                continue

            new_trn = f"{pre_pt}{target_core_pt}{suf_pt}"
            budget = int(b.get("target_char_budget") or len(trn_raw))
            if len(new_trn) > max(len(trn_raw) + 4, budget + 8):
                continue

            rec = {
                "batch": bp.name,
                "id": b.get("id", ""),
                "page": page,
                "source_text": src_raw,
                "before": trn_raw,
                "after": new_trn,
            }
            if is_rh:
                running_header_updates.append(rec)
            else:
                heading_updates.append(rec)
            affected_pages.add(page)

            if auto_fix:
                b["translated_text"] = new_trn
                modified = True

        if auto_fix and modified:
            bp.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Sincroniza e auto-preenche toc.json (favoritos laterais do PDF) com o título canônico do capítulo/seção
    toc_modified = False
    for item in toc_entries:
        raw_en = (item.get("title_en") or "").strip()
        if not raw_en:
            continue
        cur_title_pt = (item.get("title_pt_br") or "").strip()
        full_en_key = _norm_en_key(_strip_tags(raw_en))
        if not cur_title_pt and full_en_key in _STANDARD_TOC_BOOKMARKS_PT:
            new_toc_pt = _STANDARD_TOC_BOOKMARKS_PT[full_en_key]
            toc_json_updates.append({
                "page": item.get("page"),
                "title_en": raw_en,
                "before": "",
                "after": new_toc_pt,
            })
            if auto_fix:
                item["title_pt_br"] = new_toc_pt
                toc_modified = True
            continue

        pre_en, core_en, suf_en = _split_title_affixes(raw_en, is_pt=False)
        k = _norm_en_key(core_en)
        target_core_pt = canonical_map.get(k) or (_STANDARD_TOC_BOOKMARKS_PT.get(k) if not cur_title_pt else None)
        if not target_core_pt:
            continue

        if not cur_title_pt:
            pre_pt = _translate_structural_toc_prefix_en_to_pt(pre_en)
            new_toc_pt = f"{pre_pt}{target_core_pt}{suf_en}".strip()
            toc_json_updates.append({
                "page": item.get("page"),
                "title_en": raw_en,
                "before": "",
                "after": new_toc_pt,
            })
            if auto_fix:
                item["title_pt_br"] = new_toc_pt
                toc_modified = True
            continue

        pre_pt, cur_core_pt, suf_pt = _split_title_affixes(cur_title_pt, is_pt=True)
        if cur_core_pt and cur_core_pt.lower() != target_core_pt.lower():
            new_toc_pt = f"{pre_pt}{target_core_pt}{suf_pt}"
            toc_json_updates.append({
                "page": item.get("page"),
                "title_en": raw_en,
                "before": cur_title_pt,
                "after": new_toc_pt,
            })
            if auto_fix:
                item["title_pt_br"] = new_toc_pt
                toc_modified = True

    if auto_fix and toc_modified and toc_path.exists():
        toc_path.write_text(json.dumps(toc_entries, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "book_id": book_id,
        "canonical_titles_tracked": len(canonical_map),
        "running_header_updates_count": len(running_header_updates),
        "running_header_updates": running_header_updates,
        "heading_updates_count": len(heading_updates),
        "heading_updates": heading_updates,
        "prose_xref_updates_count": len(prose_xref_updates),
        "prose_xref_updates": prose_xref_updates,
        "toc_json_updates_count": len(toc_json_updates),
        "toc_json_updates": toc_json_updates,
        "affected_pages": sorted(affected_pages),
        "auto_fixed": auto_fix,
    }


def audit_toc_bookmarks(book_id: str) -> Dict[str, Any]:
    """
    Audita `work/<book_id>/toc.json` para impedir que marcadores clicáveis laterais (Bookmarks) do PDF
    fiquem vazios (caindo silenciosamente para `title_en` no `pdf_builder.py`) ou em eco de inglês.
    """
    from .glossary_enforcer import build_or_load_glossary
    from .lang_detector import detect_residual_english

    project_dir = WORK_DIR / book_id
    toc_path = project_dir / "toc.json"
    if not toc_path.is_file():
        return {
            "has_toc": False,
            "status": "NO_TOC",
            "total_bookmarks": 0,
            "untranslated_bookmarks_count": 0,
            "untranslated_bookmarks": [],
        }

    try:
        toc_entries = json.loads(toc_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        toc_entries = []
    if not toc_entries:
        return {
            "has_toc": False,
            "status": "NO_TOC",
            "total_bookmarks": 0,
            "untranslated_bookmarks_count": 0,
            "untranslated_bookmarks": [],
        }

    glossary = build_or_load_glossary(project_dir) if project_dir.is_dir() else {}
    keep_en = list(glossary.get("keep_in_english", [])) if isinstance(glossary, dict) else []
    keep_en_keys = {_norm_en_key(x) for x in keep_en}

    untranslated: List[Dict[str, Any]] = []
    for idx, item in enumerate(toc_entries):
        t_en = _strip_tags(str(item.get("title_en") or "")).strip()
        t_pt = _strip_tags(str(item.get("title_pt_br") or "")).strip()
        if not t_en or not any(ch.isalpha() for ch in t_en):
            continue
        k_en = _norm_en_key(t_en)
        if k_en in keep_en_keys:
            continue
        if not t_pt:
            untranslated.append({
                "index": idx,
                "page": item.get("page"),
                "title_en": t_en,
                "title_pt_br": "",
                "reason": "empty_title_pt_br",
            })
            continue
        if _norm_en_key(t_pt) == k_en:
            has_en_struct_word = bool(re.match(r"^(?:part|chapter|appendix|section)\s+\w+", t_en, re.IGNORECASE))
            is_std_en = k_en in _STANDARD_TOC_BOOKMARKS_PT
            res_hit = detect_residual_english(t_en, t_pt, keep_in_english=keep_en)
            if has_en_struct_word or is_std_en or res_hit is not None:
                untranslated.append({
                    "index": idx,
                    "page": item.get("page"),
                    "title_en": t_en,
                    "title_pt_br": t_pt,
                    "reason": "english_echo_in_bookmark",
                })

    return {
        "has_toc": True,
        "status": "PASSED" if not untranslated else "FAILED",
        "total_bookmarks": len(toc_entries),
        "untranslated_bookmarks_count": len(untranslated),
        "untranslated_bookmarks": untranslated,
    }
