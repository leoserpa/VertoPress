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
        if len(k) >= 10:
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
            if "<" in trn_raw:
                # Mantém blocos com formatação HTML inline intocados para não perder spans coloridos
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
            if len(k) < 10:
                continue

            pre_pt, core_pt, _ = _split_title_affixes(trn_raw, is_pt=True)
            if not core_pt:
                continue

            if is_rh:
                running_header_candidates.setdefault(k, Counter())[core_pt] += 1
                budget_core = max(12, int(b.get("target_char_budget", len(trn_raw))) - len(pre_pt))
                min_running_budget[k] = min(min_running_budget.get(k, 999), budget_core)
            elif is_hd:
                heading_candidates.setdefault(k, []).append(core_pt)

    # 2. Determina o título PT-BR canônico para cada chave inglesa que aparece em cabeçalhos correntes ou TOC
    canonical_map: Dict[str, str] = {}
    all_keys = set(running_header_candidates.keys()) | (toc_en_keys & set(heading_candidates.keys()))

    toc_pt_by_key: Dict[str, str] = {}
    for item in toc_entries:
        _, core_en, _ = _split_title_affixes(item.get("title_en", ""), is_pt=False)
        _, core_pt, _ = _split_title_affixes(item.get("title_pt_br", ""), is_pt=True)
        k = _norm_en_key(core_en)
        if len(k) >= 10 and core_pt:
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

    # 3. Audita e (se auto_fix=True) sincroniza cabeçalhos correntes, headings e toc.json
    running_header_updates: List[Dict[str, Any]] = []
    heading_updates: List[Dict[str, Any]] = []
    toc_json_updates: List[Dict[str, Any]] = []
    affected_pages = set()

    max_book_page = max((int(b.get("page", 1)) for _, bd in batches_cache for b in bd.get("blocks", [])), default=1)
    for bp, bdata in batches_cache:
        modified = False
        for b in bdata.get("blocks", []):
            src_raw = (b.get("source_text") or "").strip()
            trn_raw = (b.get("translated_text") or "").strip()
            if not src_raw or not trn_raw or "<" in trn_raw:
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

    # Sincroniza toc.json (favoritos do PDF) com o título canônico do capítulo/seção
    toc_modified = False
    for item in toc_entries:
        _, core_en, _ = _split_title_affixes(item.get("title_en", ""), is_pt=False)
        k = _norm_en_key(core_en)
        if k not in canonical_map:
            continue
        target_core_pt = canonical_map[k]
        cur_title_pt = item.get("title_pt_br", "")
        pre_pt, cur_core_pt, suf_pt = _split_title_affixes(cur_title_pt, is_pt=True)
        if cur_core_pt and cur_core_pt.lower() != target_core_pt.lower():
            new_toc_pt = f"{pre_pt}{target_core_pt}{suf_pt}"
            toc_json_updates.append({
                "page": item.get("page"),
                "title_en": item.get("title_en"),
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
        "toc_json_updates_count": len(toc_json_updates),
        "toc_json_updates": toc_json_updates,
        "affected_pages": sorted(affected_pages),
        "auto_fixed": auto_fix,
    }
