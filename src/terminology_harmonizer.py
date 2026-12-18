"""
Harmonizador Terminológico Intra-Livro (EN -> PT-BR):
Audita e padroniza a consistência de tradução de termos técnicos recorrentes
ao longo de todos os capítulos e lotes do livro traduzido.
"""
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import WORK_DIR
from .pdf_builder import load_all_project_blocks

_STRIP_TAGS_RE = re.compile(r"<[^>]+>")
_CONTINUATION_PREFIX_RE = re.compile(
    r"^(?:de|do|da|dos|das|e|ou|a|ao|à|em|no|na|nos|nas|para|p/|por|com|que|se)\s+",
    re.IGNORECASE,
)


def _clean_term(raw: str) -> str:
    txt = _STRIP_TAGS_RE.sub("", raw or "").replace("\u00a0", " ").replace("\u00ad", "").strip()
    txt = re.sub(r"^[•■●\-–—\s]+", "", txt).strip()
    return " ".join(txt.split())


def _is_fragment_or_abbrev(text: str) -> bool:
    """Identifica abreviações de caixa estreita ('Entr.', 'Classific.') ou fragmentos de continuação ('de instruções')."""
    t = text.strip()
    if not t:
        return True
    if t.endswith(".") and len(t) <= 14:
        return True
    if _CONTINUATION_PREFIX_RE.match(t):
        return True
    return False


def _has_vertical_split_neighbor(block: Dict[str, Any], page_blocks: List[Dict[str, Any]]) -> bool:
    """Verifica se o bloco faz parte de um rótulo multi-linha dividido em blocos empilhados (ex: 'Instruction' / 'Fine-tuning')."""
    bx0, by0, bx1, by1 = block["bbox"]
    for other in page_blocks:
        if other is block:
            continue
        ox0, oy0, ox1, oy1 = other["bbox"]
        h_ov = min(bx1, ox1) - max(bx0, ox0)
        if h_ov <= 4.0:
            continue
        v_gap = min(abs(by0 - oy1), abs(oy0 - by1))
        if v_gap <= 6.5:
            return True
    return False


def analyze_terminology_consistency(
    book_id: str,
    auto_harmonize: bool = False,
) -> Dict[str, Any]:
    """
    Varre todos os blocos curtos (rótulos de diagrama, cabeçalhos e termos técnicos de 1 a 4 palavras)
    que aparecem 2+ vezes no livro original em inglês e verifica se a tradução em PT-BR é uniforme.
    Se `auto_harmonize=True`, padroniza ocorrências minoritárias pela tradução canônica mais frequente.
    """
    project_dir = WORK_DIR / book_id
    batches_dir = project_dir / "batches"
    im_path = project_dir / "images" / "images_manifest.json"
    blocks = load_all_project_blocks(book_id)

    occ_by_src: Dict[str, Counter] = defaultdict(Counter)
    display_src_map: Dict[str, str] = {}

    def _collect_term_pair(src_raw_val: str, trn_raw_val: str) -> None:
        trn_s = (trn_raw_val or "").strip()
        src_s = (src_raw_val or "").strip()
        if not trn_s or trn_s in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
            return
        if "<" in src_s or "<" in trn_s:
            return
        src_clean = _clean_term(src_s)
        trn_clean = _clean_term(trn_s)
        if not src_clean or not trn_clean:
            return
        words = src_clean.split()
        if not (1 <= len(words) <= 4) or len(src_clean) < 4 or len(src_clean) > 42:
            return
        if any(ch.isdigit() for ch in src_clean):
            return
        key = src_clean.lower()
        display_src_map.setdefault(key, src_clean)
        occ_by_src[key][trn_clean] += 1

    for b in blocks:
        if b.get("skip_redact"):
            continue
        _collect_term_pair(str(b.get("source_text") or ""), str(b.get("translated_text") or ""))

    im_data: Dict[str, Any] = {}
    if im_path.is_file():
        try:
            im_data = json.loads(im_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            im_data = {}
        for img_entry in im_data.get("images", []):
            if not img_entry.get("has_translatable_text") or img_entry.get("skip_image"):
                continue
            for reg in img_entry.get("regions", []):
                if reg.get("skip_region") or reg.get("erase_only"):
                    continue
                _collect_term_pair(str(reg.get("source_text") or ""), str(reg.get("translated_text") or ""))

    divergences: List[Dict[str, Any]] = []
    canonical_map: Dict[str, str] = {}
    for key, counter in sorted(occ_by_src.items()):
        total_occ = sum(counter.values())
        if total_occ < 2:
            continue
        distinct_lower = {k.lower(): k for k in counter.keys()}
        if len(distinct_lower) <= 1:
            continue
        # Prefere uma tradução canônica completa (nunca abreviações como 'Entr.' nem fragmentos como 'de instruções')
        ranked = counter.most_common()
        full_candidates = [(t, c) for t, c in ranked if not _is_fragment_or_abbrev(t)]
        if not full_candidates:
            continue
        most_common_trn, _ = full_candidates[0]
        canonical_map[key] = most_common_trn
        divergences.append({
            "source_term": display_src_map[key],
            "total_occurrences": total_occ,
            "canonical_pt_br": most_common_trn,
            "variants": dict(ranked),
        })

    def _align_capitalization(t_clean_val: str, canon_val: str) -> str:
        if t_clean_val.isupper() and len(t_clean_val) >= 2:
            return canon_val.upper()
        if t_clean_val and t_clean_val[0].isupper() and canon_val and canon_val[0].islower():
            return canon_val[0].upper() + canon_val[1:]
        if t_clean_val and t_clean_val[0].islower() and canon_val and canon_val[0].isupper() and not canon_val.isupper():
            return canon_val[0].lower() + canon_val[1:]
        return canon_val

    harmonized_count = 0
    harmonized_img_count = 0
    if auto_harmonize and canonical_map and batches_dir.exists():
        for bp in sorted(batches_dir.glob("batch_*.json")):
            bdata = json.loads(bp.read_text(encoding="utf-8"))
            blks = bdata.get("blocks", [])
            by_page: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for b in blks:
                by_page[int(b.get("page", 1))].append(b)
            changed = False
            for b in blks:
                if b.get("skip_redact"):
                    continue
                trn_raw = (b.get("translated_text") or "").strip()
                if not trn_raw or "<" in (b.get("source_text") or "") or "<" in trn_raw:
                    continue
                s_clean = _clean_term(b.get("source_text") or "")
                t_clean = _clean_term(trn_raw)
                key = s_clean.lower()
                if key in canonical_map:
                    canon = canonical_map[key]
                    if t_clean.lower() == canon.lower():
                        continue
                    # Jamais sobrescreve linha de legenda/diagrama dividida em blocos empilhados ou abreviação proposital
                    if _has_vertical_split_neighbor(b, by_page[int(b.get("page", 1))]):
                        continue
                    if _is_fragment_or_abbrev(t_clean):
                        continue
                    budget = int(b.get("target_char_budget") or len(t_clean))
                    if len(canon) > max(len(t_clean) + 4, budget + 6):
                        continue
                    b["translated_text"] = _align_capitalization(t_clean, canon)
                    harmonized_count += 1
                    changed = True
            if changed:
                bp.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

    if auto_harmonize and canonical_map and im_path.is_file() and im_data:
        im_changed = False
        for img_entry in im_data.get("images", []):
            if not img_entry.get("has_translatable_text") or img_entry.get("skip_image"):
                continue
            for reg in img_entry.get("regions", []):
                if reg.get("skip_region") or reg.get("erase_only"):
                    continue
                src_r = str(reg.get("source_text") or "").strip()
                trn_r = str(reg.get("translated_text") or "").strip()
                if not trn_r or "<" in src_r or "<" in trn_r:
                    continue
                s_clean = _clean_term(src_r)
                t_clean = _clean_term(trn_r)
                key = s_clean.lower()
                if key not in canonical_map:
                    continue
                canon = canonical_map[key]
                if t_clean.lower() == canon.lower() or _is_fragment_or_abbrev(t_clean):
                    continue
                max_img_chars = max(len(t_clean) + 4, int(len(s_clean) * 1.30) + 4)
                if len(canon) > max_img_chars:
                    continue
                reg["translated_text"] = _align_capitalization(t_clean, canon)
                harmonized_img_count += 1
                im_changed = True
        if im_changed:
            im_path.write_text(json.dumps(im_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Agrupa termos em inglês quase idênticos (via rapidfuzz >= 88%) cujas traduções canônicas divergem
    similar_term_clusters: List[Dict[str, Any]] = []
    try:
        from rapidfuzz import fuzz as _rf_fuzz
    except Exception:
        _rf_fuzz = None

    canon_per_key: Dict[str, str] = {}
    for key, counter in occ_by_src.items():
        ranked = counter.most_common()
        full_c = [(t, c) for t, c in ranked if not _is_fragment_or_abbrev(t)]
        if full_c:
            canon_per_key[key] = full_c[0][0]

    sorted_keys = sorted(canon_per_key.keys())
    # Agrupa todos os pares divergentes de termos semelhantes via grafo de componentes conectados
    adj: Dict[str, set] = defaultdict(set)
    for i, k1 in enumerate(sorted_keys):
        if len(k1) < 6:
            continue
        for k2 in sorted_keys[i + 1 :]:
            if abs(len(k1) - len(k2)) > 4:
                continue
            if _rf_fuzz is not None:
                sim_en = float(_rf_fuzz.ratio(k1, k2))
            else:
                from difflib import SequenceMatcher

                sim_en = SequenceMatcher(None, k1, k2).ratio() * 100.0
            if sim_en < 88.0:
                continue
            if _rf_fuzz is not None:
                sim_pt = float(_rf_fuzz.ratio(canon_per_key[k1].lower(), canon_per_key[k2].lower()))
            else:
                from difflib import SequenceMatcher

                sim_pt = SequenceMatcher(None, canon_per_key[k1].lower(), canon_per_key[k2].lower()).ratio() * 100.0
            if sim_pt < 72.0:
                adj[k1].add(k2)
                adj[k2].add(k1)

    visited_sim = set()
    for node in sorted(adj.keys()):
        if node in visited_sim:
            continue
        comp: List[str] = []
        stack = [node]
        visited_sim.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited_sim:
                    visited_sim.add(nxt)
                    stack.append(nxt)
        if len(comp) > 1:
            similar_term_clusters.append({
                "terms": {display_src_map[k]: canon_per_key[k] for k in sorted(comp)},
            })

    return {
        "book_id": book_id,
        "recurring_terms_analyzed": sum(1 for c in occ_by_src.values() if sum(c.values()) >= 2),
        "divergent_terms_count": len(divergences),
        "harmonized_blocks_count": harmonized_count,
        "harmonized_image_regions_count": harmonized_img_count,
        "similar_term_clusters_count": len(similar_term_clusters),
        "similar_term_clusters": similar_term_clusters[:20],
        "divergences": divergences[:30],
    }


_CROSS_CHAP_SKIP_TYPES = frozenset({"CODE", "CODE_BLOCK", "CODE_BLOCK_LOCKED", "CODE_COMMENT", "MATH_BLOCK", "SKIP"})


def _strip_accents_lower(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def _pt_word_family_stem(word: str) -> str:
    w = _strip_accents_lower(word).strip(".,;:!?()[]\"'")
    if len(w) <= 3:
        return w
    if w.endswith("coes") and len(w) >= 6:
        return w[:-4] + "c"
    if w.endswith("cao") and len(w) >= 5:
        return w[:-3] + "c"
    if w.endswith("oes") and len(w) >= 5:
        return w[:-3] + "o"
    if w.endswith("aes") and len(w) >= 5:
        return w[:-3] + "a"
    if w.endswith("eis") and len(w) >= 5:
        return w[:-3] + "el"
    if w.endswith("ais") and len(w) >= 5:
        return w[:-3] + "al"
    if w.endswith("is") and len(w) >= 5:
        return w[:-2] + "il"
    if w.endswith("es") and len(w) >= 5 and w[-3] in "rnzs":
        return w[:-2]
    if w.endswith("s") and len(w) >= 4:
        w = w[:-1]
    if len(w) >= 5 and w[-1] in "oa":
        w = w[:-1]
    return w


def _pt_variant_family_key(phrase: str) -> str:
    """Normaliza flexões de plural/gênero PT-BR para agrupar variantes equivalentes na mesma família lexical."""
    toks = [t for t in re.split(r"\s+", (phrase or "").strip()) if t]
    return " ".join(_pt_word_family_stem(t) for t in toks)


def _resolve_chapter_label_for_page(page_num: int, chapter_starts: List[Tuple[int, str]]) -> str:
    active = chapter_starts[0][1]
    for start_p, label in chapter_starts:
        if start_p <= page_num:
            active = label
        else:
            break
    return active


def audit_cross_chapter_terminology(
    book_id: str,
    *,
    blocks: Optional[List[Dict[str, Any]]] = None,
    glossary: Optional[Dict[str, Any]] = None,
    toc_items: Optional[List[Dict[str, Any]]] = None,
    work_dir: Optional[Path] = None,
    min_chapters: int = 2,
    min_total_occurrences: int = 3,
) -> Dict[str, Any]:
    """
    Audita a consistência terminológica na PROSA entre capítulos distintos do livro:
    1. `variant_drifts`: termos do glossário com múltiplas variantes permitidas em que um
       capítulo adota predominantemente uma variante (ex.: 'implantação') e outro capítulo
       muda para outra família lexical (ex.: 'deploy'), ignorando flexões de singular/plural.
    2. `keep_in_english_drifts`: termos de `keep_in_english` mantidos em inglês em pelo menos
       um capítulo (`>= 2` ocorrências) mas predominantemente traduzidos em outro capítulo.
    """
    from .glossary_enforcer import (
        _PROTECTED_C_OR_M_ONLY_RE,
        _pt_phrase_matches,
        _source_mentions_term,
        build_or_load_glossary,
    )

    base_dir = Path(work_dir) if work_dir is not None else WORK_DIR
    project_dir = base_dir / book_id
    if blocks is not None:
        all_blocks = blocks
    elif work_dir is not None:
        all_blocks = []
        bdir_local = project_dir / "batches"
        if bdir_local.is_dir():
            for bp in sorted(bdir_local.glob("batch_*.json")):
                try:
                    bd = json.loads(bp.read_text(encoding="utf-8"))
                    all_blocks.extend(bd.get("blocks", []))
                except (OSError, json.JSONDecodeError):
                    continue
    else:
        all_blocks = load_all_project_blocks(book_id)
    if not all_blocks:
        return {
            "book_id": book_id,
            "chapters_analyzed": 0,
            "terms_checked": 0,
            "variant_drifts": [],
            "keep_in_english_drifts": [],
            "total_drifts_count": 0,
        }

    gl = glossary if glossary is not None else (build_or_load_glossary(project_dir) if project_dir.is_dir() else {})
    if toc_items is None:
        toc_path = project_dir / "toc.json"
        toc_items = []
        if toc_path.is_file():
            try:
                loaded_toc = json.loads(toc_path.read_text(encoding="utf-8"))
                if isinstance(loaded_toc, list):
                    toc_items = loaded_toc
            except (OSError, json.JSONDecodeError):
                toc_items = []

    chapter_starts: List[Tuple[int, str]] = []
    seen_start_pages: set = set()
    for item in toc_items or []:
        if not isinstance(item, dict):
            continue
        try:
            lvl = int(item.get("level") or 1)
            p_start = int(item.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if lvl != 1 or p_start <= 0 or p_start in seen_start_pages:
            continue
        label = str(item.get("title_pt_br") or item.get("title_en") or f"Capítulo (p.{p_start})").strip()
        if label:
            seen_start_pages.add(p_start)
            chapter_starts.append((p_start, label))
    chapter_starts.sort(key=lambda x: x[0])

    # Coleta blocos elegíveis de prosa/título/legenda com seu capítulo atribuído
    eligible_blocks: List[Tuple[Dict[str, Any], str, str, str]] = []
    chapters_seen: set = set()
    for blk in all_blocks:
        if blk.get("skip_redact") or blk.get("type", "PROSE") in _CROSS_CHAP_SKIP_TYPES:
            continue
        src = str(blk.get("source_text") or "").strip()
        trn = str(blk.get("translated_text") or "").strip()
        if not src or not trn or trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
            continue
        if len(chapter_starts) >= 2:
            chap = _resolve_chapter_label_for_page(int(blk.get("page") or 1), chapter_starts)
        else:
            chap = str(blk.get("chapter") or "").strip()
        if not chap:
            continue
        trn_no_cm = _PROTECTED_C_OR_M_ONLY_RE.sub(" ", trn)
        clean_trn = " ".join(html.unescape(_STRIP_TAGS_RE.sub(" ", trn_no_cm)).split()).strip()
        if not clean_trn:
            continue
        chapters_seen.add(chap)
        eligible_blocks.append((blk, chap, src, clean_trn))

    if len(chapters_seen) < max(2, min_chapters):
        return {
            "book_id": book_id,
            "chapters_analyzed": len(chapters_seen),
            "terms_checked": 0,
            "variant_drifts": [],
            "keep_in_english_drifts": [],
            "total_drifts_count": 0,
        }

    # Monta famílias de variantes permitidas para cada termo EN do glossário
    term_families: Dict[str, Dict[str, List[str]]] = {}
    term_family_display: Dict[str, Dict[str, str]] = {}

    def _register_term_variants(term_en_raw: str, variants: List[str]) -> None:
        t_en = str(term_en_raw or "").strip()
        if len(t_en) < 4:
            return
        t_low = t_en.lower()
        fam_map: Dict[str, List[str]] = term_families.setdefault(t_low, {})
        disp_map: Dict[str, str] = term_family_display.setdefault(t_low, {})
        for v in variants:
            v_clean = str(v or "").strip()
            if not v_clean:
                continue
            fk = _pt_variant_family_key(v_clean)
            if not fk:
                continue
            fam_map.setdefault(fk, [])
            if v_clean not in fam_map[fk]:
                fam_map[fk].append(v_clean)
            disp_map.setdefault(fk, v_clean)

    for term_en, val in (gl.get("terms") or {}).items():
        if isinstance(val, str) and val.strip():
            _register_term_variants(term_en, [p.strip() for p in val.split("/") if p.strip()])
        elif isinstance(val, dict) and val.get("canonical_pt_br"):
            canon = str(val["canonical_pt_br"]).strip()
            allowed = [str(x).strip() for x in (val.get("allowed_pt_br") or [canon]) if str(x).strip()]
            if canon not in allowed:
                allowed.insert(0, canon)
            _register_term_variants(term_en, allowed)

    for term_en, rule in (gl.get("enforced_translations") or {}).items():
        if not isinstance(rule, dict):
            continue
        canon = str(rule.get("canonical_pt_br") or "").strip()
        if not canon:
            continue
        allowed = [str(x).strip() for x in (rule.get("allowed_pt_br") or [canon]) if str(x).strip()]
        if canon not in allowed:
            allowed.insert(0, canon)
        _register_term_variants(term_en, allowed)

    multi_family_terms = {t: fams for t, fams in term_families.items() if len(fams) >= 2}
    keep_en_terms = sorted({
        str(t).strip().lower()
        for t in (gl.get("keep_in_english") or [])
        if len(str(t).strip()) >= 4 and str(t).strip().lower() not in multi_family_terms
    })

    # Track A: divergência entre famílias de tradução por capítulo
    per_term_chap_counts: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    per_term_occ_blocks: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Track B: consistência de keep_in_english por capítulo
    keep_chap_counts: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    keep_translated_blocks: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for blk, chap, src, clean_trn in eligible_blocks:
        for term_en, fam_map in multi_family_terms.items():
            if not _source_mentions_term(src, term_en):
                continue
            matched_fams: List[Tuple[int, str]] = []
            for fk, phrases in fam_map.items():
                best_len = 0
                for ph in phrases:
                    if _pt_phrase_matches(clean_trn, ph):
                        best_len = max(best_len, len(ph))
                if best_len > 0:
                    matched_fams.append((best_len, fk))
            if not matched_fams:
                continue
            matched_fams.sort(key=lambda item: (-item[0], item[1]))
            chosen_fk = matched_fams[0][1]
            per_term_chap_counts[term_en][chap][chosen_fk] += 1
            per_term_occ_blocks[term_en].append({
                "id": blk.get("id", ""),
                "page": blk.get("page"),
                "chapter": chap,
                "family": chosen_fk,
                "used_variant": term_family_display[term_en][chosen_fk],
            })

        for term_en in keep_en_terms:
            if not _source_mentions_term(src, term_en):
                continue
            if _source_mentions_term(clean_trn, term_en):
                keep_chap_counts[term_en][chap]["kept"] += 1
            else:
                keep_chap_counts[term_en][chap]["translated_away"] += 1
                keep_translated_blocks[term_en].append({
                    "id": blk.get("id", ""),
                    "page": blk.get("page"),
                    "chapter": chap,
                })

    variant_drifts: List[Dict[str, Any]] = []
    for term_en, chap_map in sorted(per_term_chap_counts.items()):
        if len(chap_map) < min_chapters:
            continue
        global_counts: Counter = Counter()
        for c_fams in chap_map.values():
            global_counts.update(c_fams)
        total_occ = sum(global_counts.values())
        if total_occ < min_total_occurrences:
            continue
        rec_fk, rec_cnt = sorted(global_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        minority_total = total_occ - rec_cnt
        if minority_total < 2:
            continue

        dominant_by_chapter: Dict[str, str] = {}
        chapter_breakdown: Dict[str, Dict[str, int]] = {}
        for chap, c_fams in sorted(chap_map.items()):
            ranked_ch = sorted(c_fams.items(), key=lambda kv: (-kv[1], 0 if kv[0] == rec_fk else 1, kv[0]))
            dom_fk = ranked_ch[0][0]
            dominant_by_chapter[chap] = term_family_display[term_en][dom_fk]
            chapter_breakdown[chap] = {
                term_family_display[term_en][fk]: cnt for fk, cnt in ranked_ch
            }
        distinct_doms = set(dominant_by_chapter.values())
        if len(distinct_doms) < 2:
            continue
        rec_disp = term_family_display[term_en][rec_fk]
        minority_blocks = [
            {k: v for k, v in ob.items() if k != "family"}
            for ob in per_term_occ_blocks[term_en]
            if ob["family"] != rec_fk
        ]
        variant_drifts.append({
            "term_en": term_en,
            "kind": "cross_chapter_variant_drift",
            "recommended_pt_br": rec_disp,
            "total_occurrences": total_occ,
            "dominant_by_chapter": dominant_by_chapter,
            "chapter_breakdown": chapter_breakdown,
            "minority_blocks": minority_blocks[:15],
        })

    keep_in_english_drifts: List[Dict[str, Any]] = []
    for term_en, chap_map in sorted(keep_chap_counts.items()):
        if len(chap_map) < min_chapters:
            continue
        kept_chaps: Dict[str, int] = {}
        trans_chaps: Dict[str, int] = {}
        for chap, c_stat in sorted(chap_map.items()):
            k_cnt = int(c_stat.get("kept", 0))
            t_cnt = int(c_stat.get("translated_away", 0))
            if k_cnt >= 2 and k_cnt > t_cnt:
                kept_chaps[chap] = k_cnt
            elif t_cnt >= 2 and t_cnt > k_cnt:
                trans_chaps[chap] = t_cnt
        if kept_chaps and trans_chaps:
            keep_in_english_drifts.append({
                "term_en": term_en,
                "kind": "keep_in_english_inconsistency",
                "recommended_pt_br": term_en,
                "kept_chapters": kept_chaps,
                "translated_away_chapters": trans_chaps,
                "sample_blocks": keep_translated_blocks[term_en][:15],
            })

    return {
        "book_id": book_id,
        "chapters_analyzed": len(chapters_seen),
        "terms_checked": len(multi_family_terms) + len(keep_en_terms),
        "variant_drifts": variant_drifts[:30],
        "keep_in_english_drifts": keep_in_english_drifts[:30],
        "total_drifts_count": len(variant_drifts) + len(keep_in_english_drifts),
    }
