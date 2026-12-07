"""
Harmonizador Terminológico Intra-Livro (EN -> PT-BR):
Audita e padroniza a consistência de tradução de termos técnicos recorrentes
ao longo de todos os capítulos e lotes do livro traduzido.
"""
import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List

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
    blocks = load_all_project_blocks(book_id)

    occ_by_src: Dict[str, Counter] = defaultdict(Counter)
    display_src_map: Dict[str, str] = {}

    for b in blocks:
        trn_raw = (b.get("translated_text") or "").strip()
        if not trn_raw or trn_raw in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
            continue
        if "<" in (b.get("source_text") or "") or "<" in trn_raw:
            continue
        src_clean = _clean_term(b.get("source_text") or "")
        trn_clean = _clean_term(trn_raw)
        if not src_clean or not trn_clean:
            continue
        words = src_clean.split()
        if not (1 <= len(words) <= 4) or len(src_clean) < 4 or len(src_clean) > 42:
            continue
        if any(ch.isdigit() for ch in src_clean):
            continue
        key = src_clean.lower()
        display_src_map.setdefault(key, src_clean)
        occ_by_src[key][trn_clean] += 1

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

    harmonized_count = 0
    if auto_harmonize and canonical_map and batches_dir.exists():
        for bp in sorted(batches_dir.glob("batch_*.json")):
            bdata = json.loads(bp.read_text(encoding="utf-8"))
            blks = bdata.get("blocks", [])
            by_page: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for b in blks:
                by_page[int(b.get("page", 1))].append(b)
            changed = False
            for b in blks:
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
                    # Preserva o padrão de capitalização original do bloco (ALL CAPS, inicial maiúscula ou minúscula)
                    if t_clean.isupper() and len(t_clean) >= 2:
                        aligned_canon = canon.upper()
                    elif t_clean and t_clean[0].isupper() and canon and canon[0].islower():
                        aligned_canon = canon[0].upper() + canon[1:]
                    elif t_clean and t_clean[0].islower() and canon and canon[0].isupper() and not canon.isupper():
                        aligned_canon = canon[0].lower() + canon[1:]
                    else:
                        aligned_canon = canon
                    b["translated_text"] = aligned_canon
                    harmonized_count += 1
                    changed = True
            if changed:
                bp.write_text(json.dumps(bdata, indent=2, ensure_ascii=False), encoding="utf-8")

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
        "similar_term_clusters_count": len(similar_term_clusters),
        "similar_term_clusters": similar_term_clusters[:20],
        "divergences": divergences[:30],
    }
