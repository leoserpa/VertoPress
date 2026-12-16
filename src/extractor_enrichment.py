"""
Enriquecimento semântico, extração de glossário de domínio, costura entre páginas/colunas
e particionamento coeso em lotes JSON com `batch_context`.
"""
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    DEFAULT_BATCH_MAX_BLOCKS,
    DEFAULT_BATCH_MAX_CHARS,
)


_PROTECTED_SPAN_RE = re.compile(
    r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
    re.IGNORECASE | re.DOTALL,
)
_YAKE_VALID_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z\-]{1,}$")


def _extract_yake_keyphrases(
    clean_segments: List[str],
    stop_words: set,
    top_k: int = 35,
    max_corpus_chars: int = 120_000,
) -> List[Tuple[str, int]]:
    """
    Extrai expressões técnicas compostas (2 a 3 palavras) via `yake` (estatístico, 100% CPU/Python puro).
    Retorna lista de `(termo_normalizado, ocorrencias)` ou `[]` em fallback gracioso caso `yake` não esteja instalado.
    """
    if not clean_segments:
        return []
    try:
        import yake  # type: ignore
    except Exception:
        return []

    full_text = "\n".join(clean_segments)
    if len(full_text) < 200:
        return []

    # Amostragem uniforme do início ao fim do livro para manter <0.5s em CPUs leves (Core i3)
    if len(full_text) > max_corpus_chars:
        step_by_count = max(1, len(clean_segments) // max(1, min(len(clean_segments), 600)))
        step_by_chars = max(1, (len(full_text) + max_corpus_chars - 1) // max_corpus_chars)
        step = max(step_by_count, step_by_chars)
        sampled = clean_segments[::step]
        sample_text = "\n".join(sampled)[:max_corpus_chars]
    else:
        sample_text = full_text

    try:
        extractor = yake.KeywordExtractor(lan="en", n=3, dedupLim=0.7, top=top_k * 2, features=None)
        raw_kws = extractor.extract_keywords(sample_text) or []
    except Exception:
        return []

    full_low = full_text.lower()
    results: List[Tuple[str, int]] = []
    seen: set = set()
    for phrase, _score in raw_kws:
        norm = " ".join(str(phrase or "").strip().split()).lower()
        if not norm or norm in seen:
            continue
        toks = norm.split()
        if not (2 <= len(toks) <= 3):
            continue
        if not all(_YAKE_VALID_TOKEN_RE.match(t) for t in toks):
            continue
        if toks[0] in stop_words or toks[-1] in stop_words:
            continue
        if norm.startswith(("figure ", "table ", "chapter ", "section ", "listing ")):
            continue
        occ = len(re.findall(rf"\b{re.escape(norm)}\b", full_low))
        if occ >= 2:
            seen.add(norm)
            results.append((norm, occ))
            if len(results) >= top_k:
                break
    return results


def _extract_candidate_terms(blocks: List[Dict[str, Any]], top_n: int = 80) -> List[Dict[str, Any]]:
    """
    Identifica termos técnicos recorrentes de qualquer domínio (Engenharia, Direito, Medicina,
    Finanças, IA, Física, etc.) para auxiliar na construção automática do Glossário Técnico PT-BR:
    1. Expansões de siglas no padrão `Full Term (ACR)` (ex: `Large Language Model (LLM)`).
    2. Conceitos recorrentes destacados em itálico (`<i>...</i>`) ou negrito (`<b>...</b>`).
    3. Expressões compostas estatísticas (2–3 palavras) via `yake` (com fallback gracioso).
    4. Bigramas técnicos frequentes fora de stopwords.
    """
    phrase_counter: Counter = Counter()
    term_kinds: Dict[str, str] = {}
    clean_segments: List[str] = []
    stop_words = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "all", "when", "can", "use",
        "used", "using", "into", "more", "other", "than", "then", "also", "these",
        "those", "such", "which", "where", "while", "will", "would", "could", "should",
        "figure", "table", "chapter", "section", "page", "example", "note", "warning",
    }

    italic_re = re.compile(r"<i>([A-Za-z][A-Za-z0-9\-\s]{2,36})</i>")
    bold_re = re.compile(r"<b>([A-Za-z][A-Za-z0-9\-\s]{2,36})</b>")
    acronym_re = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Za-z][a-z]+){1,4})\s*\(([A-Z]{2,6})\)")

    for b in blocks:
        if b.get("type") not in ("PROSE", "DIAGRAM_LABEL"):
            continue
        raw_src = str(b.get("source_text") or "")

        clean = re.sub(r"<[^>]+>", " ", raw_src)
        unprotected = re.sub(r"<[^>]+>", " ", _PROTECTED_SPAN_RE.sub(" ", raw_src))
        unprotected_norm = " ".join(unprotected.split())
        if len(unprotected_norm) >= 12:
            clean_segments.append(unprotected_norm)

        for full_term, acr in acronym_re.findall(clean):
            key = f"{full_term.strip()} ({acr.strip()})"
            phrase_counter[key] += 2
            term_kinds.setdefault(key, "acronym_definition")

        for it_match in italic_re.findall(raw_src):
            cand = " ".join(it_match.strip().split())
            cand_low = cand.lower()
            if len(cand) >= 4 and cand_low not in stop_words and not cand_low.startswith(("figure ", "table ", "chapter ", "section ")):
                phrase_counter[cand_low] += 1
                term_kinds.setdefault(cand_low, "italic_concept")

        for bd_match in bold_re.findall(raw_src):
            cand = " ".join(bd_match.strip().split())
            cand_low = cand.lower()
            if len(cand) >= 4 and len(cand.split()) <= 4 and cand_low not in stop_words and not cand_low.startswith(("figure ", "table ", "chapter ", "section ", "note", "warning", "tip")):
                phrase_counter[cand_low] += 1
                term_kinds.setdefault(cand_low, "bold_concept")

        words = re.findall(r"\b[A-Za-z][A-Za-z\-]{2,}\b", clean)
        lower_words = [w.lower() for w in words]
        for w1, w2 in zip(lower_words[:-1], lower_words[1:]):
            if w1 not in stop_words and w2 not in stop_words and len(w1) > 3 and len(w2) > 3:
                bg = f"{w1} {w2}"
                phrase_counter[bg] += 1
                term_kinds.setdefault(bg, "bigram")

    for term, occ in _extract_yake_keyphrases(clean_segments, stop_words=stop_words, top_k=min(40, top_n)):
        if occ > phrase_counter.get(term, 0):
            phrase_counter[term] = occ
        if term_kinds.get(term) in (None, "bigram"):
            term_kinds[term] = "yake_keyphrase"

    return [
        {
            "term_en": term,
            "occurrences": count,
            "kind": term_kinds.get(term, "bigram"),
            "suggested_pt_br": "",
        }
        for term, count in phrase_counter.most_common(top_n)
        if count >= 2
    ]


def _enrich_blocks_with_context_and_cross_page_stitch(all_blocks: List[Dict[str, Any]]) -> None:
    """
    Enriquece os blocos extraídos com:
    1. `context_hint`: seção ativa, legenda de figura/tabela da página e papel estrutural (`layout_role`).
    2. `cross_page_stitch`: costura semântica quando uma frase de corpo de texto termina no fim da coluna/página N
       sem pontuação final e continua no primeiro bloco de corpo da coluna/página seguinte.
    """
    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for b in all_blocks:
        by_page.setdefault(int(b["page"]), []).append(b)

    active_section = ""
    caption_re = re.compile(r"^(?:figure|fig\.|table|listing)\s+\d+(?:[.\-]\d+)?", re.IGNORECASE)
    heading_num_re = re.compile(r"^(?:chapter\s+\d+|part\s+\d+|\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE)

    for pnum in sorted(by_page.keys()):
        pblocks = by_page[pnum]
        page_captions: List[str] = []
        for b in pblocks:
            plain = re.sub(r"<[^>]+>", "", b.get("source_text", "")).strip()
            if caption_re.match(plain):
                page_captions.append(plain[:120])

        fig_ctx = page_captions[0] if page_captions else ""
        for b in pblocks:
            plain = re.sub(r"<[^>]+>", "", b.get("source_text", "")).strip()
            fsize = float(b.get("font_size", 10.0))
            btype = b.get("type", "PROSE")
            y0 = float(b["bbox"][1])

            is_running_header = (y0 < 44.0 and b.get("orig_line_count", 1) == 1 and fsize <= 9.5)
            is_heading = (
                not is_running_header
                and btype == "PROSE"
                and (fsize >= 11.8 or (b.get("bold") and heading_num_re.match(plain)))
                and len(plain) <= 110
            )
            if is_heading:
                active_section = plain[:100]
                layout_role = "heading"
            elif is_running_header:
                layout_role = "running_header"
            elif caption_re.match(plain):
                layout_role = "caption"
            elif btype == "DIAGRAM_LABEL":
                layout_role = "diagram_box"
            elif btype == "CODE_COMMENT":
                layout_role = "code_comment"
            elif btype == "FOOTNOTE":
                layout_role = "footnote"
            elif fsize <= 8.5 and (b["bbox"][2] - b["bbox"][0]) < 160.0:
                layout_role = "table_or_diagram_cell"
            else:
                layout_role = "body_prose"

            b["context_hint"] = {
                "section": active_section,
                "figure_caption": fig_ctx if btype == "DIAGRAM_LABEL" else "",
                "layout_role": layout_role,
            }

    terminal_punct = (".", "!", "?", ":", ";", "”", '"', "’", ")", "]")
    sorted_pages = sorted(by_page.keys())
    for pnum in sorted_pages:
        col1_body = [
            b for b in by_page[pnum]
            if b.get("column_index") == 1
            and b.get("context_hint", {}).get("layout_role") == "body_prose"
            and b.get("translated_text") != "[REMOVE_WATERMARK]"
        ]
        col2_body = [
            b for b in by_page[pnum]
            if b.get("column_index") == 2
            and b.get("context_hint", {}).get("layout_role") == "body_prose"
            and b.get("translated_text") != "[REMOVE_WATERMARK]"
        ]
        if col1_body and col2_body:
            c1_tail = col1_body[-1]
            c2_head = col2_body[0]
            c1_plain = re.sub(r"<[^>]+>", "", c1_tail.get("source_text", "")).strip()
            c2_plain = re.sub(r"<[^>]+>", "", c2_head.get("source_text", "")).strip()
            if (
                len(c1_plain) >= 15
                and len(c2_plain) >= 10
                and not c1_plain.endswith(terminal_punct)
                and not heading_num_re.match(c2_plain)
            ):
                t_sent = re.split(r"(?<=[.!?])\s+", c1_plain)[-1].strip()
                h_sent = re.split(r"(?<=[.!?])\s+", c2_plain)[0].strip()
                full_s = f"{t_sent} {h_sent}".strip()
                c1_tail["cross_page_stitch"] = {
                    "role": "sentence_start_on_prev_column",
                    "intra_page_column_stitch": True,
                    "continues_to_block_id": c2_head["id"],
                    "full_sentence_en": full_s,
                }
                c2_head["cross_page_stitch"] = {
                    "role": "sentence_end_on_next_column",
                    "intra_page_column_stitch": True,
                    "continued_from_block_id": c1_tail["id"],
                    "full_sentence_en": full_s,
                }

    for p_curr, p_next in zip(sorted_pages[:-1], sorted_pages[1:]):
        if p_next != p_curr + 1:
            continue
        curr_body = [
            b for b in by_page[p_curr]
            if b.get("context_hint", {}).get("layout_role") == "body_prose"
            and b.get("translated_text") != "[REMOVE_WATERMARK]"
            and float(b["bbox"][1]) > 48.0
        ]
        next_body = [
            b for b in by_page[p_next]
            if b.get("context_hint", {}).get("layout_role") == "body_prose"
            and b.get("translated_text") != "[REMOVE_WATERMARK]"
            and float(b["bbox"][1]) > 48.0
        ]
        if not curr_body or not next_body:
            continue
        tail_blk = curr_body[-1]
        head_blk = next_body[0]
        tail_plain = re.sub(r"<[^>]+>", "", tail_blk.get("source_text", "")).strip()
        head_plain = re.sub(r"<[^>]+>", "", head_blk.get("source_text", "")).strip()
        if (
            len(tail_plain) >= 20
            and len(head_plain) >= 10
            and not tail_plain.endswith(terminal_punct)
            and not heading_num_re.match(head_plain)
        ):
            tail_sent = re.split(r"(?<=[.!?])\s+", tail_plain)[-1].strip()
            head_sent = re.split(r"(?<=[.!?])\s+", head_plain)[0].strip()
            full_sentence = f"{tail_sent} {head_sent}".strip()
            tail_blk["cross_page_stitch"] = {
                "role": "sentence_start_on_prev_page",
                "continues_to_block_id": head_blk["id"],
                "full_sentence_en": full_sentence,
            }
            head_blk["cross_page_stitch"] = {
                "role": "sentence_end_on_next_page",
                "continued_from_block_id": tail_blk["id"],
                "full_sentence_en": full_sentence,
            }


def _save_batch(
    path: Path,
    batch_id: int,
    blocks: List[Dict[str, Any]],
    batch_context: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "batch_id": batch_id,
        "locale": "pt-BR",
        "instructions": (
            "Traduza cada 'source_text' para Português do Brasil (PT-BR) com qualidade de tradutor técnico profissional. "
            "Mantenha TODAS as tags inline (<c id=\"...\">...</c>, <m id=\"...\">...</m>, <b>...</b>, <i>...</i>) intactas. "
            "Não traduza o conteúdo interno das tags <c> (código) nem <m> (matemática). "
            "Preencha o campo 'translated_text' de cada bloco. Use 'batch_context' apenas como referência de continuidade (não traduza 'batch_context')."
        ),
    }
    if batch_context is not None:
        payload["batch_context"] = batch_context
    payload["blocks"] = blocks
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def partition_and_save_batches(
    all_blocks: List[Dict[str, Any]],
    batches_dir: Path,
    candidate_terms: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Particiona os blocos em lotes coesos por página (sem cortar diagramas/tabelas ao meio),
    anexa `batch_context` (continuidade anterior/próxima e termos de domínio) e grava `batch_NNN.json`.
    """
    for old_bf in batches_dir.glob("batch_*.json"):
        old_bf.unlink()

    blocks_by_page_order: Dict[int, List[Dict[str, Any]]] = {}
    for blk in all_blocks:
        blocks_by_page_order.setdefault(int(blk["page"]), []).append(blk)

    batches_queue: List[Tuple[int, str, List[Dict[str, Any]]]] = []
    curr_batch: List[Dict[str, Any]] = []
    curr_chars = 0
    batch_idx = 1

    for pnum in sorted(blocks_by_page_order.keys()):
        p_blocks = blocks_by_page_order[pnum]
        p_chars = sum(len(b["source_text"]) for b in p_blocks)
        p_ids = {b.get("id") for b in p_blocks if b.get("id")}
        has_active_stitch_to_p = any(
            isinstance(cb.get("cross_page_stitch"), dict)
            and cb["cross_page_stitch"].get("continues_to_block_id") in p_ids
            for cb in curr_batch
        )
        within_stitch_ceiling = (
            (len(curr_batch) + len(p_blocks)) <= int(DEFAULT_BATCH_MAX_BLOCKS * 1.45)
            and (curr_chars + p_chars) <= int(DEFAULT_BATCH_MAX_CHARS * 1.45)
        )
        if (
            curr_batch
            and not (has_active_stitch_to_p and within_stitch_ceiling)
            and (
                (len(curr_batch) + len(p_blocks)) > DEFAULT_BATCH_MAX_BLOCKS
                or (curr_chars + p_chars) > DEFAULT_BATCH_MAX_CHARS
            )
        ):
            batches_queue.append((batch_idx, f"batch_{batch_idx:03d}.json", list(curr_batch)))
            batch_idx += 1
            curr_batch = []
            curr_chars = 0

        curr_batch.extend(p_blocks)
        curr_chars += p_chars

    if curr_batch:
        batches_queue.append((batch_idx, f"batch_{batch_idx:03d}.json", list(curr_batch)))

    candidate_term_strings = [c["term_en"] for c in candidate_terms]

    def _preview_prose_blocks(blks: List[Dict[str, Any]], take_last: bool = False) -> List[str]:
        prose_texts: List[str] = []
        for blk in blks:
            if blk.get("type") != "PROSE":
                continue
            plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(blk.get("source_text") or ""))).strip()
            if len(plain) >= 12:
                prose_texts.append(plain[:300])
        return prose_texts[-2:] if take_last else prose_texts[:2]

    batches_meta: List[Dict[str, Any]] = []
    for qi, (b_id, b_file, b_blocks) in enumerate(batches_queue):
        prev_tail = _preview_prose_blocks(batches_queue[qi - 1][2], take_last=True) if qi > 0 else []
        next_head = _preview_prose_blocks(batches_queue[qi + 1][2], take_last=False) if (qi + 1) < len(batches_queue) else []
        batch_plain_lower = " ".join(
            re.sub(r"<[^>]+>", " ", str(blk.get("source_text") or "")).lower()
            for blk in b_blocks
        )
        domain_terms_in_batch = [
            term for term in candidate_term_strings
            if term.lower() in batch_plain_lower or term.split("(")[0].strip().lower() in batch_plain_lower
        ][:15]

        batch_ctx = {
            "prev_batch_tail": prev_tail,
            "next_batch_head": next_head,
            "domain_terms_in_batch": domain_terms_in_batch,
        }
        _save_batch(batches_dir / b_file, b_id, b_blocks, batch_context=batch_ctx)
        import hashlib
        src_digest = hashlib.sha256(
            json.dumps([[b.get("id"), b.get("source_text")] for b in b_blocks], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        batches_meta.append({
            "batch_id": b_id,
            "file": b_file,
            "block_count": len(b_blocks),
            "pages": sorted(list({b["page"] for b in b_blocks})),
            "source_batch_sha256": src_digest,
        })

    return batches_meta
