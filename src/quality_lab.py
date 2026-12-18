"""
Laboratório de Qualidade de Tradução (Wave 12):

1. **Registro de correções** (`work/<book_id>/corrections.jsonl`): toda vez que um bloco já aprovado muda de
   tradução (correção humana, do agente ou da revisão cruzada), o par `rejected -> chosen` é salvo.
   Esses pares viram casos difíceis do benchmark e um conjunto de preferências (formato DPO) para um
   eventual ajuste fino futuro.
2. **Benchmark Gold** com nota automática: amostra estratificada de segmentos aprovados (casos corrigidos
   primeiro), lote para tradução sem vazar a referência e pontuação com chrF++ (Popović 2015/2017),
   portões objetivos (tokens protegidos, números, eco em inglês, inglês residual, HTML) e detecção de regressão.
3. **Revisão cruzada entre modelos** (`work/<book_id>/review_queue.json`): exporta só os blocos suspeitos
   apontados pela fila MQM do `check-batch` para um segundo modelo revisar, e aplica as sugestões apenas
   quando passam nos mesmos portões objetivos.

Uso pela linha de comando (sem criar subcomandos novos na CLI principal):
    .venv/bin/python -m src.quality_lab benchmark-build --books livro_a livro_b --max 300
    .venv/bin/python -m src.quality_lab benchmark-score --candidate traducao.json --baseline relatorio_antigo.json
    .venv/bin/python -m src.quality_lab export-corrections
A revisão cruzada é exposta em `vertopress check-batch <book_id> <lotes> --export-review | --apply-review`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
import functools
import html
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import WORK_DIR
from .tm_store import _acquire_book_tm_lock, _atomic_write_json

_MARKERS = ("[REMOVE_WATERMARK]", "[REDACT_ONLY]")
_SKIP_TYPES = frozenset({"CODE", "CODE_BLOCK", "CODE_BLOCK_LOCKED", "MATH_BLOCK", "PAGE_NUM"})
_TAG_RE = re.compile(r"<[^>]+>")
_PROT_TAG_RE = re.compile(r"<(c|m)\s+id=[\"']([^\"']+)[\"']\s*>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_PROT_STRIP_RE = re.compile(r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>", re.IGNORECASE | re.DOTALL)
_ALPHA_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]{2,}")
_GUARD_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+(?:-[A-Za-zÀ-ÿ0-9]+)*")
_GUARD_STOPWORDS_PT = frozenset({
    "a", "as", "o", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "pelos", "pelas", "para",
    "com", "sem", "sob", "sobre", "entre", "ate", "até", "ao", "aos", "à", "às",
    "e", "ou", "mas", "que", "se", "como", "mais", "menos", "muito", "muita", "cada",
    "este", "esta", "estes", "estas", "esse", "essa", "esses", "essas", "isso", "isto",
    "aquele", "aquela", "ele", "ela", "eles", "elas", "seu", "sua", "seus", "suas",
    "nosso", "nossa", "nossos", "nossas", "ser", "estar", "ter", "foi", "são", "é",
    "não", "sim", "já", "também", "apenas", "quando", "onde", "qual", "quais",
})


def _plain(text: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", text or "")).split()).strip()


def _plain_unprotected(text: str) -> str:
    stripped = _PROT_STRIP_RE.sub(" ", text or "")
    return _plain(stripped)


def _norm_segment_key(text: str) -> str:
    return _plain(text).lower()


@functools.lru_cache(maxsize=512)
def _compile_guard_phrase_re(phrase: str) -> re.Pattern:
    tokens = [re.escape(t) for t in phrase.strip().split() if t]
    pat = r"(?<![A-Za-zÀ-ÿ0-9_])" + r"\s+".join(tokens) + r"(?![A-Za-zÀ-ÿ0-9_])"
    return re.compile(pat, re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------------------
# 1. Registro de correções e exportação de pares de preferência
# ---------------------------------------------------------------------------
def append_correction_records(book_id: str, records: Sequence[Dict[str, Any]]) -> int:
    """
    Acrescenta correções em `work/<book_id>/corrections.jsonl` (sob lock de arquivo), ignorando pares vazios,
    sem mudança real ou já registrados para o mesmo bloco `(block_id, rejected, chosen)`.
    """
    project_dir = WORK_DIR / book_id
    if not project_dir.is_dir() or not records:
        return 0
    path = project_dir / "corrections.jsonl"
    written = 0
    with _acquire_book_tm_lock(project_dir / ".corrections.lock"):
        seen = {
            (str(r.get("block_id") or ""), str(r.get("rejected") or ""), str(r.get("chosen") or ""))
            for r in _read_jsonl(path)
        }
        new_lines: List[str] = []
        for rec in records:
            rejected = str(rec.get("rejected") or "").strip()
            chosen = str(rec.get("chosen") or "").strip()
            if not rejected or not chosen or rejected == chosen or chosen in _MARKERS or rejected in _MARKERS:
                continue
            key = (str(rec.get("block_id") or ""), rejected, chosen)
            if key in seen:
                continue
            seen.add(key)
            new_lines.append(json.dumps({
                "ts": rec.get("ts") or _now_iso(),
                "book_id": book_id,
                "block_id": key[0],
                "page": rec.get("page"),
                "source_text": str(rec.get("source_text") or ""),
                "rejected": rejected,
                "chosen": chosen,
                "origin": str(rec.get("origin") or "manual"),
                "note": str(rec.get("note") or ""),
                "mqm_errors": list(rec.get("mqm_errors") or []),
            }, ensure_ascii=False))
        if new_lines:
            with path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(new_lines) + "\n")
            written = len(new_lines)
    return written


def _discover_books(book_ids: Optional[Sequence[str]]) -> List[str]:
    if book_ids:
        return [b for b in book_ids if (WORK_DIR / b).is_dir()]
    if not WORK_DIR.is_dir():
        return []
    return sorted(
        p.name for p in WORK_DIR.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "batches").is_dir()
    )


def export_corrections_dataset(
    out_path: Path,
    book_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Exporta todas as correções registradas como pares de preferência deduplicados
    (`prompt`, `chosen`, `rejected`), formato aceito por treinadores DPO/ORPO para ajuste fino futuro.
    """
    seen: set = set()
    pairs: List[Dict[str, Any]] = []
    origins: Counter = Counter()
    books: List[str] = []
    if book_ids:
        books = [b for b in book_ids if (WORK_DIR / b).is_dir()]
    elif WORK_DIR.is_dir():
        books = sorted(p.name for p in WORK_DIR.iterdir() if p.is_dir() and (p / "corrections.jsonl").is_file())
    for book in books:
        for rec in _read_jsonl(WORK_DIR / book / "corrections.jsonl"):
            src = str(rec.get("source_text") or "").strip()
            key = (src, str(rec.get("rejected") or ""), str(rec.get("chosen") or ""))
            if not src or not key[1] or not key[2] or key in seen:
                continue
            seen.add(key)
            origins[str(rec.get("origin") or "manual")] += 1
            pairs.append({
                "prompt": (
                    "Traduza do inglês para o português do Brasil (PT-BR), em padrão editorial técnico, "
                    "mantendo intactas as tags <c> e <m>:\n\n" + src
                ),
                "chosen": key[2],
                "rejected": key[1],
                "meta": {"book_id": book, "block_id": rec.get("block_id"), "origin": rec.get("origin")},
            })
    count = _write_jsonl(Path(out_path), pairs)
    return {"out_path": str(out_path), "pairs_count": count, "books": books, "origins": dict(origins)}


_GUARD_STOPWORDS_EN = frozenset({
    "a", "an", "the", "and", "or", "but", "for", "nor", "on", "at", "to", "from", "by",
    "in", "of", "with", "without", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "we", "you", "they", "their", "our",
    "can", "may", "will", "should", "must", "use", "using", "used", "into", "over", "each",
    "every", "all", "any", "not", "only", "when", "where", "which", "who", "how", "more",
})


def _extract_en_content_cues(source_text: str) -> set:
    plain_src = _plain_unprotected(source_text)
    return {
        t.lower()
        for t in _GUARD_TOKEN_RE.findall(plain_src)
        if len(t) >= 4 and not t.isdigit() and t.lower() not in _GUARD_STOPWORDS_EN
    }


def _is_content_phrase(tokens: Sequence[str], *, min_chars: int = 4) -> bool:
    if not tokens or len(tokens) > 5:
        return False
    joined = " ".join(tokens).strip()
    if len(joined) < min_chars:
        return False
    content_toks = [
        t for t in tokens
        if t.lower() not in _GUARD_STOPWORDS_PT and not t.isdigit() and len(t) >= 3
    ]
    return bool(content_toks)


def _is_trivial_inflection_pair(bad_toks: Sequence[str], good_toks: Sequence[str]) -> bool:
    if len(bad_toks) != len(good_toks):
        return False
    b_low = [t.lower() for t in bad_toks]
    g_low = [t.lower() for t in good_toks]
    if b_low == g_low:
        return True
    if len(b_low) == 1 and len(b_low[0]) >= 4 and len(g_low[0]) >= 4:
        if b_low[0].rstrip("s") == g_low[0].rstrip("s"):
            return True
        if b_low[0][:-1] == g_low[0][:-1] and b_low[0][-1] in "oa" and g_low[0][-1] in "oa":
            return True
    return False


def extract_correction_guard_rules(
    book_id: Optional[str] = None,
    *,
    work_dir: Optional[Path] = None,
    include_global: bool = True,
    min_phrase_occurrences: int = 2,
) -> Dict[str, Any]:
    """
    Constrói regras determinísticas de guarda contra regressões a partir do histórico
    `work/<book_id>/corrections.jsonl` (e opcionalmente de outros livros reais em `work/`):
    - `exact_regressions`: mapeia `source_text` normalizado -> traduções `rejected` que não
      podem reaparecer (respeitando reversões/escolhas mais recentes).
    - `phrase_guards`: frases explicitamente anotadas em `mqm_errors` (`Terminology` /
      `Accuracy/Mistranslation`, `major`/`critical`) ou substituições recorrentes (`>= 2`
      ocorrências em blocos distintos).
    """
    from .tm_store import is_synthetic_test_stem

    base_dir = Path(work_dir) if work_dir is not None else WORK_DIR
    ordered_books: List[str] = []
    if include_global and base_dir.is_dir():
        for p in sorted(base_dir.iterdir()):
            if (
                p.is_dir()
                and not p.name.startswith("_")
                and p.name != book_id
                and not is_synthetic_test_stem(p.name)
                and (p / "corrections.jsonl").is_file()
            ):
                ordered_books.append(p.name)
    if book_id and (base_dir / book_id / "corrections.jsonl").is_file():
        ordered_books.append(book_id)

    exact_rejected_by_src: Dict[str, Dict[str, Dict[str, str]]] = defaultdict(dict)
    latest_chosen_by_src: Dict[str, str] = {}
    mqm_phrase_rules: Dict[str, Dict[str, Any]] = {}
    diff_phrase_hits: Dict[Tuple[str, str], Dict[str, Any]] = {}
    all_chosen_phrases_low: set = set()

    for bk in ordered_books:
        records = _read_jsonl(base_dir / bk / "corrections.jsonl")
        for idx, rec in enumerate(records):
            src_raw = str(rec.get("source_text") or "").strip()
            rej_raw = str(rec.get("rejected") or "").strip()
            cho_raw = str(rec.get("chosen") or "").strip()
            if not rej_raw or not cho_raw or rej_raw in _MARKERS or cho_raw in _MARKERS:
                continue

            src_norm = _norm_segment_key(src_raw)
            rej_norm = _norm_segment_key(rej_raw)
            cho_norm = _norm_segment_key(cho_raw)
            origin = str(rec.get("origin") or "manual")
            blk_key = (bk, str(rec.get("block_id") or f"row_{idx}"))

            if len(src_norm) >= 8 and rej_norm and cho_norm and rej_norm != cho_norm:
                latest_chosen_by_src[src_norm] = cho_norm
                # Se uma correção posterior reverteu/escolheu uma frase antes rejeitada, ela deixa de ser rejeitada
                exact_rejected_by_src[src_norm].pop(cho_norm, None)
                exact_rejected_by_src[src_norm][rej_norm] = {
                    "rejected_norm": rej_norm,
                    "rejected": rej_raw,
                    "chosen": cho_raw,
                    "chosen_norm": cho_norm,
                    "book_id": bk,
                    "origin": origin,
                }

            rej_unprot = _plain_unprotected(rej_raw)
            cho_unprot = _plain_unprotected(cho_raw)
            if not rej_unprot or not cho_unprot or rej_unprot.lower() == cho_unprot.lower():
                continue

            rej_toks = _GUARD_TOKEN_RE.findall(rej_unprot)
            cho_toks = _GUARD_TOKEN_RE.findall(cho_unprot)
            rej_low = [t.lower() for t in rej_toks]
            cho_low = [t.lower() for t in cho_toks]
            matcher = SequenceMatcher(None, rej_low, cho_low)
            opcodes = matcher.get_opcodes()

            # 1) Spans explícitos anotados via GEMBA-MQM (Terminology / Mistranslation, major/critical)
            for err in (rec.get("mqm_errors") or []):
                if not isinstance(err, dict):
                    continue
                cat = str(err.get("category") or "").strip().lower()
                sev = str(err.get("severity") or "").strip().lower()
                if sev not in ("major", "critical"):
                    continue
                if not (cat.startswith("terminology") or cat == "accuracy/mistranslation"):
                    continue
                span_txt = _plain_unprotected(str(err.get("span") or ""))
                span_toks = _GUARD_TOKEN_RE.findall(span_txt)
                if not _is_content_phrase(span_toks, min_chars=4):
                    continue
                span_rx = _compile_guard_phrase_re(span_txt)
                if not span_rx.search(rej_unprot) or span_rx.search(cho_unprot):
                    continue
                # Infere a substituição correspondente a partir do diff local
                inferred_good = ""
                span_low = span_txt.lower()
                for tag, i1, i2, j1, j2 in opcodes:
                    if tag != "replace":
                        continue
                    b_seg = " ".join(rej_toks[i1:i2])
                    g_seg = " ".join(cho_toks[j1:j2])
                    if b_seg and g_seg and (span_low in b_seg.lower() or b_seg.lower() in span_low):
                        inferred_good = g_seg
                        break
                mqm_phrase_rules[span_low] = {
                    "bad_phrase": span_txt,
                    "good_phrase": inferred_good,
                    "count": int(mqm_phrase_rules.get(span_low, {}).get("count", 0)) + 1,
                    "origin": "mqm_span",
                    "category": str(err.get("category") or "Terminology/Inconsistency"),
                    "book_id": bk,
                }
                if inferred_good:
                    all_chosen_phrases_low.add(inferred_good.lower())

            # 2) Substituições recorrentes de frase/termo (1..4 palavras) entre rejected -> chosen
            for tag, i1, i2, j1, j2 in opcodes:
                if tag != "replace":
                    continue
                bad_seg_toks = rej_toks[i1:i2]
                good_seg_toks = cho_toks[j1:j2]
                if not (1 <= len(bad_seg_toks) <= 4 and 1 <= len(good_seg_toks) <= 4):
                    continue
                if not _is_content_phrase(bad_seg_toks, min_chars=5):
                    continue
                if not _is_content_phrase(good_seg_toks, min_chars=3):
                    continue
                if _is_trivial_inflection_pair(bad_seg_toks, good_seg_toks):
                    continue
                bad_str = " ".join(bad_seg_toks)
                good_str = " ".join(good_seg_toks)
                pair_key = (bad_str.lower(), good_str.lower())
                all_chosen_phrases_low.add(good_str.lower())
                entry = diff_phrase_hits.setdefault(
                    pair_key,
                    {
                        "bad_phrase": bad_str,
                        "good_phrase": good_str,
                        "blocks": set(),
                        "book_id": bk,
                        "cue_sets": [],
                    },
                )
                if blk_key not in entry["blocks"]:
                    entry["blocks"].add(blk_key)
                    cues = _extract_en_content_cues(src_raw)
                    if cues:
                        entry["cue_sets"].append(cues)

    exact_regressions: Dict[str, List[Dict[str, str]]] = {}
    for src_norm, rej_map in exact_rejected_by_src.items():
        latest_c = latest_chosen_by_src.get(src_norm, "")
        valid = [v for k, v in rej_map.items() if k != latest_c]
        if valid:
            for v in valid:
                v["latest_chosen_norm"] = latest_c
            exact_regressions[src_norm] = valid

    phrase_guards: List[Dict[str, Any]] = []
    seen_bad_low: set = set()
    for bad_low, rule in sorted(mqm_phrase_rules.items()):
        if bad_low in all_chosen_phrases_low:
            continue
        seen_bad_low.add(bad_low)
        phrase_guards.append(rule)

    min_occ = max(2, int(min_phrase_occurrences))
    for (bad_low, _good_low), entry in sorted(
        diff_phrase_hits.items(),
        key=lambda item: (-len(item[1]["blocks"]), item[0]),
    ):
        cnt = len(entry["blocks"])
        if cnt < min_occ or bad_low in seen_bad_low or bad_low in all_chosen_phrases_low:
            continue
        seen_bad_low.add(bad_low)
        source_cues: List[str] = []
        # Para substituições recorrentes de 1 única palavra (ex.: 'robusto' -> 'resiliente'),
        # exige pistas léxicas compartilhadas no inglês de origem para evitar falsos positivos em outros contextos.
        if len(entry["bad_phrase"].split()) == 1 and entry["cue_sets"]:
            shared_cues = set.intersection(*entry["cue_sets"])
            if not shared_cues:
                cue_freq: Counter = Counter()
                for cs in entry["cue_sets"]:
                    cue_freq.update(cs)
                shared_cues = {w for w, c in cue_freq.items() if c >= min_occ}
            source_cues = sorted(shared_cues)[:8]
            if not source_cues:
                continue
        phrase_guards.append({
            "bad_phrase": entry["bad_phrase"],
            "good_phrase": entry["good_phrase"],
            "count": cnt,
            "origin": "recurring_diff",
            "category": "Terminology/CorrectionRegression",
            "book_id": entry["book_id"],
            "source_cues": source_cues,
        })

    return {
        "books_scanned": ordered_books,
        "exact_regressions": exact_regressions,
        "phrase_guards": phrase_guards,
    }


def check_correction_regressions(
    source_text: str,
    translated_text: str,
    guard_rules: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Verifica se `translated_text` reincide em uma tradução previamente rejeitada em
    `corrections.jsonl` (regressão exata do mesmo segmento ou frase proibida recorrente/MQM,
    ignorando código protegido `<c>`/`<m>`/`<code>`).
    """
    if not guard_rules or not translated_text:
        return []
    trn_s = translated_text.strip()
    if not trn_s or trn_s in _MARKERS:
        return []

    findings: List[Dict[str, Any]] = []
    exact_map = guard_rules.get("exact_regressions") or {}
    src_norm = _norm_segment_key(source_text)
    if src_norm and src_norm in exact_map:
        trn_norm = _norm_segment_key(trn_s)
        for item in exact_map[src_norm]:
            if trn_norm == item.get("rejected_norm") and trn_norm != item.get("latest_chosen_norm"):
                findings.append({
                    "kind": "exact_segment_regression",
                    "severity": "critical",
                    "mqm_category": "Accuracy/Regression",
                    "rejected": item.get("rejected", ""),
                    "chosen": item.get("chosen", ""),
                    "origin": item.get("origin", "manual"),
                    "message": (
                        "Regressão exata de tradução já corrigida anteriormente "
                        f"(preferir: '{str(item.get('chosen', ''))[:90]}')"
                    ),
                })
                return findings

    phrase_guards = guard_rules.get("phrase_guards") or []
    if not phrase_guards:
        return findings

    clean_trn = _plain_unprotected(trn_s)
    if not clean_trn:
        return findings
    clean_src_low = _plain_unprotected(source_text).lower()

    for rule in phrase_guards:
        bad_p = str(rule.get("bad_phrase") or "").strip()
        if not bad_p:
            continue
        if not _compile_guard_phrase_re(bad_p).search(clean_trn):
            continue
        cues = rule.get("source_cues") or []
        if cues and not any(_compile_guard_phrase_re(str(c)).search(clean_src_low) for c in cues):
            continue
        good_p = str(rule.get("good_phrase") or "").strip()
        if good_p and _compile_guard_phrase_re(good_p).search(clean_trn):
            continue
        hint = f" (preferir '{good_p}')" if good_p else ""
        findings.append({
            "kind": "phrase_regression",
            "severity": "major",
            "mqm_category": "Terminology/CorrectionRegression",
            "bad_phrase": bad_p,
            "good_phrase": good_p,
            "origin": rule.get("origin", "recurring_diff"),
            "message": f"Trecho '{bad_p}' já foi rejeitado no histórico de correções{hint}",
        })

    return findings


# ---------------------------------------------------------------------------
# 2. Métrica chrF++ (Popović, WMT 2015 / 2017) sem dependências externas
# ---------------------------------------------------------------------------
_CHAR_ORDER = 6
_WORD_ORDER = 2
_PUNCT_EDGE = ".,;:!?\"'“”‘’()[]{}«»…"


def _ngrams(seq: Sequence[str], n: int) -> Counter:
    return Counter(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)) if len(seq) >= n else Counter()


def _chrf_stats(hyp: str, ref: str) -> List[Tuple[int, int, int]]:
    """Retorna `(matches, hyp_total, ref_total)` por ordem: 6 de caracteres + 2 de palavras."""
    hyp_p, ref_p = _plain(hyp), _plain(ref)
    hyp_chars, ref_chars = list(hyp_p.replace(" ", "")), list(ref_p.replace(" ", ""))
    hyp_words = [w.strip(_PUNCT_EDGE) for w in hyp_p.split() if w.strip(_PUNCT_EDGE)]
    ref_words = [w.strip(_PUNCT_EDGE) for w in ref_p.split() if w.strip(_PUNCT_EDGE)]
    stats: List[Tuple[int, int, int]] = []
    for seq_h, seq_r, max_n in ((hyp_chars, ref_chars, _CHAR_ORDER), (hyp_words, ref_words, _WORD_ORDER)):
        for n in range(1, max_n + 1):
            h_ng, r_ng = _ngrams(seq_h, n), _ngrams(seq_r, n)
            matches = sum((h_ng & r_ng).values())
            stats.append((matches, sum(h_ng.values()), sum(r_ng.values())))
    return stats


def _chrf_from_stats(stats: Sequence[Tuple[int, int, int]], beta: float = 2.0) -> float:
    if all(h == 0 and r == 0 for _m, h, r in stats):
        return 100.0
    eff = 0
    avg_p = avg_r = 0.0
    for m, h, r in stats:
        if r == 0 and h == 0:
            continue
        eff += 1
        if h > 0:
            avg_p += m / h
        if r > 0:
            avg_r += m / r
    if eff == 0:
        return 0.0
    avg_p /= eff
    avg_r /= eff
    if avg_p + avg_r == 0.0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


def chrf_pp(hyp: str, ref: str) -> float:
    """chrF++ de um único segmento (0..100), ignorando tags HTML."""
    return round(_chrf_from_stats(_chrf_stats(hyp or "", ref or "")), 4)


def corpus_chrf_pp(pairs: Sequence[Tuple[str, str]]) -> float:
    """chrF++ de corpus somando as estatísticas de todos os segmentos `(hyp, ref)`."""
    if not pairs:
        return 0.0
    total: Optional[List[List[int]]] = None
    for hyp, ref in pairs:
        st = _chrf_stats(hyp or "", ref or "")
        if total is None:
            total = [list(t) for t in st]
        else:
            for i, (m, h, r) in enumerate(st):
                total[i][0] += m
                total[i][1] += h
                total[i][2] += r
    return round(_chrf_from_stats([tuple(t) for t in (total or [])]), 4)


# ---------------------------------------------------------------------------
# Portões objetivos compartilhados pelo benchmark e pela revisão cruzada
# ---------------------------------------------------------------------------
def _protected_map(text: str) -> Dict[str, str]:
    return {m.group(2): html.unescape(m.group(3)) for m in _PROT_TAG_RE.finditer(text or "")}


def _gate_failures(
    source_text: str,
    hyp: str,
    protected_tokens: Optional[Dict[str, str]] = None,
    reference_for_tokens: Optional[str] = None,
) -> List[str]:
    """Retorna a lista de portões reprovados por `hyp` (vazia quando aprovado)."""
    from .lang_detector import detect_residual_english
    from .verifier_linguistics import (
        check_and_fix_html_tag_balance,
        check_numeric_invariance,
        check_untranslated_echo,
    )

    fails: List[str] = []
    expected = dict(protected_tokens or {})
    if not expected and reference_for_tokens:
        expected = _protected_map(reference_for_tokens)
    got = _protected_map(hyp)
    if expected or got:
        if set(got) != set(expected) or any(
            html.unescape(str(expected[k])).strip() != str(got[k]).strip() for k in expected if k in got
        ):
            fails.append("protected_tokens")
    if check_numeric_invariance(source_text, hyp):
        fails.append("numbers")
    if check_untranslated_echo(source_text, hyp) is not None:
        fails.append("english_echo")
    elif detect_residual_english(hyp, min_confidence=0.90, min_words=4) is not None:
        fails.append("residual_english")
    if check_and_fix_html_tag_balance(hyp, auto_fix=False)[1]:
        fails.append("html")
    return fails


# ---------------------------------------------------------------------------
# 3. Benchmark Gold
# ---------------------------------------------------------------------------
def _load_book_blocks(book_id: str) -> List[Tuple[str, Dict[str, Any]]]:
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen: set = set()
    bdir = WORK_DIR / book_id / "batches"
    for bp in sorted(bdir.glob("batch_*.json")) if bdir.is_dir() else []:
        try:
            data = json.loads(bp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for b in data.get("blocks", []):
            bid = b.get("id")
            if not bid or bid in seen:
                continue
            seen.add(bid)
            out.append((bp.name, b))
    return out


def _is_benchmark_candidate(src: str, trn: str, b_type: str, skip_redact: bool) -> bool:
    if skip_redact or b_type in _SKIP_TYPES or not src or not trn or trn in _MARKERS:
        return False
    src_plain, trn_plain = _plain(src), _plain(trn)
    if len(_ALPHA_WORD_RE.findall(src_plain)) < 2 or not trn_plain:
        return False
    return src_plain.lower() != trn_plain.lower()


def build_gold_benchmark(
    out_dir: Path,
    book_ids: Optional[Sequence[str]] = None,
    max_segments: int = 300,
    seed: int = 13,
) -> Dict[str, Any]:
    """
    Monta o Benchmark Gold em `out_dir`:
    - `gold_references.jsonl`: segmentos com a referência aprovada (casos corrigidos primeiro, `hard_case=True`);
    - `gold_batch.json`: lote no formato dos lotes do projeto, só com o texto-fonte (referência nunca vaza).
    """
    out_dir = Path(out_dir)
    rng = random.Random(seed)
    hard: List[Dict[str, Any]] = []
    pool_by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    books = _discover_books(book_ids)

    for book in books:
        latest_chosen: Dict[str, str] = {}
        for rec in _read_jsonl(WORK_DIR / book / "corrections.jsonl"):
            if rec.get("block_id"):
                latest_chosen[str(rec["block_id"])] = str(rec.get("chosen") or "")
        for _bname, b in _load_book_blocks(book):
            src = str(b.get("source_text") or "").strip()
            trn = str(b.get("translated_text") or "").strip()
            b_type = str(b.get("type") or "PROSE")
            if not _is_benchmark_candidate(src, trn, b_type, bool(b.get("skip_redact"))):
                continue
            seg = {
                "id": f"{book}::{b['id']}",
                "book_id": book,
                "block_id": b["id"],
                "page": b.get("page"),
                "type": b_type,
                "source_text": src,
                "reference": trn,
                "protected_tokens": b.get("protected_tokens") or {},
                "target_char_budget": b.get("target_char_budget"),
                "orig_line_count": b.get("orig_line_count", 1),
                "hard_case": latest_chosen.get(str(b["id"])) == trn,
                "reviewed": latest_chosen.get(str(b["id"])) == trn,
            }
            (hard if seg["hard_case"] else pool_by_type[b_type]).append(seg)

        im_path = WORK_DIR / book / "images" / "images_manifest.json"
        if im_path.is_file():
            try:
                im_data = json.loads(im_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                im_data = {}
            for img in im_data.get("images", []):
                if not img.get("has_translatable_text") or img.get("skip_image"):
                    continue
                for reg in img.get("regions", []):
                    if reg.get("skip_region") or reg.get("erase_only"):
                        continue
                    src_r = _plain(str(reg.get("source_text") or ""))
                    trn_r = _plain(str(reg.get("translated_text") or ""))
                    if not _is_benchmark_candidate(src_r, trn_r, "IMAGE_REGION", False):
                        continue
                    pool_by_type["IMAGE_REGION"].append({
                        "id": f"{book}::img{img.get('xref')}:{reg.get('region_id')}",
                        "book_id": book,
                        "block_id": f"img{img.get('xref')}:{reg.get('region_id')}",
                        "page": (img.get("pages") or [None])[0],
                        "type": "IMAGE_REGION",
                        "source_text": src_r,
                        "reference": trn_r,
                        "protected_tokens": {},
                        "target_char_budget": None,
                        "orig_line_count": reg.get("line_count", 1),
                        "hard_case": False,
                        "reviewed": False,
                    })

    max_segments = max(1, int(max_segments))
    selected: List[Dict[str, Any]] = hard[:max_segments]
    for segs in pool_by_type.values():
        rng.shuffle(segs)
    type_order = sorted(pool_by_type)
    # Amostragem estratificada proporcional ao tamanho de cada tipo, com piso de até 5 segmentos por tipo
    # (garante cobertura de rótulos de diagrama e imagens sem distorcer o peso da prosa).
    remaining = max_segments - len(selected)
    pool_total = sum(len(pool_by_type[t]) for t in type_order)
    if remaining > 0 and pool_total > 0:
        quotas = {
            t: min(len(pool_by_type[t]), max(min(5, len(pool_by_type[t])),
                                             int(round(remaining * len(pool_by_type[t]) / pool_total))))
            for t in type_order
        }
        for t in type_order:
            take = min(quotas[t], max_segments - len(selected))
            for _ in range(max(0, take)):
                selected.append(pool_by_type[t].pop())
    while len(selected) < max_segments and any(pool_by_type[t] for t in type_order):
        for t in type_order:
            if pool_by_type[t] and len(selected) < max_segments:
                selected.append(pool_by_type[t].pop())

    _write_jsonl(out_dir / "gold_references.jsonl", selected)
    gold_batch = {
        "benchmark": True,
        "batch_index": 1,
        "instructions": (
            "Traduza cada bloco para o português do Brasil (PT-BR) seguindo as regras do AGENTS.md: "
            "preserve tags <c>/<m> com o mesmo id e conteúdo, respeite target_char_budget e devolva o arquivo "
            "com translated_text preenchido. Não consulte traduções anteriores do livro."
        ),
        "blocks": [
            {
                "id": s["id"],
                "page": s["page"],
                "type": s["type"],
                "source_text": s["source_text"],
                "translated_text": None,
                "protected_tokens": s["protected_tokens"],
                "target_char_budget": s["target_char_budget"],
                "orig_line_count": s["orig_line_count"],
            }
            for s in selected
        ],
    }
    _atomic_write_json(out_dir / "gold_batch.json", gold_batch)
    return {
        "out_dir": str(out_dir),
        "books": books,
        "segments_count": len(selected),
        "hard_cases_count": sum(1 for s in selected if s["hard_case"]),
        "by_type": dict(Counter(s["type"] for s in selected)),
    }


def score_benchmark(
    gold_dir: Path,
    candidate_path: Path,
    baseline_path: Optional[Path] = None,
    semantic: bool = True,
    report_path: Optional[Path] = None,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Pontua um lote candidato (`gold_batch.json` traduzido por qualquer modelo/agente) contra as referências:
    chrF++ de corpus, chrF++ por tipo e nos casos difíceis, taxa de aprovação nos portões objetivos,
    similaridade semântica ONNX opcional e comparação com um relatório anterior (`baseline_path`).
    """
    gold_dir = Path(gold_dir)
    refs = {r["id"]: r for r in _read_jsonl(gold_dir / "gold_references.jsonl")}
    cand = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    hyps = {b.get("id"): b.get("translated_text") for b in cand.get("blocks", []) if b.get("id")}

    pairs: List[Tuple[str, str]] = []
    by_type: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    hard_pairs: List[Tuple[str, str]] = []
    gate_counts: Counter = Counter()
    seg_rows: List[Dict[str, Any]] = []
    missing = 0
    passed = 0
    sem_pairs: List[Tuple[str, str]] = []

    for sid, ref in refs.items():
        hyp = hyps.get(sid)
        hyp_s = str(hyp).strip() if hyp is not None else ""
        if not hyp_s or hyp_s in _MARKERS:
            missing += 1
            pairs.append(("", ref["reference"]))
            by_type[ref["type"]].append(("", ref["reference"]))
            if ref.get("hard_case"):
                hard_pairs.append(("", ref["reference"]))
            seg_rows.append({"id": sid, "chrf_pp": 0.0, "failures": ["missing"]})
            continue
        fails = _gate_failures(ref["source_text"], hyp_s, ref.get("protected_tokens"), ref["reference"])
        gate_counts.update(fails)
        if not fails:
            passed += 1
        pairs.append((hyp_s, ref["reference"]))
        by_type[ref["type"]].append((hyp_s, ref["reference"]))
        if ref.get("hard_case"):
            hard_pairs.append((hyp_s, ref["reference"]))
        sem_pairs.append((ref["source_text"], hyp_s))
        seg_rows.append({"id": sid, "chrf_pp": chrf_pp(hyp_s, ref["reference"]), "failures": fails})

    total = len(refs)
    semantic_cosine: Optional[float] = None
    semantic_judge: Optional[float] = None
    if semantic and sem_pairs:
        try:
            from .semantic_qa import judge_translation_pairs, score_translation_pairs

            sims = score_translation_pairs(sem_pairs)
            if sims:
                semantic_cosine = round(sum(sims) / len(sims), 4)
            judges = judge_translation_pairs(sem_pairs)
            if judges:
                semantic_judge = round(sum(judges) / len(judges), 4)
        except Exception:
            semantic_cosine = semantic_judge = None

    report: Dict[str, Any] = {
        "label": label or Path(candidate_path).stem,
        "created_at": _now_iso(),
        "candidate": str(candidate_path),
        "segments_total": total,
        "missing_count": missing,
        "chrf_pp": corpus_chrf_pp(pairs),
        "chrf_pp_hard_cases": corpus_chrf_pp(hard_pairs) if hard_pairs else None,
        "chrf_pp_by_type": {t: corpus_chrf_pp(p) for t, p in sorted(by_type.items())},
        "hard_gate_pass_rate": round(passed / total, 4) if total else 0.0,
        "gate_failures": {k: int(gate_counts.get(k, 0)) for k in
                          ("protected_tokens", "numbers", "english_echo", "residual_english", "html")},
        "semantic_cosine_mean": semantic_cosine,
        "semantic_judge_mean": semantic_judge,
        "worst_segments": sorted(seg_rows, key=lambda r: (len(r["failures"]) == 0, r["chrf_pp"]))[:15],
        "regression": {"baseline": None, "is_regression": False},
    }

    if baseline_path is not None and Path(baseline_path).is_file():
        try:
            base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            base = None
        if isinstance(base, dict):
            d_chrf = round(report["chrf_pp"] - float(base.get("chrf_pp", 0.0)), 4)
            d_pass = round(report["hard_gate_pass_rate"] - float(base.get("hard_gate_pass_rate", 0.0)), 4)
            d_missing = report["missing_count"] - int(base.get("missing_count", 0))
            report["regression"] = {
                "baseline": str(baseline_path),
                "delta_chrf_pp": d_chrf,
                "delta_hard_gate_pass_rate": d_pass,
                "delta_missing": d_missing,
                "is_regression": d_chrf < -1.0 or d_pass < -0.02 or d_missing > 0,
            }

    out_report = Path(report_path) if report_path else gold_dir / "benchmark_report.json"
    _atomic_write_json(out_report, report)
    report["report_path"] = str(out_report)
    return report


# ---------------------------------------------------------------------------
# 4. Revisão cruzada GEMBA-MQM, Best-of-N (QE + MBR), pesquisa e revisão monolíngue
# ---------------------------------------------------------------------------
_REVIEWER_RULES = [
    "Anote `error_spans` (GEMBA-MQM: `span`, `category`, `severity`: minor|major|critical) antes de reescrever.",
    "Preencha `suggested_translation` somente com melhoria real; em trechos críticos, pode listar 2–3 `candidates` para escolha automática (QE + MBR).",
    "Mantenha 100% das tags <c id=...> e <m id=...> com o mesmo id e conteúdo.",
    "Em texto colorido com <b>/<i>/<u>/<s>, a tag <span style=\"color:#HEX\"> deve ser a mais interna.",
    "Português do Brasil editorial: sem lusitanismos, sem calques (eventually -> com o tempo; assuming -> supondo).",
    "Preserve todos os números, sinais e negações; vírgula decimal fora de <c>.",
    "Respeite `target_char_budget`; use `reviewer_note` para explicar a mudança em uma frase.",
]

_MQM_SEVERITY_WEIGHTS: Dict[str, int] = {"minor": 1, "major": 5, "critical": 25}

_RESEARCH_IDIOMS_AND_COGNATES: Sequence[Tuple[str, re.Pattern, str]] = tuple(
    (lbl, re.compile(rx_s, re.IGNORECASE), tip)
    for lbl, rx_s, tip in (
        ("assuming that", r"\bassuming\s+that\b", "supondo que / partindo do princípio de que (nunca 'assumindo que')"),
        ("eventually", r"\beventually\b", "com o tempo / ao final / mais tarde (nunca 'eventualmente')"),
        ("actually", r"\bactually\b", "na verdade / de fato (nunca 'atualmente')"),
        ("currently", r"\bcurrently\b", "atualmente / no momento"),
        ("in order to", r"\bin\s+order\s+to\b", "para (nunca 'em ordem para')"),
        ("out of the box", r"\bout[\s\-]of[\s\-]the[\s\-]box\b", "pronto para uso / de fábrica"),
        ("under the hood", r"\bunder\s+the\s+hood\b", "por baixo dos panos / internamente"),
        ("rule of thumb", r"\brule\s+of\s+thumb\b", "regra prática"),
        ("bottleneck", r"\bbottle[\s\-]?necks?\b", "gargalo(s)"),
        ("trade-off", r"\btrade[\s\-]?offs?\b", "compromisso(s) / equilíbrio entre custo e benefício"),
        ("state of the art", r"\bstate[\s\-]of[\s\-]the[\s\-]art\b", "estado da arte / ponta"),
        ("silver bullet", r"\bsilver\s+bullet\b", "solução mágica / bala de prata"),
        ("in a nutshell", r"\bin\s+a\s+nutshell\b", "em resumo"),
        ("at the end of the day", r"\bat\s+the\s+end\s+of\s+the[\s\-]day\b", "no fim das contas"),
        ("realize", r"\brealiz(?:e|es|ed|ing)\b", "perceber / dar-se conta (atenção ao falso cognato 'realizar')"),
        ("support", r"\bsupport(?:s|ed|ing)?\b", "oferecer suporte / ser compatível com / sustentar"),
    )
)
_YOU_PRONOUN_RE = re.compile(r"\b(?:you|your|yourself)\b")
_WE_PRONOUN_RE = re.compile(r"\b(?:we|our|ourselves)\b")
_HIGH_IMPACT_RE = re.compile(r"\b(?:key\s+lessons?|takeaways?|summary|warning|note|tip)\b")

_TRANSLATIONESE_RE = re.compile(
    r"\b(?:é mostrado|como é mostrado|como pode ser visto|a fim de|com o objetivo de|"
    r"é importante notar|é importante observar|devido ao fato|pelo fato de|"
    r"de maneira a|de modo a|de forma a|assumindo que|eventualmente|em ordem para|no sentido de)\b",
    re.IGNORECASE,
)


def build_pre_translation_brief(
    book_id: str,
    max_terms: int = 25,
    max_idioms: int = 12,
    force: bool = False,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Fase de Pesquisa Pré-Tradução + Guia de Estilo por livro (Briakou et al., WMT 2024; TransAgents, TACL 2025):
    inspeciona os lotes, `glossary.json` e `toc.json` para gerar `work/<book_id>/style_guide.json` com
    tratamento, tom, política terminológica, falsos cognatos/expressões reais do livro e resumo por lote.
    """
    base_work = Path(work_dir) if work_dir is not None else WORK_DIR
    project_dir = base_work / book_id
    bdir = project_dir / "batches"
    if not bdir.is_dir():
        raise FileNotFoundError(f"Pasta de lotes não encontrada: {bdir}")

    sg_path = project_dir / "style_guide.json"
    prev_sg: Dict[str, Any] = {}
    if sg_path.is_file() and not force:
        try:
            prev_sg = json.loads(sg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_sg = {}

    glossary: Dict[str, Any] = {}
    gl_path = project_dir / "glossary.json"
    if gl_path.is_file():
        try:
            glossary = json.loads(gl_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            glossary = {}

    you_cnt = 0
    we_cnt = 0
    idiom_counts: Counter = Counter()
    idiom_hints: Dict[str, str] = {}
    chapter_briefs: List[Dict[str, Any]] = []

    for bp in sorted(bdir.glob("batch_*.json")):
        try:
            bdata = json.loads(bp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        blks = bdata.get("blocks", [])
        batch_pages = sorted({int(b.get("page", 0)) for b in blks if b.get("page")})
        headings: List[str] = []
        batch_idioms: set = set()
        high_impact_ids: List[str] = []
        for b in blks:
            b_type = str(b.get("type") or "PROSE")
            if b_type in _SKIP_TYPES or b.get("skip_redact"):
                continue
            plain_src = _plain(str(b.get("source_text") or ""))
            if not plain_src:
                continue
            low = plain_src.lower()
            you_cnt += len(_YOU_PRONOUN_RE.findall(low))
            we_cnt += len(_WE_PRONOUN_RE.findall(low))
            role = str((b.get("context_hint") or {}).get("layout_role") or "")
            if b_type == "HEADING" or role == "heading":
                headings.append(plain_src[:90])
                high_impact_ids.append(str(b.get("id") or ""))
            elif _HIGH_IMPACT_RE.search(low):
                high_impact_ids.append(str(b.get("id") or ""))
            for label, rx_pat, pt_tip in _RESEARCH_IDIOMS_AND_COGNATES:
                hits = len(rx_pat.findall(plain_src))
                if hits:
                    idiom_counts[label] += hits
                    idiom_hints[label] = pt_tip
                    batch_idioms.add(label)
        chapter_briefs.append({
            "batch": bp.name,
            "pages": batch_pages,
            "headings": headings[:12],
            "idioms_found": sorted(batch_idioms),
            "high_impact_block_ids": [x for x in high_impact_ids if x][:20],
        })

    if you_cnt >= max(2, int(we_cnt * 0.4)):
        auto_address = "você (segunda pessoa direta, voz ativa)"
    elif we_cnt >= 2:
        auto_address = "nós (primeira pessoa do plural inclusiva, voz ativa)"
    else:
        auto_address = "impessoal técnico em voz ativa (evitando passiva pesada)"

    keep_en = list(glossary.get("keep_in_english") or [])[:max_terms]
    enforced = dict(list((glossary.get("enforced_translations") or {}).items())[:max_terms])
    idioms_list = [
        {"en": lbl, "pt_br_guidance": idiom_hints[lbl], "occurrences": int(cnt)}
        for lbl, cnt in idiom_counts.most_common(max_idioms)
    ]
    style_guide = {
        "book_id": book_id,
        "created_at": prev_sg.get("created_at") or _now_iso(),
        "updated_at": _now_iso(),
        "register": prev_sg.get("register") or "editorial_tecnico_pt_br",
        "form_of_address": prev_sg.get("form_of_address") or auto_address,
        "style_rules": prev_sg.get("style_rules") or [
            "Português do Brasil natural e direto; zero lusitanismos e zero calques do inglês.",
            "Títulos em Sentence case; vírgula decimal fora de <c>; horários BR (9h53, sem am/pm).",
            "Preservar 100% das tags <c>/<m> e respeitar target_char_budget e orig_line_count.",
            "Em blocos de alto impacto (capa, títulos, quadros de lições), preferir frases enxutas e precisas.",
        ],
        "terminology_policy": {
            "keep_in_english": keep_en,
            "enforced_translations": enforced,
        },
        "false_cognates_and_idioms": idioms_list,
        "chapter_briefs": chapter_briefs,
    }
    _atomic_write_json(sg_path, style_guide)
    return {
        "book_id": book_id,
        "style_guide": str(sg_path),
        "form_of_address": style_guide["form_of_address"],
        "idioms_detected_count": len(idioms_list),
        "chapter_briefs_count": len(chapter_briefs),
    }


def export_monolingual_proofread_queue(
    book_id: str,
    batch_files: Optional[Sequence[str]] = None,
    max_items: int = 120,
) -> Dict[str, Any]:
    """
    Etapa 4 de Briakou et al. (WMT 2024): exporta `work/<book_id>/proofread_queue.json` contendo
    APENAS o texto em português (sem `source_text`), para o revisor ler o texto como obra nativa em PT-BR
    e eliminar tradutês/calques. Ao aplicar com `apply_review_queue`, os portões bilíngues continuam ativos.
    """
    project_dir = WORK_DIR / book_id
    bdir = project_dir / "batches"
    if not bdir.is_dir():
        raise FileNotFoundError(f"Pasta de lotes não encontrada: {bdir}")
    target_batches = [Path(b).name for b in batch_files] if batch_files else [p.name for p in sorted(bdir.glob("batch_*.json"))]
    prioritized: List[Tuple[int, Dict[str, Any]]] = []

    for bname in target_batches:
        bpath = bdir / bname
        if not bpath.is_file():
            continue
        bdata = json.loads(bpath.read_text(encoding="utf-8"))
        blocks = bdata.get("blocks", [])
        for i, blk in enumerate(blocks):
            b_type = str(blk.get("type") or "PROSE")
            trn = str(blk.get("translated_text") or "").strip()
            if b_type in _SKIP_TYPES or blk.get("skip_redact") or not trn or trn in _MARKERS:
                continue
            plain_t = _plain(trn)
            if len(_ALPHA_WORD_RE.findall(plain_t)) < 3:
                continue
            hits = _TRANSLATIONESE_RE.findall(plain_t)
            prio = 0 if hits else (1 if b_type == "HEADING" else 2)
            prioritized.append((prio, {
                "item_id": f"{bname}::{blk.get('id')}",
                "batch": bname,
                "block_id": blk.get("id"),
                "page": blk.get("page"),
                "type": b_type,
                "signals": sorted({h.lower() for h in hits}),
                "current_translation": trn,
                "protected_tokens": blk.get("protected_tokens") or {},
                "target_char_budget": blk.get("target_char_budget"),
                "context_before": _plain(str(blocks[i - 1].get("translated_text") or "")) if i > 0 else "",
                "context_after": _plain(str(blocks[i + 1].get("translated_text") or "")) if i + 1 < len(blocks) else "",
                "suggested_translation": None,
                "reviewer_note": "",
                "status": "pending",
            }))

    prioritized.sort(key=lambda pair: (pair[0], int(pair[1].get("page") or 0), str(pair[1].get("block_id") or "")))
    items = [it for _p, it in prioritized[: max(1, int(max_items))]]
    qpath = project_dir / "proofread_queue.json"
    _atomic_write_json(qpath, {
        "book_id": book_id,
        "created_at": _now_iso(),
        "monolingual_mode": True,
        "reviewer_rules": [
            "Leia apenas o texto em português como um livro técnico escrito originalmente no Brasil.",
            "Reescreva em `suggested_translation` apenas quando soar traduzido, truncado ou prolixo.",
            "Nunca altere tags <c>/<m>, números, datas ou sentido das negações (serão validados ao aplicar).",
        ],
        "items": items,
    })
    return {"book_id": book_id, "proofread_queue": str(qpath), "items_count": len(items)}


def rerank_translation_candidates(
    source_text: str,
    candidates: Sequence[str],
    *,
    protected_tokens: Optional[Dict[str, str]] = None,
    target_char_budget: Optional[int] = None,
    use_semantic: bool = True,
) -> Dict[str, Any]:
    """
    Reranking consciente de qualidade (Best-of-N com portões objetivos + consenso MBR via chrF++ +
    estimativa sem referência ONNX opcional; Freitag et al., EMNLP 2023).
    Candidatos que passam em todos os portões objetivos sempre vencem candidatos com falha.
    """
    from .verifier_linguistics import check_and_fix_pt_br_text, check_negation_invariance

    cleaned_cands: List[Tuple[int, str]] = [
        (idx, str(c).strip()) for idx, c in enumerate(candidates) if str(c or "").strip()
    ]
    if not cleaned_cands:
        return {"best_translation": "", "best_index": -1, "best_passed_gates": False,
                "used_semantic_qe": False, "ranked_candidates": []}

    qe_scores: Optional[List[float]] = None
    used_sem = False
    if use_semantic:
        try:
            from .semantic_qa import judge_translation_pairs, score_translation_pairs

            pairs = [(source_text, txt) for _i, txt in cleaned_cands]
            sims = score_translation_pairs(pairs)
            judges = judge_translation_pairs(pairs)
            if sims and judges and len(sims) == len(cleaned_cands) and len(judges) == len(cleaned_cands):
                qe_scores = [round(0.40 * float(s) + 0.60 * float(j), 4) for s, j in zip(sims, judges)]
                used_sem = True
            elif judges and len(judges) == len(cleaned_cands):
                qe_scores = [round(float(j), 4) for j in judges]
                used_sem = True
            elif sims and len(sims) == len(cleaned_cands):
                qe_scores = [round(float(s), 4) for s in sims]
                used_sem = True
        except Exception:
            qe_scores = None

    rows: List[Dict[str, Any]] = []
    for pos, (orig_idx, txt) in enumerate(cleaned_cands):
        fails = _gate_failures(source_text, txt, protected_tokens)
        if check_negation_invariance(source_text, txt):
            fails.append("negation")
        pt_issues = check_and_fix_pt_br_text(txt, auto_fix=False)[1]
        calque_hits = len(_TRANSLATIONESE_RE.findall(_plain(txt)))
        budget_sc = 1.0
        if target_char_budget and int(target_char_budget) > 0:
            ratio = len(_plain(txt)) / float(int(target_char_budget))
            if ratio > 1.05:
                budget_sc = max(0.0, 1.0 - (ratio - 1.05) / 0.45)
        rows.append({
            "index": orig_idx,
            "translation": txt,
            "gate_failures": fails,
            "passed_gates": len(fails) == 0,
            "pt_pt_issues": len(pt_issues),
            "calque_hits": calque_hits,
            "budget_score": round(budget_sc, 4),
            "qe_score": qe_scores[pos] if qe_scores is not None else None,
        })

    valid_rows = [r for r in rows if r["passed_gates"]]
    for r in rows:
        peers = [p["translation"] for p in valid_rows if p is not r]
        if peers:
            mbr = sum(chrf_pp(r["translation"], pt) / 100.0 for pt in peers) / len(peers)
        else:
            mbr = 1.0 if r["passed_gates"] else 0.0
        r["mbr_chrf"] = round(mbr, 4)
        if used_sem and r["qe_score"] is not None:
            base = 0.55 * float(r["qe_score"]) + 0.30 * mbr + 0.15 * float(r["budget_score"])
        else:
            base = 0.70 * mbr + 0.30 * float(r["budget_score"])
        r["combined_score"] = round(
            base - 0.05 * int(r["pt_pt_issues"]) - 0.04 * int(r["calque_hits"]) - float(len(r["gate_failures"])),
            4,
        )

    rows.sort(key=lambda r: (r["passed_gates"], r["combined_score"], -r["index"]), reverse=True)
    best = rows[0]
    return {
        "best_translation": best["translation"],
        "best_index": best["index"],
        "best_passed_gates": best["passed_gates"],
        "used_semantic_qe": used_sem,
        "ranked_candidates": rows,
    }


def summarize_mqm_review_scores(
    book_id: str,
    review_path: Optional[Path] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """
    Calcula a pontuação GEMBA-MQM ponderada (`minor=1`, `major=5`, `critical=25`, normalizada por 100 palavras)
    e o detalhamento por categoria, gravidade e modelo a partir de `review_queue.json`.
    """
    project_dir = WORK_DIR / book_id
    qpath = Path(review_path) if review_path else project_dir / "review_queue.json"
    if not qpath.is_file():
        raise FileNotFoundError(f"Fila de revisão não encontrada: {qpath}")
    queue = json.loads(qpath.read_text(encoding="utf-8"))

    by_sev: Counter = Counter()
    by_cat: Counter = Counter()
    total_penalty = 0
    total_words = 0
    items_with_errors = 0
    top_items: List[Dict[str, Any]] = []
    items = queue.get("items", [])

    for it in items:
        total_words += max(1, len(_plain(str(it.get("current_translation") or "")).split()))
        spans = [s for s in (it.get("error_spans") or []) if isinstance(s, dict)]
        item_pen = 0
        for sp in spans:
            sev = str(sp.get("severity") or "minor").strip().lower()
            if sev not in _MQM_SEVERITY_WEIGHTS:
                sev = "minor"
            cat = str(sp.get("category") or "Other").strip() or "Other"
            by_sev[sev] += 1
            by_cat[cat] += 1
            w = _MQM_SEVERITY_WEIGHTS[sev]
            item_pen += w
            total_penalty += w
        if item_pen > 0:
            items_with_errors += 1
            top_items.append({
                "item_id": it.get("item_id"),
                "block_id": it.get("block_id"),
                "penalty": item_pen,
                "errors_count": len(spans),
            })

    mqm_score = round(max(0.0, 100.0 - (total_penalty / float(max(1, total_words))) * 100.0), 2)
    report: Dict[str, Any] = {
        "book_id": book_id,
        "created_at": _now_iso(),
        "translator_model": str(queue.get("translator_model") or ""),
        "reviewer_model": str(queue.get("reviewer_model") or ""),
        "items_reviewed": len(items),
        "items_with_errors": items_with_errors,
        "clean_items": len(items) - items_with_errors,
        "total_words": total_words,
        "total_penalty": total_penalty,
        "mqm_score": mqm_score,
        "by_severity": {k: int(by_sev.get(k, 0)) for k in ("minor", "major", "critical")},
        "by_category": dict(by_cat.most_common()),
        "top_error_items": sorted(top_items, key=lambda x: -x["penalty"])[:15],
    }
    if save_report:
        out_p = project_dir / "mqm_report.json"
        _atomic_write_json(out_p, report)
        report["report_path"] = str(out_p)
    return report


def export_review_queue(
    book_id: str,
    batch_files: Sequence[str],
    reports: Optional[Dict[str, Dict[str, Any]]] = None,
    max_items: int = 200,
    translator_model: str = "",
    reviewer_model: str = "",
) -> Dict[str, Any]:
    """
    Gera `work/<book_id>/review_queue.json` com os blocos apontados pela fila MQM do `check-batch`
    (`mqm_refine_queue`), para um segundo modelo revisar. `reports` permite reaproveitar relatórios já calculados.
    """
    project_dir = WORK_DIR / book_id
    items: List[Dict[str, Any]] = []
    for bf in batch_files:
        bname = Path(bf).name
        bpath = project_dir / "batches" / bname
        if not bpath.is_file():
            continue
        if reports is not None and bname in reports:
            rep = reports[bname]
        else:
            from .verifier import verify_single_batch

            rep = verify_single_batch(book_id, bname, auto_fix=False, strict=True)
        bdata = json.loads(bpath.read_text(encoding="utf-8"))
        blocks = bdata.get("blocks", [])
        idx_by_id = {b.get("id"): i for i, b in enumerate(blocks) if b.get("id")}
        merged: Dict[str, Dict[str, Any]] = {}
        for mq in rep.get("mqm_refine_queue", []) or []:
            bid = str(mq.get("block_id") or "")
            if bid not in idx_by_id:
                continue
            blk = blocks[idx_by_id[bid]]
            trn = str(blk.get("translated_text") or "").strip()
            if not trn or trn in _MARKERS:
                continue
            if bid in merged:
                merged[bid]["issues"].append({k: mq.get(k) for k in ("mqm_category", "severity", "detail")})
                continue
            i = idx_by_id[bid]
            merged[bid] = {
                "item_id": f"{bname}::{bid}",
                "batch": bname,
                "block_id": bid,
                "page": blk.get("page"),
                "type": blk.get("type"),
                "issues": [{k: mq.get(k) for k in ("mqm_category", "severity", "detail")}],
                "source_text": blk.get("source_text"),
                "current_translation": trn,
                "protected_tokens": blk.get("protected_tokens") or {},
                "target_char_budget": blk.get("target_char_budget"),
                "context_before": _plain(str(blocks[i - 1].get("translated_text") or "")) if i > 0 else "",
                "context_after": _plain(str(blocks[i + 1].get("translated_text") or "")) if i + 1 < len(blocks) else "",
                "error_spans": [],
                "candidates": [],
                "suggested_translation": None,
                "reviewer_note": "",
                "status": "pending",
            }
        items.extend(merged.values())

    items = items[: max(1, int(max_items))]
    queue = {
        "book_id": book_id,
        "created_at": _now_iso(),
        "translator_model": translator_model,
        "reviewer_model": reviewer_model,
        "reviewer_rules": _REVIEWER_RULES,
        "items": items,
    }
    _atomic_write_json(project_dir / "review_queue.json", queue)
    return {"book_id": book_id, "review_queue": str(project_dir / "review_queue.json"), "items_count": len(items)}


def _review_rejection_reasons(item: Dict[str, Any], current: str, suggestion: str) -> List[str]:
    from .verifier_linguistics import check_negation_invariance, check_numeric_invariance

    src = str(item.get("source_text") or "")
    reasons: List[str] = []
    expected_tokens = dict(item.get("protected_tokens") or {}) or _protected_map(current)
    got_tokens = _protected_map(suggestion)
    if set(got_tokens) != set(expected_tokens) or any(
        html.unescape(str(expected_tokens[k])).strip() != str(got_tokens[k]).strip()
        for k in expected_tokens if k in got_tokens
    ):
        reasons.append("protected_tokens_changed")
    base_fails = set(_gate_failures(src, current, expected_tokens))
    for f in _gate_failures(src, suggestion, expected_tokens):
        if f == "protected_tokens":
            continue
        if f not in base_fails:
            reasons.append(f"{f}_introduced")
    if len(check_numeric_invariance(src, suggestion)) > len(check_numeric_invariance(src, current)):
        if "numbers_introduced" not in reasons:
            reasons.append("numbers_introduced")
    if len(check_negation_invariance(src, suggestion)) > len(check_negation_invariance(src, current)):
        reasons.append("negation_changed")
    budget = item.get("target_char_budget")
    if budget:
        limit = max(int(int(budget) * 1.30), len(_plain(current)) + 10)
        if len(_plain(suggestion)) > limit:
            reasons.append("over_budget")
    return reasons


def apply_review_queue(
    book_id: str,
    batch_files: Optional[Sequence[str]] = None,
    review_path: Optional[Path] = None,
    recheck: bool = True,
) -> Dict[str, Any]:
    """
    Aplica as sugestões do revisor gravadas em `review_queue.json` somente quando passam nos portões objetivos
    (tokens protegidos, números, negação, eco/inglês residual, HTML e orçamento). Cada sugestão aceita vira
    uma correção registrada (`origin = cross_model_review`) e, com `recheck=True`, os lotes tocados passam
    novamente pelo `check-batch` estrito.
    """
    project_dir = WORK_DIR / book_id
    qpath = Path(review_path) if review_path else project_dir / "review_queue.json"
    if not qpath.is_file():
        raise FileNotFoundError(f"Fila de revisão não encontrada: {qpath}")
    queue = json.loads(qpath.read_text(encoding="utf-8"))
    allowed = {Path(b).name for b in batch_files} if batch_files else None

    applied: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []
    batches_cache: Dict[str, Dict[str, Any]] = {}
    touched: set = set()

    is_monolingual = bool(queue.get("monolingual_mode"))
    for item in queue.get("items", []):
        bname = str(item.get("batch") or "")
        if allowed is not None and bname not in allowed:
            continue
        sugg = str(item.get("suggested_translation") or "").strip()
        raw_cands = [str(c).strip() for c in (item.get("candidates") or []) if str(c or "").strip()]
        current = str(item.get("current_translation") or "").strip()
        if not sugg and not raw_cands:
            continue
        if bname not in batches_cache:
            bpath = project_dir / "batches" / bname
            if not bpath.is_file():
                rejected.append({"item_id": item.get("item_id"), "reasons": ["batch_not_found"]})
                continue
            batches_cache[bname] = json.loads(bpath.read_text(encoding="utf-8"))
        blk = next((b for b in batches_cache[bname].get("blocks", []) if b.get("id") == item.get("block_id")), None)
        if blk is None:
            rejected.append({"item_id": item.get("item_id"), "reasons": ["block_not_found"]})
            continue
        if str(blk.get("translated_text") or "").strip() != current:
            item["status"] = "stale"
            rejected.append({"item_id": item.get("item_id"), "reasons": ["stale_block_changed"]})
            continue
        src_eff = str(item.get("source_text") or blk.get("source_text") or "")
        item_ctx = {
            **item,
            "source_text": src_eff,
            "protected_tokens": item.get("protected_tokens") or blk.get("protected_tokens") or {},
            "target_char_budget": item.get("target_char_budget") or blk.get("target_char_budget"),
        }
        if not sugg and raw_cands:
            rr = rerank_translation_candidates(
                src_eff,
                [current, *raw_cands],
                protected_tokens=item_ctx["protected_tokens"],
                target_char_budget=item_ctx["target_char_budget"],
                use_semantic=True,
            )
            if rr["best_index"] > 0 and rr["best_passed_gates"]:
                sugg = rr["best_translation"]
                item["suggested_translation"] = sugg
                item["selected_via"] = "best_of_n_qe_mbr"
            else:
                item["status"] = "kept_current"
                continue
        if not sugg or sugg == current:
            continue
        reasons = _review_rejection_reasons(item_ctx, current, sugg)
        if reasons:
            item["status"] = "rejected"
            item["rejection_reasons"] = reasons
            rejected.append({"item_id": item.get("item_id"), "reasons": reasons})
            continue
        blk["translated_text"] = sugg
        item["status"] = "applied"
        touched.add(bname)
        applied.append({"item_id": item.get("item_id"), "block_id": item.get("block_id")})
        corrections.append({
            "block_id": item.get("block_id"),
            "page": item.get("page"),
            "source_text": src_eff,
            "rejected": current,
            "chosen": sugg,
            "origin": "monolingual_proofread" if is_monolingual else "cross_model_review",
            "note": str(item.get("reviewer_note") or ""),
            "mqm_errors": list(item.get("error_spans") or []),
        })

    for bname in sorted(touched):
        _atomic_write_json(project_dir / "batches" / bname, batches_cache[bname])
    append_correction_records(book_id, corrections)
    _atomic_write_json(qpath, queue)

    rechecked: List[Dict[str, Any]] = []
    if recheck and touched:
        from .verifier import verify_single_batch

        for bname in sorted(touched):
            rep = verify_single_batch(book_id, bname, auto_fix=True, strict=True)
            rechecked.append({"batch": bname, "status": rep.get("status"),
                              "mqm_refine_queue_count": rep.get("mqm_refine_queue_count", 0)})

    mqm_summary = (
        summarize_mqm_review_scores(book_id, review_path=qpath, save_report=True)
        if any(it.get("error_spans") for it in queue.get("items", []))
        else None
    )

    return {
        "book_id": book_id,
        "applied_count": len(applied),
        "rejected_count": len(rejected),
        "applied": applied,
        "rejected": rejected,
        "batches_rechecked": rechecked,
        "mqm_summary": mqm_summary,
    }


# ---------------------------------------------------------------------------
# CLI do módulo (`python -m src.quality_lab ...`)
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.quality_lab", description="Laboratório de Qualidade de Tradução")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("benchmark-build", help="Monta o Benchmark Gold a partir dos livros aprovados")
    p_b.add_argument("--books", nargs="*", default=None, help="IDs em work/ (padrão: todos os livros com lotes)")
    p_b.add_argument("--out", default=None, help="Pasta de saída (padrão: work/_benchmarks/gold)")
    p_b.add_argument("--max", type=int, default=300, help="Quantidade máxima de segmentos")
    p_b.add_argument("--seed", type=int, default=13, help="Semente da amostragem estratificada")

    p_s = sub.add_parser("benchmark-score", help="Pontua um gold_batch.json traduzido")
    p_s.add_argument("--gold", default=None, help="Pasta do benchmark (padrão: work/_benchmarks/gold)")
    p_s.add_argument("--candidate", required=True, help="Lote traduzido a avaliar")
    p_s.add_argument("--baseline", default=None, help="Relatório anterior para detectar regressão")
    p_s.add_argument("--report", default=None, help="Caminho do relatório de saída")
    p_s.add_argument("--label", default=None, help="Nome do experimento (ex.: modelo usado)")
    p_s.add_argument("--no-semantic", action="store_true", help="Não usa os modelos ONNX de similaridade")

    p_c = sub.add_parser("export-corrections", help="Exporta correções como pares de preferência (DPO)")
    p_c.add_argument("--books", nargs="*", default=None)
    p_c.add_argument("--out", default=None, help="Padrão: work/_benchmarks/corrections_dpo.jsonl")

    p_rb = sub.add_parser("research-brief", help="Gera work/<book_id>/style_guide.json com pesquisa pré-tradução")
    p_rb.add_argument("book_id")
    p_rb.add_argument("--force", action="store_true")

    p_pe = sub.add_parser("proofread-export", help="Exporta fila monolíngue PT-BR (proofread_queue.json)")
    p_pe.add_argument("book_id")
    p_pe.add_argument("--batches", nargs="*", default=None)
    p_pe.add_argument("--max", type=int, default=120)

    p_pa = sub.add_parser("proofread-apply", help="Aplica proofread_queue.json com validação de portões bilíngues")
    p_pa.add_argument("book_id")
    p_pa.add_argument("--no-recheck", action="store_true")

    p_mq = sub.add_parser("mqm-report", help="Calcula a nota GEMBA-MQM ponderada de review_queue.json")
    p_mq.add_argument("book_id")
    p_mq.add_argument("--review", default=None)

    p_rr = sub.add_parser("rerank-candidates", help="Escolhe a melhor tradução entre N candidatos (portões + QE + MBR)")
    p_rr.add_argument("--source", required=True)
    p_rr.add_argument("--candidates", nargs="+", required=True)
    p_rr.add_argument("--budget", type=int, default=None)
    p_rr.add_argument("--no-semantic", action="store_true")

    args = parser.parse_args(list(argv) if argv is not None else None)
    bench_root = WORK_DIR / "_benchmarks"
    if args.cmd == "benchmark-build":
        res = build_gold_benchmark(Path(args.out) if args.out else bench_root / "gold", args.books, args.max, args.seed)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "benchmark-score":
        res = score_benchmark(
            Path(args.gold) if args.gold else bench_root / "gold",
            Path(args.candidate),
            baseline_path=Path(args.baseline) if args.baseline else None,
            semantic=not args.no_semantic,
            report_path=Path(args.report) if args.report else None,
            label=args.label,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 1 if res["regression"]["is_regression"] else 0
    if args.cmd == "research-brief":
        print(json.dumps(build_pre_translation_brief(args.book_id, force=args.force), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "proofread-export":
        print(json.dumps(export_monolingual_proofread_queue(args.book_id, args.batches, args.max), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "proofread-apply":
        res = apply_review_queue(
            args.book_id,
            review_path=WORK_DIR / args.book_id / "proofread_queue.json",
            recheck=not args.no_recheck,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "mqm-report":
        res = summarize_mqm_review_scores(args.book_id, review_path=Path(args.review) if args.review else None)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "rerank-candidates":
        res = rerank_translation_candidates(
            args.source,
            args.candidates,
            target_char_budget=args.budget,
            use_semantic=not args.no_semantic,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    res = export_corrections_dataset(Path(args.out) if args.out else bench_root / "corrections_dpo.jsonl", args.books)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
