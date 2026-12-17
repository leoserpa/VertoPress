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
_ALPHA_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]{2,}")


def _plain(text: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", text or "")).split()).strip()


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
# 4. Revisão cruzada entre modelos (review_queue.json)
# ---------------------------------------------------------------------------
_REVIEWER_RULES = [
    "Revise apenas os itens listados; preencha `suggested_translation` somente quando houver melhoria real.",
    "Mantenha 100% das tags <c id=...> e <m id=...> com o mesmo id e conteúdo.",
    "Em texto colorido com <b>/<i>/<u>/<s>, a tag <span style=\"color:#HEX\"> deve ser a mais interna.",
    "Português do Brasil editorial: sem lusitanismos, sem calques (eventually -> com o tempo; assuming -> supondo).",
    "Preserve todos os números, sinais e negações; vírgula decimal fora de <c>.",
    "Respeite `target_char_budget`; frases enxutas e naturais.",
    "Use `reviewer_note` para explicar a mudança em uma frase.",
]


def export_review_queue(
    book_id: str,
    batch_files: Sequence[str],
    reports: Optional[Dict[str, Dict[str, Any]]] = None,
    max_items: int = 200,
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
                "suggested_translation": None,
                "reviewer_note": "",
                "status": "pending",
            }
        items.extend(merged.values())

    items = items[: max(1, int(max_items))]
    queue = {
        "book_id": book_id,
        "created_at": _now_iso(),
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

    for item in queue.get("items", []):
        bname = str(item.get("batch") or "")
        if allowed is not None and bname not in allowed:
            continue
        sugg = str(item.get("suggested_translation") or "").strip()
        current = str(item.get("current_translation") or "").strip()
        if not sugg or sugg == current:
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
        reasons = _review_rejection_reasons(item, current, sugg)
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
            "source_text": item.get("source_text"),
            "rejected": current,
            "chosen": sugg,
            "origin": "cross_model_review",
            "note": str(item.get("reviewer_note") or ""),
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

    return {
        "book_id": book_id,
        "applied_count": len(applied),
        "rejected_count": len(rejected),
        "applied": applied,
        "rejected": rejected,
        "batches_rechecked": rechecked,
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
    res = export_corrections_dataset(Path(args.out) if args.out else bench_root / "corrections_dpo.jsonl", args.books)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
