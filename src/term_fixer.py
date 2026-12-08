"""Correção terminológica cirúrgica (dry-run scan e apply) em lotes JSON, Sumário e diagramas sem retraduzir o livro."""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import WORK_DIR


_PROTECTED_BLOCK_RE = re.compile(
    r"<(?:c|m|code)\b[^>]*>.*?</(?:c|m|code)>",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class TermFixRule:
    """Regra validada de substituição terminológica com preservação de caixa e sem recursão."""

    find_forms: Tuple[str, ...]
    replace: str


def _match_case(original: str, replacement: str) -> str:
    if not original or not replacement:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _compile_form_pattern(form: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(form)}(?!\w)", re.IGNORECASE)


def parse_term_fix_rules(raw_lines: Sequence[str]) -> List[TermFixRule]:
    """
    Faz parse de regras no formato `errado1|errado2 -> correto` (ignorando linhas vazias e `#`)
    e valida que nenhuma substituição é recursiva/cíclica (i.e., que o termo correto não dispara
    nenhuma forma de busca em uma segunda execução).
    """
    parsed: List[TermFixRule] = []
    for raw in raw_lines:
        line = (raw or "").strip()
        if not line or line.startswith("#"):
            continue
        if "->" not in line:
            raise ValueError(f"Regra inválida (esperado 'forma_errada -> termo_correto'): {line!r}")
        lhs, rhs = line.split("->", 1)
        replace = rhs.strip()
        forms = tuple(sorted({f.strip() for f in lhs.split("|") if f.strip()}, key=len, reverse=True))
        if not forms or not replace:
            raise ValueError(f"Regra incompleta: {line!r}")
        parsed.append(TermFixRule(find_forms=forms, replace=replace))

    if not parsed:
        raise ValueError("Nenhuma regra válida informada.")

    # Garante unicidade: uma mesma forma de busca não pode apontar para substituições conflitantes
    seen_forms: Dict[str, str] = {}
    for rule in parsed:
        for form in rule.find_forms:
            low = form.lower()
            prev = seen_forms.get(low)
            if prev is not None and prev != rule.replace:
                raise ValueError(
                    f"Regra conflitante para {form!r}: {prev!r} vs {rule.replace!r}."
                )
            seen_forms[low] = rule.replace

    # Garante idempotência: nenhum `replace` pode casar com nenhum `find` de qualquer regra
    all_patterns: List[Tuple[str, re.Pattern]] = [
        (form, _compile_form_pattern(form))
        for rule in parsed
        for form in rule.find_forms
    ]
    for rule in parsed:
        for form, pat in all_patterns:
            if pat.search(rule.replace):
                raise ValueError(
                    f"Regra recursiva recusada: a substituição {rule.replace!r} casa com o padrão {form!r}."
                )

    return parsed


def _compile_rules_matcher(rules: Sequence[TermFixRule]) -> Tuple[re.Pattern, Dict[str, str]]:
    """Compila todas as regras em uma única regex alternada ordenada por tamanho decrescente (passada única O(1))."""
    ordered_pairs: List[Tuple[str, str]] = []
    for rule in rules:
        for form in rule.find_forms:
            ordered_pairs.append((form, rule.replace))
    ordered_pairs.sort(key=lambda item: len(item[0]), reverse=True)
    lookup: Dict[str, str] = {}
    alts: List[str] = []
    for form, repl in ordered_pairs:
        low = form.lower()
        if low not in lookup:
            lookup[low] = repl
            alts.append(re.escape(form))
    combined = re.compile(rf"(?<!\w)(?:{'|'.join(alts)})(?!\w)", re.IGNORECASE)
    return (combined, lookup)


def apply_term_fix_to_text(
    text: str,
    rules: Sequence[TermFixRule],
    _compiled: Optional[Tuple[re.Pattern, Dict[str, str]]] = None,
) -> Tuple[str, int]:
    """
    Aplica `rules` em `text` fora de blocos protegidos (`<c>`, `<m>`, `<code>`) e fora de tags HTML,
    retornando `(texto_corrigido, numero_de_ocorrencias)`.
    """
    if not text or not rules:
        return (text or "", 0)

    saved: List[str] = []

    def _hold(m: re.Match) -> str:
        idx = len(saved)
        saved.append(m.group(0))
        return f"\x00TFIX{idx}\x00"

    masked = _PROTECTED_BLOCK_RE.sub(_hold, text)
    combined_pat, lookup = _compiled if _compiled is not None else _compile_rules_matcher(rules)

    parts = re.split(r"(<[^>]+>)", masked)
    total_hits = 0
    for idx, seg in enumerate(parts):
        if not seg or seg.startswith("<"):
            continue

        def _sub_fn(m: re.Match) -> str:
            nonlocal total_hits
            orig = m.group(0)
            target = lookup.get(orig.lower())
            if target is None:
                return orig
            total_hits += 1
            return _match_case(orig, target)

        parts[idx] = combined_pat.sub(_sub_fn, seg)

    restored = "".join(parts)
    for idx, orig in enumerate(saved):
        restored = restored.replace(f"\x00TFIX{idx}\x00", orig)
    return (restored, total_hits)


def run_term_fix(
    book_id: str,
    rules: Sequence[TermFixRule],
    apply: bool = False,
    include_images: bool = True,
    include_toc: bool = True,
    max_samples: int = 20,
) -> Dict[str, Any]:
    """
    Executa varredura (`apply=False`) ou substituição in-place (`apply=True`) em todo o projeto:
    - `batches/batch_*.json` (`translated_text`)
    - `toc.json` (`translated_title`)
    - `images/images_manifest.json` (`regions[*].translated_text`)
    Retorna contagens detalhadas, amostras antes/depois e `affected_pages` para uso direto com `patch-pages`.
    """
    project_dir = WORK_DIR / book_id
    if not project_dir.exists():
        raise FileNotFoundError(f"Projeto não encontrado: {project_dir}")

    batch_hits = 0
    batch_blocks_modified = 0
    toc_hits = 0
    image_hits = 0
    image_regions_modified = 0
    affected_pages: set = set()
    samples: List[Dict[str, Any]] = []
    compiled_matcher = _compile_rules_matcher(rules) if rules else None

    # 1. Lotes de texto
    batches_dir = project_dir / "batches"
    if batches_dir.exists():
        for bf in sorted(batches_dir.glob("batch_*.json")):
            bdata = json.loads(bf.read_text(encoding="utf-8"))
            bf_dirty = False
            for blk in bdata.get("blocks", []):
                if blk.get("type") in ("CODE_BLOCK", "MATH_BLOCK", "SKIP"):
                    continue
                trn = str(blk.get("translated_text") or "")
                if not trn or trn in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
                    continue
                new_trn, hits = apply_term_fix_to_text(trn, rules, _compiled=compiled_matcher)
                if hits > 0 and new_trn != trn:
                    batch_hits += hits
                    batch_blocks_modified += 1
                    if blk.get("page"):
                        affected_pages.add(int(blk["page"]))
                    if len(samples) < max_samples:
                        samples.append({
                            "scope": "batch",
                            "file": bf.name,
                            "id": blk.get("id"),
                            "page": blk.get("page"),
                            "before": trn[:120],
                            "after": new_trn[:120],
                        })
                    if apply:
                        blk["translated_text"] = new_trn
                        bf_dirty = True
            if apply and bf_dirty:
                from .tm_store import _atomic_write_json

                _atomic_write_json(bf, bdata)

    # 2. Sumário (toc.json)
    toc_path = project_dir / "toc.json"
    if include_toc and toc_path.exists():
        tdata = json.loads(toc_path.read_text(encoding="utf-8"))
        entries = tdata.get("entries", tdata) if isinstance(tdata, dict) else tdata
        toc_dirty = False
        if isinstance(entries, list):
            for ent in entries:
                if not isinstance(ent, dict):
                    continue
                toc_key = "title_pt_br" if "title_pt_br" in ent else ("translated_title" if "translated_title" in ent else None)
                if toc_key is None:
                    continue
                tt = str(ent.get(toc_key) or "")
                if not tt:
                    continue
                new_tt, hits = apply_term_fix_to_text(tt, rules, _compiled=compiled_matcher)
                if hits > 0 and new_tt != tt:
                    toc_hits += hits
                    if len(samples) < max_samples:
                        samples.append({
                            "scope": "toc",
                            "page": ent.get("page"),
                            "before": tt[:120],
                            "after": new_tt[:120],
                        })
                    if apply:
                        ent[toc_key] = new_tt
                        toc_dirty = True
        if apply and toc_dirty:
            from .tm_store import _atomic_write_json

            _atomic_write_json(toc_path, tdata)

    # 3. Diagramas (images_manifest.json)
    im_path = project_dir / "images" / "images_manifest.json"
    if include_images and im_path.exists():
        mdata = json.loads(im_path.read_text(encoding="utf-8"))
        im_dirty = False
        for img in mdata.get("images", []):
            pgs = img.get("pages", [])
            for reg in img.get("regions", []):
                if reg.get("skip_region"):
                    continue
                tt = str(reg.get("translated_text") or "")
                if not tt:
                    continue
                new_tt, hits = apply_term_fix_to_text(tt, rules, _compiled=compiled_matcher)
                if hits > 0 and new_tt != tt:
                    image_hits += hits
                    image_regions_modified += 1
                    for p in pgs:
                        affected_pages.add(int(p))
                    if len(samples) < max_samples:
                        samples.append({
                            "scope": "image",
                            "xref": img.get("xref"),
                            "pages": pgs,
                            "region_id": reg.get("region_id"),
                            "before": tt[:120],
                            "after": new_tt[:120],
                        })
                    if apply:
                        reg["translated_text"] = new_tt
                        im_dirty = True
        if apply and im_dirty:
            from .tm_store import _atomic_write_json

            _atomic_write_json(im_path, mdata)

    sorted_pages = sorted(affected_pages)
    return {
        "action": "term-fix",
        "book_id": book_id,
        "mode": "apply" if apply else "scan",
        "rules_count": len(rules),
        "total_replacements": batch_hits + toc_hits + image_hits,
        "batch_replacements": batch_hits,
        "batch_blocks_modified": batch_blocks_modified,
        "toc_replacements": toc_hits,
        "image_replacements": image_hits,
        "image_regions_modified": image_regions_modified,
        "affected_pages_count": len(sorted_pages),
        "affected_pages": sorted_pages,
        "affected_pages_csv": ",".join(str(p) for p in sorted_pages),
        "samples": samples,
    }
