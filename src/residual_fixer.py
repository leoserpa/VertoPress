"""
Pipeline fechado de detecção, extração e emenda de inglês residual (`vertopress fix-residual`).

Conecta `scan_compiled_pdf_for_residual_english` (heurística + `lingua-language-detector`),
reextração cirúrgica via `_extract_single_page_blocks`, validação por lote (`verify_single_batch`)
e emenda atômica (`splice_pages_into_pdf`) em um fluxo reprodutível sem scripts avulsos.
"""
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pymupdf

from .config import WORK_DIR
from .image_editor import render_translated_images
from .pdf_builder import build_translated_pdf
from .pdf_extractor import _extract_single_page_blocks
from .pdf_postprocess import splice_pages_into_pdf
from .proof_sheet import generate_editorial_proof_sheet
from .verifier import verify_single_batch
from .verifier_pdf_scans import scan_compiled_pdf_for_residual_english

def _resolve_project_pdfs(book_id: str, pdf_path: Optional[str] = None) -> Tuple[Path, Path, Path]:
    """Retorna `(project_dir, source_pdf, target_pdf)` validados para o livro informado."""
    project_dir = WORK_DIR / book_id
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Projeto não encontrado: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_pdf = Path(str(manifest.get("source_pdf") or ""))
    if not source_pdf.is_file():
        raise FileNotFoundError(f"PDF fonte não encontrado: {source_pdf}")

    target_pdf = Path(pdf_path).resolve() if pdf_path else None
    brep_path = project_dir / "build_report.json"
    if target_pdf is None and brep_path.is_file():
        raw_out = str(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf") or "").strip()
        if raw_out and Path(raw_out).is_file():
            target_pdf = Path(raw_out)
    if target_pdf is None or not target_pdf.is_file():
        raise FileNotFoundError(
            "PDF final compilado não encontrado. Informe --pdf ou compile o livro antes de rodar fix-residual."
        )
    return project_dir, source_pdf, target_pdf


def _parse_hex_rgb(color: str) -> Optional[Tuple[int, int, int]]:
    """Converte `#rrggbb` ou `#rgb` em `(r, g, b)` (0..255), ou `None` se inválido."""
    c = (color or "").strip().lstrip("#")
    if len(c) == 3 and all(ch in "0123456789abcdefABCDEF" for ch in c):
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return None
    try:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    except ValueError:
        return None


def _is_residual_candidate_block(blk: Dict[str, Any]) -> bool:
    """
    Identifica blocos candidatos à reinjeção de inglês residual de forma agnóstica a editora/tema:
    - qualquer bloco monoespaçado (`font_category == "mono"`) ou comentário de código (`CODE_COMMENT`);
    - qualquer cor cromática de syntax highlighting (`max(r,g,b) - min(r,g,b) >= 25`, independente do tema);
    - qualquer texto claro sobre fundo escuro (`min(r,g,b) >= 150`, ex.: saídas de terminal/LLM).
    """
    if blk.get("font_category") == "mono" or blk.get("type") == "CODE_COMMENT":
        return True
    rgb = _parse_hex_rgb(str(blk.get("color") or ""))
    if rgb is not None:
        mn, mx = min(rgb), max(rgb)
        if (mx - mn) >= 25 or mn >= 150:
            return True
    return False


def scan_and_extract_residual_blocks(
    book_id: str,
    *,
    pdf_path: Optional[str] = None,
    pages: Optional[List[int]] = None,
    extract: bool = False,
) -> Dict[str, Any]:
    """
    Varre o PDF compilado em busca de inglês residual / caixas mistas EN+PT-BR e identifica
    blocos recém-extraíveis nas páginas sinalizadas.

    - `extract=False` (dry-run): apenas reporta as páginas e quantos blocos faltantes seriam extraídos.
    - `extract=True`: injeta os blocos nos lotes `batches/batch_*.json` (substituindo sub-blocos
      antigos redundantes para manter 0 colisões) e grava `work/<book_id>/residual_queue.json`.
    """
    project_dir, source_pdf, target_pdf = _resolve_project_pdfs(book_id, pdf_path=pdf_path)
    scan_res = scan_compiled_pdf_for_residual_english(target_pdf)
    flagged_pages = sorted(
        set(scan_res["dark_box_pages"])
        | set(scan_res["colored_prompt_pages"])
        | set(scan_res["comment_pages"])
        | set(scan_res["mixed_box_pages"])
    )
    target_pages = sorted(set(pages)) if pages else flagged_pages

    batch_files = sorted((project_dir / "batches").glob("batch_*.json"))
    batch_data: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    page_to_batch: Dict[int, str] = {}
    for bf in batch_files:
        data = json.loads(bf.read_text(encoding="utf-8"))
        batch_data[bf.name] = (bf, data)
        for b in data.get("blocks", []):
            page_to_batch.setdefault(int(b["page"]), bf.name)

    injected: List[Dict[str, Any]] = []
    replaced_ids: List[str] = []
    pages_touched: Set[int] = set()
    batches_touched: Set[str] = set()

    if target_pages:
        with pymupdf.open(str(source_pdf)) as doc:
            total_doc_pages = len(doc)
            for pno in target_pages:
                if pno < 1 or pno > total_doc_pages:
                    continue
                bname = page_to_batch.get(pno)
                if not bname:
                    continue
                _bpath, data = batch_data[bname]
                old_blks = [b for b in data.get("blocks", []) if int(b["page"]) == pno]
                existing_ids = {b["id"] for b in data.get("blocks", [])}
                stats = {"SKIP": 0, "MATH_BLOCK": 0, "CODE_BLOCK_LOCKED": 0}
                new_blks = _extract_single_page_blocks(doc[pno - 1], pno, {}, stats)

                to_add: List[Dict[str, Any]] = []
                to_remove: Set[str] = set()
                def _alnum_norm(s: str) -> str:
                    return re.sub(r"[^0-9a-zA-ZÀ-ÿ]+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip().lower()

                for nb in new_blks:
                    if not _is_residual_candidate_block(nb):
                        continue
                    nr = pymupdf.Rect(nb["bbox"])
                    n_area = max(1.0, nr.get_area())
                    nb_alnum = _alnum_norm(nb.get("source_text", ""))
                    skip = False
                    local_rm: Set[str] = set()
                    for ob in old_blks:
                        if (ob.get("translated_text") or "").strip() in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]"):
                            continue
                        orr = pymupdf.Rect(ob["bbox"])
                        inter = nr & orr
                        if inter.is_empty:
                            continue
                        o_area = max(1.0, orr.get_area())
                        cov_n = inter.get_area() / n_area
                        cov_o = inter.get_area() / o_area
                        ob_alnum = _alnum_norm(ob.get("source_text", ""))
                        if (
                            _is_residual_candidate_block(ob)
                            and ob_alnum
                            and len(nb_alnum) >= len(ob_alnum) + 4
                            and ob_alnum in nb_alnum
                        ):
                            local_rm.add(ob["id"])
                            continue
                        if cov_n >= 0.58:
                            skip = True
                            break
                        if (cov_n >= 0.25 or cov_o >= 0.25) and len(nb_alnum) >= 15 and nb_alnum in ob_alnum:
                            skip = True
                            break
                        if cov_o >= 0.35 or cov_n >= 0.35:
                            if _is_residual_candidate_block(ob):
                                local_rm.add(ob["id"])
                            else:
                                skip = True
                                break
                    if skip:
                        continue
                    to_remove.update(local_rm)
                    to_add.append(nb)

                if not to_add:
                    continue

                if extract and to_remove:
                    data["blocks"] = [b for b in data["blocks"] if b["id"] not in to_remove]
                replaced_ids.extend(sorted(to_remove))

                next_num = 1
                for nb in to_add:
                    while f"p{pno:03d}_r{next_num:03d}" in existing_ids:
                        next_num += 1
                    rid = f"p{pno:03d}_r{next_num:03d}"
                    existing_ids.add(rid)
                    if extract:
                        nb["id"] = rid
                        nb["translated_text"] = ""
                        data["blocks"].append(nb)
                    injected.append({
                        "batch": bname,
                        "id": rid,
                        "page": pno,
                        "type": nb.get("type", "PROSE"),
                        "color": nb.get("color"),
                        "orig_line_count": nb.get("orig_line_count"),
                        "target_char_budget": nb.get("target_char_budget"),
                        "protected_tokens": nb.get("protected_tokens", {}),
                        "source_text": nb.get("source_text", ""),
                    })
                pages_touched.add(pno)
                batches_touched.add(bname)

    queue_path = project_dir / "residual_queue.json"
    if extract and injected:
        for bname in sorted(batches_touched):
            bpath, data = batch_data[bname]
            data["blocks"].sort(key=lambda b: (int(b["page"]), float(b["bbox"][1]), float(b["bbox"][0])))
            bpath.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        queue_payload = {
            "book_id": book_id,
            "target_pdf": str(target_pdf),
            "scan_before": {
                "pages_count": scan_res["pages_count"],
                "dark_box_pages_count": len(scan_res["dark_box_pages"]),
                "mixed_box_pages_count": len(scan_res["mixed_box_pages"]),
                "colored_prompt_pages_count": len(scan_res["colored_prompt_pages"]),
                "comment_pages_count": len(scan_res["comment_pages"]),
            },
            "pages_touched": sorted(pages_touched),
            "batches_touched": sorted(batches_touched),
            "replaced_subblocks": sorted(replaced_ids),
            "blocks": injected,
        }
        queue_path.write_text(json.dumps(queue_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "action": "fix-residual",
        "mode": "extract" if extract else "scan",
        "book_id": book_id,
        "output_pdf": str(target_pdf),
        "residual_scan": scan_res,
        "extractable_blocks_count": len(injected),
        "replaced_subblocks_count": len(replaced_ids),
        "extractable_pages": sorted(pages_touched),
        "extractable_batches": sorted(batches_touched),
        "queue_path": str(queue_path) if (extract and injected) else None,
        "sample_blocks": injected[:15],
    }


def apply_residual_queue(
    book_id: str,
    *,
    pdf_path: Optional[str] = None,
    no_proof: bool = False,
) -> Dict[str, Any]:
    """
    Valida que 100% dos blocos da fila `work/<book_id>/residual_queue.json` foram traduzidos e
    aprovados no `check-batch`, aplica `patch-pages` atômico nas páginas afetadas e reexecuta
    o scanner `residual_english` reportando o delta antes → depois.
    """
    project_dir, _source_pdf, target_pdf = _resolve_project_pdfs(book_id, pdf_path=pdf_path)
    queue_path = project_dir / "residual_queue.json"
    if not queue_path.is_file():
        raise FileNotFoundError(
            f"Fila residual não encontrada: {queue_path}. Rode primeiro `fix-residual {book_id} --extract`."
        )

    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    pages = [int(p) for p in queue.get("pages_touched", [])]
    batches = list(queue.get("batches_touched", []))
    queued_ids = {b["id"]: b["batch"] for b in queue.get("blocks", [])}
    if not pages or not batches:
        return {
            "action": "fix-residual",
            "mode": "apply",
            "status": "NOOP",
            "book_id": book_id,
            "message": "Fila residual vazia — nenhuma página pendente para emendar.",
        }

    # 1) Garante que 100% dos blocos enfileirados foram traduzidos
    untranslated: List[Dict[str, Any]] = []
    for bname in batches:
        bp = project_dir / "batches" / bname
        data = json.loads(bp.read_text(encoding="utf-8"))
        for b in data.get("blocks", []):
            if b["id"] in queued_ids and not str(b.get("translated_text") or "").strip():
                untranslated.append({"batch": bname, "id": b["id"], "page": b["page"]})
    if untranslated:
        return {
            "action": "fix-residual",
            "mode": "apply",
            "status": "PENDING_TRANSLATION",
            "book_id": book_id,
            "untranslated_count": len(untranslated),
            "untranslated_sample": untranslated[:20],
        }

    # 2) Valida todos os lotes tocados via check-batch (auto_fix=True)
    batch_checks = [verify_single_batch(book_id, bname, auto_fix=True) for bname in batches]
    failed_batches = [r for r in batch_checks if r.get("status") != "PASSED"]
    if failed_batches:
        return {
            "action": "fix-residual",
            "mode": "apply",
            "status": "BATCH_CHECK_FAILED",
            "book_id": book_id,
            "failed_batches": failed_batches,
        }

    # 3) Emenda atômica das páginas afetadas (idêntica a patch-pages)
    img_res = render_translated_images(book_id, only_pages=pages)
    with tempfile.NamedTemporaryFile(suffix=".pdf", prefix="vertopress_res_", delete=False) as tf:
        tmp_patch = Path(tf.name)
    try:
        build_res = build_translated_pdf(
            book_id,
            output_path=tmp_patch,
            only_pages=pages,
            write_build_report=False,
        )
        splice_res = splice_pages_into_pdf(target_pdf, tmp_patch, pages)
    finally:
        if tmp_patch.exists():
            tmp_patch.unlink()

    proof_res: Dict[str, Any] = {}
    if not no_proof:
        proof_res = generate_editorial_proof_sheet(
            book_id,
            translated_pdf_path=target_pdf,
            pages=pages,
            max_pages=len(pages),
            stratified=False,
        )

    # 4) Re-audita inglês residual após emenda para confirmar melhoria objetiva
    scan_after = scan_compiled_pdf_for_residual_english(target_pdf)
    return {
        "action": "fix-residual",
        "mode": "apply",
        "status": "APPLIED",
        "book_id": book_id,
        "output_pdf": str(target_pdf),
        "patched_pages": splice_res["patched_pages"],
        "patched_count": splice_res["patched_count"],
        "toc_entries": splice_res["toc_entries"],
        "images_rendered": img_res["rendered_count"],
        "replaced_images_count": build_res.get("replaced_images_count", 0),
        "glyph_overlaps_count": proof_res.get("glyph_overlaps_count", 0) if proof_res else None,
        "html_proof_sheet": proof_res.get("html_proof_sheet") if proof_res else None,
        "scan_before": queue.get("scan_before"),
        "scan_after": {
            "pages_count": scan_after["pages_count"],
            "dark_box_pages_count": len(scan_after["dark_box_pages"]),
            "mixed_box_pages_count": len(scan_after["mixed_box_pages"]),
            "colored_prompt_pages_count": len(scan_after["colored_prompt_pages"]),
            "comment_pages_count": len(scan_after["comment_pages"]),
        },
    }
