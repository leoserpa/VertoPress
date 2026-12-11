"""
Gerador de Folha de Contato Editorial (Proof Sheet HTML & Markdown):
Seleciona automaticamente as páginas mais densas e representativas do livro traduzido
(capa, contracapa, sumário, índice, páginas com equações vetoriais, tabelas e diagramas),
renderiza provas lado a lado (EN vs PT-BR) e gera um relatório visual interativo.
"""
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pymupdf
from PIL import Image

from .config import OUTPUT_DIR, WORK_DIR
from .pdf_builder import load_all_project_blocks
from .verifier import _save_page_comparison, scan_compiled_pdf_for_glyph_overlaps


def _collect_mixed_box_pages_for_proof(
    project_dir: Path,
    manifest: Dict[str, Any],
    translated_pdf_path: Optional[Path] = None,
) -> List[int]:
    """
    Obtém páginas com caixas mistas EN/PT-BR para inclusão automática na prancha estratificada:
    1. Reutiliza `audit_report.json` (`compiled_pdf_qa.residual_english.mixed_box_pages`) em O(1) quando presente.
    2. Caso contrário, se houver PDF compilado com até 80 páginas, executa `scan_compiled_pdf_for_residual_english`.
    """
    audit_rep_path = project_dir / "audit_report.json"
    if audit_rep_path.exists():
        try:
            adata = json.loads(audit_rep_path.read_text(encoding="utf-8"))
            cached = (
                (adata.get("compiled_pdf_qa") or {})
                .get("residual_english", {})
                .get("mixed_box_pages")
            )
            if isinstance(cached, list) and cached:
                return [int(p) for p in cached if isinstance(p, int)]
        except Exception:
            pass

    cand_pdf = translated_pdf_path
    if cand_pdf is None:
        brep_path = project_dir / "build_report.json"
        if brep_path.exists():
            try:
                raw_out = str(json.loads(brep_path.read_text(encoding="utf-8")).get("output_pdf") or "").strip()
                if raw_out and Path(raw_out).is_file():
                    cand_pdf = Path(raw_out)
            except Exception:
                cand_pdf = None
    if cand_pdf is None or not cand_pdf.is_file():
        return []

    try:
        with pymupdf.open(str(cand_pdf)) as doc:
            if len(doc) > 80:
                return []
        from .verifier_pdf_scans import scan_compiled_pdf_for_residual_english

        sp, ep = manifest.get("extracted_page_range", [1, int(manifest.get("total_pages", 1))])
        res = scan_compiled_pdf_for_residual_english(cand_pdf, start_page=int(sp), end_page=int(ep))
        return [int(p) for p in (res.get("mixed_box_pages") or [])]
    except Exception:
        return []


def select_high_density_proof_pages(
    book_id: str,
    max_pages: int = 10,
    stratified: bool = True,
    translated_pdf_path: Optional[Path] = None,
) -> List[int]:
    """
    Seleciona até `max_pages` páginas críticas do livro cobrindo de forma estratificada as 5 categorias de risco:
    1. Capa (1), Sumário (TOC) e abertura de Prefácio ('sobre este livro')
    2. Páginas com gráficos/equações em curvas vetoriais (`erase_vector_drawings`, `rotation: 90`, `vector_fraction`)
    3. Páginas com texto em arco circular (`circular_arc`)
    4. Páginas com maior densidade de rótulos de diagrama (`DIAGRAM_LABEL`)
    5. Última página / Índice Remissivo (A–Z)
    """
    project_dir = WORK_DIR / book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    total_pages = int(manifest.get("total_pages", 1))
    sp, ep = manifest.get("extracted_page_range", [1, total_pages])
    blocks = load_all_project_blocks(book_id)

    selected: List[int] = []
    if sp == 1:
        selected.append(1)

    if stratified:
        # Sempre inclui a folha de rosto / página pré-textual inicial (pág. 2) e a primeira abertura
        # de capítulo (título >= 18pt no topo da página) para capturar defeitos de capa, folha de rosto
        # e cabeçalhos de capítulo antes da entrega.
        if sp <= 2 <= ep and 2 not in selected and len(selected) < max_pages - 2:
            selected.append(2)

        chapter_opener_page: Optional[int] = None
        fallback_heading_page: Optional[int] = None
        for b in sorted(blocks, key=lambda x: (int(x["page"]), float(x["bbox"][1]))):
            p_b = int(b["page"])
            if p_b < 3 or p_b in selected:
                continue
            fsize = float(b.get("font_size") or 0.0)
            by0 = float((b.get("bbox") or [0, 999, 0, 999])[1])
            if fsize >= 18.0 and by0 <= 260.0:
                plain_h = str(b.get("source_text") or "").strip()
                if fallback_heading_page is None:
                    fallback_heading_page = p_b
                if any(
                    plain_h.lower().startswith(pref)
                    for pref in ("chapter", "capítulo", "part ", "parte ", "1 ", "1.", "2 ", "2.")
                ):
                    chapter_opener_page = p_b
                    break
        opener_pick = chapter_opener_page or fallback_heading_page
        if opener_pick is not None and opener_pick not in selected and len(selected) < max_pages - 2:
            selected.append(opener_pick)

        try:
            from .layout_doctor import diagnose_and_heal_project_layout
            doc_rep = diagnose_and_heal_project_layout(book_id, auto_fix=False)
            cats = doc_rep.get("stratified_qa_categories", {})
            for key in ("toc_pages", "frontmatter_pages", "code_listing_pages", "vector_chart_pages", "hybrid_screenshot_pages"):
                for p in (cats.get(key) or [])[:2]:
                    if p not in selected and len(selected) < max_pages - 2:
                        selected.append(p)
        except Exception:
            pass

        # Inclui automaticamente até 2 páginas com caixas mistas EN/PT-BR para inspeção visual obrigatória
        for p in _collect_mixed_box_pages_for_proof(project_dir, manifest, translated_pdf_path=translated_pdf_path)[:2]:
            if sp <= p <= ep and p not in selected and len(selected) < max_pages - 1:
                selected.append(p)

    eq_pages = sorted({
        int(b["page"]) for b in blocks
        if b.get("vector_fraction") or b.get("erase_vector_drawings") or int(b.get("rotation", 0)) in (90, 270) or b.get("type") == "MATH_BLOCK"
    })
    arc_pages = sorted({int(b["page"]) for b in blocks if b.get("circular_arc")})
    for p in (eq_pages[:2] + arc_pages[:2]):
        if p not in selected and len(selected) < max_pages - 1:
            selected.append(p)

    # Ranking de páginas por contagem de DIAGRAM_LABEL + blocos totais
    score_by_page: Dict[int, int] = {}
    for b in blocks:
        p = int(b["page"])
        w = 3 if b.get("type") == "DIAGRAM_LABEL" else 1
        score_by_page[p] = score_by_page.get(p, 0) + w

    for p, _ in sorted(score_by_page.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(selected) >= max_pages - 1:
            break
        if p not in selected:
            selected.append(p)

    if ep not in selected:
        selected.append(ep)

    return sorted(selected[:max_pages])


def generate_editorial_proof_sheet(
    book_id: str,
    translated_pdf_path: Optional[Path] = None,
    pages: Optional[List[int]] = None,
    max_pages: int = 10,
    dpi: int = 130,
    stratified: bool = True,
) -> Dict[str, Any]:
    """
    Renderiza as pranchas comparativas Lado a Lado (EN vs PT-BR) das páginas selecionadas
    e gera `work/<book_id>/proofs/proof_sheet.html` e `work/<book_id>/proofs/proof_sheet.md`.
    """
    project_dir = WORK_DIR / book_id
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    source_pdf = Path(manifest["source_pdf"])

    if translated_pdf_path is None:
        build_rep_path = project_dir / "build_report.json"
        if build_rep_path.exists():
            rep = json.loads(build_rep_path.read_text(encoding="utf-8"))
            cand = Path(rep.get("output_pdf", ""))
            if cand.exists():
                translated_pdf_path = cand
        if translated_pdf_path is None:
            translated_pdf_path = OUTPUT_DIR / f"{source_pdf.stem}_PT-BR.pdf"

    target_pages = (
        pages
        if pages
        else select_high_density_proof_pages(
            book_id,
            max_pages=max_pages,
            stratified=stratified,
            translated_pdf_path=translated_pdf_path,
        )
    )
    proofs_dir = project_dir / "proofs"
    proofs_dir.mkdir(parents=True, exist_ok=True)

    blocks = load_all_project_blocks(book_id)
    blocks_by_p: Dict[int, List[Dict[str, Any]]] = {}
    for b in blocks:
        blocks_by_p.setdefault(int(b["page"]), []).append(b)

    rendered_entries: List[Dict[str, Any]] = []
    if source_pdf.exists() and translated_pdf_path and translated_pdf_path.exists():
        src_doc = pymupdf.open(str(source_pdf))
        trn_doc = pymupdf.open(str(translated_pdf_path))
        start_p = int(manifest.get("extracted_page_range", [1, len(trn_doc)])[0])
        try:
            for pnum in target_pages:
                t_idx = (pnum - start_p) if len(trn_doc) < len(src_doc) else (pnum - 1)
                if not (1 <= pnum <= len(src_doc)) or not (0 <= t_idx < len(trn_doc)):
                    continue
                out_png = proofs_dir / f"page_{pnum:03d}_comparison.png"
                p_orig = Image.open(io.BytesIO(src_doc[pnum - 1].get_pixmap(dpi=dpi).tobytes("png")))
                p_tran = Image.open(io.BytesIO(trn_doc[t_idx].get_pixmap(dpi=dpi).tobytes("png")))
                _save_page_comparison(p_orig, p_tran, pnum, out_png)
                p_blks = blocks_by_p.get(pnum, [])
                diag_cnt = sum(1 for b in p_blks if b.get("type") == "DIAGRAM_LABEL")
                rendered_entries.append({
                    "page": pnum,
                    "proof_image": out_png.name,
                    "proof_path": str(out_png),
                    "total_blocks": len(p_blks),
                    "diagram_labels": diag_cnt,
                })
        finally:
            src_doc.close()
            trn_doc.close()

        overlaps = scan_compiled_pdf_for_glyph_overlaps(translated_pdf_path, pages=target_pages)
    else:
        overlaps = []

    overlap_by_page: Dict[int, int] = {}
    for ov in overlaps:
        p = int(ov["page"])
        overlap_by_page[p] = overlap_by_page.get(p, 0) + 1

    for entry in rendered_entries:
        entry["glyph_overlaps"] = overlap_by_page.get(entry["page"], 0)

    # 1. Gera Markdown
    md_lines = [
        f"# 📋 Folha de Contato Editorial — `{book_id}`",
        "",
        f"- **Editora detectada**: `{manifest.get('publisher_name', 'Manning Publications')}`",
        f"- **PDF Traduzido**: `{translated_pdf_path}`",
        f"- **Páginas auditadas na prancha**: `{len(rendered_entries)}`",
        f"- **Colisões de glifos nas páginas auditadas**: `{len(overlaps)}`",
        "",
        "| Página | Blocos | Rótulos de Diagrama | Colisões de Glifos | Prova Visual |",
        "| :---: | :---: | :---: | :---: | :--- |",
    ]
    for e in rendered_entries:
        status_badge = "✅ 0 colisões" if e["glyph_overlaps"] == 0 else f"⚠️ {e['glyph_overlaps']} colisões"
        md_lines.append(
            f"| **{e['page']}** | {e['total_blocks']} | {e['diagram_labels']} | {status_badge} | `{e['proof_image']}` |"
        )
    md_path = proofs_dir / "proof_sheet.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. Gera HTML Galeria Visual Lado a Lado
    cards_html = []
    for e in rendered_entries:
        badge_cls = "ok" if e["glyph_overlaps"] == 0 else "warn"
        badge_txt = "0 Colisões de Glifos" if e["glyph_overlaps"] == 0 else f"{e['glyph_overlaps']} Colisões"
        cards_html.append(
            f"""
            <div class="card">
              <div class="card-header">
                <span><strong>Página {e['page']}</strong> — {e['total_blocks']} blocos ({e['diagram_labels']} rótulos de diagrama)</span>
                <span class="badge {badge_cls}">{badge_txt}</span>
              </div>
              <a href="{e['proof_image']}" target="_blank">
                <img src="{e['proof_image']}" alt="Página {e['page']} EN vs PT-BR" loading="lazy" />
              </a>
            </div>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <title>Folha de Contato Editorial — {book_id}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #111827; color: #f3f4f6; margin: 0; padding: 24px; }}
    h1 {{ margin-top: 0; font-size: 22px; }}
    .meta {{ color: #9ca3af; margin-bottom: 20px; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 20px; }}
    .card {{ background: #1f2937; border: 1px solid #374151; border-radius: 10px; overflow: hidden; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; font-size: 13px; background: #111827; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }}
    .badge.ok {{ background: #065f46; color: #6ee7b7; }}
    .badge.warn {{ background: #92400e; color: #fde68a; }}
    .card img {{ width: 100%; display: block; }}
  </style>
</head>
<body>
  <h1>📋 Folha de Contato Editorial — {book_id}</h1>
  <div class="meta">PDF: {translated_pdf_path} • {len(rendered_entries)} páginas de alta densidade • {len(overlaps)} colisões</div>
  <div class="grid">
    {''.join(cards_html)}
  </div>
</body>
</html>
"""
    html_path = proofs_dir / "proof_sheet.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "book_id": book_id,
        "pages": [e["page"] for e in rendered_entries],
        "rendered_count": len(rendered_entries),
        "glyph_overlaps_count": len(overlaps),
        "html_proof_sheet": str(html_path),
        "markdown_proof_sheet": str(md_path),
    }
