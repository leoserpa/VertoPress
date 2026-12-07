#!/usr/bin/env python3
"""
Gera um livro técnico sintético completo em inglês (3 páginas) em `input/distributed_systems_sample.pdf`
para testar todos os recursos do Tradutor Editorial de Livros em PDF (EN -> PT-BR):
- Página 1: Capa artística rasterizada com título, subtítulo e selo de edição integrados à arte.
- Página 2: Capítulo técnico com parágrafos rich-text (negrito, itálico, código inline, matemática inline),
  caixa de destaque colorida (WARNING), bloco de código Python com comentários e equação matemática isolada.
- Página 3: Diagrama rasterizado (fluxograma PNG com caixas e setas), diagrama vetorial nativo do PDF e texto analítico.
- Sumário interativo (Bookmarks / TOC).
"""
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf

from src.config import INPUT_DIR
from src.font_manager import get_pillow_font_path


def _create_raster_cover_image(width: int = 800, height: int = 1100) -> bytes:
    """Cria uma imagem de capa de livro técnico com arte geométrica, gradiente e textos em inglês."""
    # Gradiente azul-petróleo escuro sofisticado
    y_idx = np.linspace(0, 1, height)[:, None]
    x_idx = np.linspace(0, 1, width)[None, :]
    r = (14 + 24 * y_idx + 12 * x_idx).astype(np.uint8)
    g = (25 + 48 * y_idx + 18 * (1 - x_idx)).astype(np.uint8)
    b = (48 + 75 * y_idx + 25 * x_idx).astype(np.uint8)
    rgb = np.stack([np.broadcast_to(r, (height, width)), np.broadcast_to(g, (height, width)), np.broadcast_to(b, (height, width))], axis=2)

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)

    # Arte geométrica da capa (rede de nós distribuídos na metade inferior)
    nodes = [
        (160, 680), (320, 620), (490, 660), (650, 610),
        (220, 810), (410, 770), (590, 820),
        (310, 930), (510, 910),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (0, 4), (1, 4), (1, 5), (2, 5), (2, 6), (3, 6), (4, 5), (5, 6), (4, 7), (5, 7), (5, 8), (6, 8), (7, 8)]
    for i, j in edges:
        draw.line([nodes[i], nodes[j]], fill=(60, 165, 210), width=3)
    for nx, ny in nodes:
        draw.ellipse([nx - 16, ny - 16, nx + 16, ny + 16], fill=(20, 110, 160), outline=(120, 225, 255), width=3)
        draw.ellipse([nx - 6, ny - 6, nx + 6, ny + 6], fill=(180, 245, 255))

    # Moldura superior e faixa de destaque
    draw.rectangle([50, 65, width - 50, 125], fill=(22, 130, 175))
    draw.rectangle([50, 160, width - 50, 490], fill=(16, 33, 58), outline=(70, 160, 210), width=2)
    draw.rectangle([180, 1000, width - 180, 1055], fill=(18, 40, 68))

    f_badge = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 26)
    f_title = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 46)
    f_sub = ImageFont.truetype(get_pillow_font_path("sans", bold=False), 26)
    f_ed = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 24)

    # Textos em inglês bem definidos para detecção OCR e tradução visual
    draw.text((215, 80), "ENTERPRISE ENGINEERING SERIES", font=f_badge, fill=(245, 252, 255))
    draw.text((115, 210), "DISTRIBUTED SYSTEMS", font=f_title, fill=(255, 255, 255))
    draw.text((195, 285), "ARCHITECTURE", font=f_title, fill=(110, 231, 183))
    draw.text((125, 390), "HIGH PERFORMANCE COMPUTING", font=f_sub, fill=(210, 225, 245))
    draw.text((285, 1014), "SECOND EDITION", font=f_ed, fill=(255, 215, 110))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_raster_flowchart_image(width: int = 720, height: int = 210) -> bytes:
    """Cria uma imagem PNG de fluxograma técnico com 3 caixas e setas com rótulos em inglês."""
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, width - 3, height - 3], outline=(203, 213, 225), width=2)

    boxes = [
        ([30, 55, 220, 155], (224, 242, 254), (2, 132, 199), "CLIENT REQUEST"),
        ([265, 55, 455, 155], (220, 252, 231), (22, 163, 74), "LOAD BALANCER"),
        ([500, 55, 690, 155], (254, 243, 199), (217, 119, 6), "STORAGE ENGINE"),
    ]
    font = ImageFont.truetype(get_pillow_font_path("sans", bold=True), 19)

    for coords, fill_c, border_c, label in boxes:
        draw.rectangle(coords, fill=fill_c, outline=border_c, width=3)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        cx = (coords[0] + coords[2]) / 2 - tw / 2
        cy = (coords[1] + coords[3]) / 2 - th / 2 - 2
        draw.text((cx, cy), label, font=font, fill=(15, 23, 42))

    # Setas conectando as caixas
    for sx, ex in [(222, 263), (457, 498)]:
        draw.line([(sx, 105), (ex, 105)], fill=(71, 85, 105), width=4)
        draw.polygon([(ex, 105), (ex - 10, 98), (ex - 10, 112)], fill=(71, 85, 105))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_sample_book() -> Path:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = INPUT_DIR / "distributed_systems_sample.pdf"

    doc = pymupdf.open()

    # =========================================================================
    # PÁGINA 1: CAPA RASTERIZADA DE ALTA RESOLUÇÃO
    # =========================================================================
    p1 = doc.new_page(width=595, height=842)
    cover_bytes = _create_raster_cover_image()
    p1.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=cover_bytes)

    # =========================================================================
    # PÁGINA 2: PROSA TÉCNICA, CALLOUT COLORIDO, CÓDIGO COM COMENTÁRIOS E MATEMÁTICA
    # =========================================================================
    p2 = doc.new_page(width=595, height=842)

    # Título do Capítulo
    p2.insert_text((50, 62), "Chapter 1: Distributed Consensus and Memory Allocation", fontsize=17, fontname="tiro", color=(0.08, 0.18, 0.36))

    # Parágrafo 1 com texto normal + código inline em Courier + itálico
    p2.insert_text((50, 96), "Modern distributed databases rely on deterministic state machines to maintain", fontsize=11, fontname="tiro")
    p2.insert_text((50, 112), "fault tolerance across unreliable networks. When a user updates a configuration", fontsize=11, fontname="tiro")
    p2.insert_text((50, 128), "file on the primary node, the engine invokes", fontsize=11, fontname="tiro")
    p2.insert_text((262, 128), "raft_node.replicate()", fontsize=10.5, fontname="cour", color=(0.65, 0.08, 0.18))
    p2.insert_text((394, 128), "to synchronize replicas.", fontsize=11, fontname="tiro")

    # Caixa de Destaque Colorida (WARNING Callout)
    callout_rect = pymupdf.Rect(50, 152, 545, 222)
    p2.draw_rect(callout_rect, color=(0.82, 0.45, 0.05), fill=(1.0, 0.96, 0.88), width=1.5)
    p2.insert_text((62, 172), "WARNING: Memory Buffer and Split-Brain Prevention", fontsize=11.5, fontname="tibo", color=(0.65, 0.28, 0.0))
    p2.insert_text((62, 192), "Never commit a transaction to the local storage screen or disk file before receiving", fontsize=10.2, fontname="tiro", color=(0.2, 0.15, 0.05))
    p2.insert_text((62, 207), "acknowledgment from a strict quorum of active cluster nodes.", fontsize=10.2, fontname="tiro", color=(0.2, 0.15, 0.05))

    # Subtítulo
    p2.insert_text((50, 255), "1.1 Quorum Verification Implementation", fontsize=13.5, fontname="tibo", color=(0.08, 0.18, 0.36))

    p2.insert_text((50, 278), "The following listing demonstrates how the coordinator thread validates cluster health:", fontsize=11, fontname="tiro")

    # Bloco de Código (fundo cinza claro + fonte monoespaçada + comentários traduzíveis)
    code_rect = pymupdf.Rect(50, 294, 545, 405)
    p2.draw_rect(code_rect, color=(0.78, 0.82, 0.88), fill=(0.95, 0.96, 0.98), width=1.0)
    code_lines = [
        (62, 314, "def verify_cluster_quorum(active_nodes, total_nodes):"),
        (62, 332, "    quorum_limit = (total_nodes // 2) + 1  # Calculate strict majority threshold"),
        (62, 350, "    if len(active_nodes) < quorum_limit:"),
        (62, 368, "        raise RuntimeError('Quorum lost')  # Abort write operation immediately"),
        (62, 386, "    return True                            # Cluster is healthy and ready"),
    ]
    for cx, cy, ctext in code_lines:
        p2.insert_text((cx, cy), ctext, fontsize=9.2, fontname="cour", color=(0.12, 0.16, 0.24))

    # Seção de Matemática Acadêmica
    p2.insert_text((50, 440), "1.2 Asymptotic Replication Latency Bound", fontsize=13.5, fontname="tibo", color=(0.08, 0.18, 0.36))
    p2.insert_text((50, 463), "Given network variance, the expected commit latency satisfies the analytical bound:", fontsize=11, fontname="tiro")

    # Equação Matemática Isolada (deve ser classificada como MATH_BLOCK e mantida intocada)
    math_rect = pymupdf.Rect(120, 480, 475, 515)
    p2.draw_rect(math_rect, color=(0.85, 0.88, 0.92), fill=(0.98, 0.99, 1.0), width=0.8)
    p2.insert_text((155, 502), "L(n) = ∑ w_i · log(P_i) + Δ_net ≤ 2 · RTT_max", fontsize=12, fontname="tiit", color=(0.1, 0.1, 0.2))

    p2.insert_text((50, 542), "Optimization of network buffers ensures that system throughput scales linearly.", fontsize=11, fontname="tiro")

    # =========================================================================
    # PÁGINA 3: DIAGRAMA RASTERIZADO (PNG) + DIAGRAMA VETORIAL NATIVO DO PDF
    # =========================================================================
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 62), "1.3 Data Ingestion Pipeline and Vector Topology", fontsize=15, fontname="tibo", color=(0.08, 0.18, 0.36))
    p3.insert_text((50, 88), "Figure 1.1 illustrates the high-level request routing architecture across tiers:", fontsize=11, fontname="tiro")

    # Insere o fluxograma rasterizado (PNG)
    flow_bytes = _create_raster_flowchart_image()
    p3.insert_image(pymupdf.Rect(50, 105, 545, 250), stream=flow_bytes)
    p3.insert_text((155, 268), "Figure 1.1: Distributed request routing and storage pipeline.", fontsize=9.8, fontname="tiit", color=(0.3, 0.35, 0.4))

    # Subtítulo para o Diagrama Vetorial Nativo
    p3.insert_text((50, 315), "1.4 Native Vector State Machine Diagram", fontsize=13.5, fontname="tibo", color=(0.08, 0.18, 0.36))
    p3.insert_text((50, 338), "The internal parser transitions through three vector stages during execution:", fontsize=11, fontname="tiro")

    # Diagrama Vetorial Nativo do PDF (caixas desenhadas com page.draw_rect + rótulos DIAGRAM_LABEL)
    vec_boxes = [
        (pymupdf.Rect(55, 360, 195, 415), (0.91, 0.95, 1.0), (0.15, 0.40, 0.75), "Input Buffer"),
        (pymupdf.Rect(228, 360, 368, 415), (0.91, 0.98, 0.93), (0.12, 0.58, 0.30), "Syntax Parser"),
        (pymupdf.Rect(401, 360, 541, 415), (1.0, 0.95, 0.88), (0.80, 0.42, 0.08), "Query Executor"),
    ]
    for vrect, vfill, vstroke, vlabel in vec_boxes:
        p3.draw_rect(vrect, color=vstroke, fill=vfill, width=1.8)
        p3.insert_text((vrect.x0 + 24, vrect.y0 + 32), vlabel, fontsize=11, fontname="hebo", color=(0.1, 0.15, 0.22))

    # Setas vetoriais entre as caixas
    for ax1, ax2 in [(197, 226), (370, 399)]:
        p3.draw_line((ax1, 387), (ax2, 387), color=(0.3, 0.35, 0.42), width=2)

    p3.insert_text((50, 455), "Each stage validates data integrity before forwarding memory pages to the user.", fontsize=11, fontname="tiro")

    # Sumário Interativo (TOC / Bookmarks)
    doc.set_toc([
        [1, "Cover", 1],
        [1, "Chapter 1: Distributed Consensus and Memory Allocation", 2],
        [2, "1.1 Quorum Verification Implementation", 2],
        [2, "1.2 Asymptotic Replication Latency Bound", 2],
        [2, "1.3 Data Ingestion Pipeline and Vector Topology", 3],
        [2, "1.4 Native Vector State Machine Diagram", 3],
    ])

    doc.save(str(out_pdf))
    doc.close()
    return out_pdf


if __name__ == "__main__":
    path = create_sample_book()
    print(f"Livro técnico de teste gerado em: {path}")
