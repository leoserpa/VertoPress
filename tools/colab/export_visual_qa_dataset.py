#!/usr/bin/env python3
"""
Gera dataset limpo de QA Visual a partir dos PDFs originais em inglês (sem usar
livros traduzidos não revisados) para treino do "Olho Mecânico" (`MobileNetV3-Small`
destilado de `ConvNeXt-Small` em ONNX INT8) no Google Colab Pro.

Cada amostra é salva como imagem RGB `320x416` representando os 3 canais estruturais:
  - R = Página EN original (grayscale)
  - G = Página PT simulada (grayscale)
  - B = |EN - PT| (mapa de divergência absoluta)

Multi-rótulo (6 defeitos):
  0: clipped_or_missing       (texto cortado ou bloco/título que sumiu)
  1: misaligned_or_shifted    (tabela/coluna ou bloco desalinhado)
  2: overlap_or_merged        (texto grudado ou sobreposto)
  3: weight_or_font_mismatch  (negrito perdido ou peso muito diferente)
  4: margin_overflow          (estouro de margem direita)
  5: artifact_or_underline    (sublinhado indevido ou artefato/risca)

Saída: `work/vertopress_visual_qa_dataset.zip`
"""
from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS_DIR = Path.home() / "Downloads"
OUT_ZIP = ROOT / "work" / "vertopress_visual_qa_dataset.zip"

IMG_W, IMG_H = 320, 416
MAX_TOTAL_PAGES = 1500
MAX_PAGES_PER_BOOK = 90

DEFECT_NAMES = [
    "clipped_or_missing",
    "misaligned_or_shifted",
    "overlap_or_merged",
    "weight_or_font_mismatch",
    "margin_overflow",
    "artifact_or_underline",
]


def _render_page_gray_and_blocks(
    page: pymupdf.Page,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    rect = page.rect
    sx = IMG_W / max(rect.width, 1.0)
    sy = IMG_H / max(rect.height, 1.0)
    mat = pymupdf.Matrix(sx, sy)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    if arr.shape != (IMG_H, IMG_W):
        arr = cv2.resize(arr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)

    bboxes: List[Tuple[int, int, int, int]] = []
    for blk in page.get_text("blocks"):
        if len(blk) < 7 or blk[6] != 0:
            continue
        txt = (blk[4] or "").strip()
        if len(txt) < 8:
            continue
        x0 = max(0, min(IMG_W - 2, int(round(blk[0] * sx))))
        y0 = max(0, min(IMG_H - 2, int(round(blk[1] * sy))))
        x1 = max(x0 + 4, min(IMG_W, int(round(blk[2] * sx))))
        y1 = max(y0 + 4, min(IMG_H, int(round(blk[3] * sy))))
        if (x1 - x0) >= 24 and (y1 - y0) >= 7:
            bboxes.append((x0, y0, x1, y1))

    return arr, bboxes


def _simulate_valid_translation(
    gray: np.ndarray,
    bboxes: List[Tuple[int, int, int, int]],
    rng: random.Random,
) -> np.ndarray:
    """
    Aplica perturbações VÁLIDAS e REALISTAS de tradução EN -> PT-BR dentro dos mesmos bboxes:
    - Permuta trechos horizontais dentro das linhas (simulando palavras diferentes em PT-BR);
    - Varia largura da linha (0.90..1.08) ancorada à esquerda dentro da margem;
    - Pequena variação de nitidez/contraste de fonte.
    Isso elimina qualquer atalho de pixel na classe OK e evita falsos alarmes em páginas PT-BR reais.
    """
    out = gray.copy()
    if not bboxes:
        return out

    chosen = rng.sample(bboxes, k=max(1, int(len(bboxes) * rng.uniform(0.65, 0.95))))
    for x0, y0, x1, y1 in chosen:
        patch = out[y0:y1, x0:x1].copy()
        ph, pw = patch.shape
        if ph < 6 or pw < 20:
            continue
        bg = int(np.percentile(patch, 95))

        # Permuta blocos de palavras ao longo de cada faixa horizontal (muda letras, mantém estrutura de linha!)
        row_step = max(6, min(10, ph))
        for ry in range(0, ph, row_step):
            ry_end = min(ph, ry + row_step)
            strip = patch[ry:ry_end, :]
            if pw >= 48:
                n_chunks = rng.randint(2, min(5, pw // 18))
                xs = [int(round(i * pw / n_chunks)) for i in range(n_chunks + 1)]
                chunks = [strip[:, xs[i] : xs[i + 1]] for i in range(n_chunks)]
                rng.shuffle(chunks)
                patch[ry:ry_end, :] = np.concatenate(chunks, axis=1)

        # Expansão/contração natural EN -> PT-BR dentro da coluna
        scale_x = rng.uniform(0.91, 1.07)
        new_w = max(14, min(IMG_W - x0 - 6, int(round(pw * scale_x))))
        resized = cv2.resize(patch, (new_w, ph), interpolation=cv2.INTER_LINEAR)
        out[y0:y1, x0:x1] = bg
        paste_w = min(new_w, IMG_W - x0)
        out[y0:y1, x0 : x0 + paste_w] = resized[:, :paste_w]

    if rng.random() < 0.6:
        alpha = rng.uniform(0.94, 1.06)
        out = np.clip(out.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return out


def _inject_defects(
    base_pt: np.ndarray,
    bboxes: List[Tuple[int, int, int, int]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[int]]:
    """Injeta 1 ou 2 defeitos tipográficos realistas em cima de uma página válida."""
    out = base_pt.copy()
    labels = [0] * len(DEFECT_NAMES)
    if not bboxes:
        return out, labels

    n_defects = 1 if rng.random() < 0.72 else 2
    chosen_types = rng.sample(range(len(DEFECT_NAMES)), k=n_defects)

    for d_idx in chosen_types:
        x0, y0, x1, y1 = rng.choice(bboxes)
        patch = out[y0:y1, x0:x1].copy()
        ph, pw = patch.shape
        bg = int(np.percentile(patch, 95))

        if d_idx == 0:  # clipped_or_missing
            if rng.random() < 0.45:
                # Bloco inteiro sumiu (título ou rótulo omitido)
                out[y0:y1, x0:x1] = bg
            else:
                # Corta a metade inferior ou a faixa direita do bloco (truncamento MuPDF)
                if rng.random() < 0.7:
                    cut_y = y0 + max(3, int(ph * rng.uniform(0.42, 0.72)))
                    out[cut_y:y1, x0:x1] = bg
                else:
                    cut_x = x0 + max(10, int(pw * rng.uniform(0.45, 0.72)))
                    out[y0:y1, cut_x:x1] = bg
            labels[0] = 1

        elif d_idx == 1:  # misaligned_or_shifted
            # Desloca 1–2 blocos horizontalmente (tabela desalinhada / centralização errada)
            shift = rng.choice([-1, 1]) * rng.randint(22, 48)
            nx0 = max(0, min(IMG_W - pw, x0 + shift))
            if abs(nx0 - x0) >= 18:
                out[y0:y1, x0:x1] = bg
                out[y0:y1, nx0 : nx0 + pw] = patch
                labels[1] = 1

        elif d_idx == 2:  # overlap_or_merged
            # Sobrepõe o bloco deslocado verticalmente (texto grudado / colisão de linhas)
            dy = rng.choice([-1, 1]) * rng.randint(4, min(14, max(5, ph // 2 + 2)))
            ny0 = max(0, min(IMG_H - ph, y0 + dy))
            if ny0 != y0:
                # Combina tinta escura (min) simulando glifos colidindo
                out[ny0 : ny0 + ph, x0:x1] = np.minimum(out[ny0 : ny0 + ph, x0:x1], patch)
                labels[2] = 1

        elif d_idx == 3:  # weight_or_font_mismatch
            # Engrossa (erosão) ou afina/apaga negrito (dilatação) em 1–3 blocos
            targets = rng.sample(bboxes, k=min(len(bboxes), rng.randint(1, 3)))
            do_bold = rng.random() < 0.5
            kernel = np.ones((2, 2), np.uint8)
            for tx0, ty0, tx1, ty1 in targets:
                tp = out[ty0:ty1, tx0:tx1]
                if do_bold:
                    out[ty0:ty1, tx0:tx1] = cv2.erode(tp, kernel, iterations=1)
                else:
                    out[ty0:ty1, tx0:tx1] = cv2.dilate(tp, kernel, iterations=1)
            labels[3] = 1

        elif d_idx == 4:  # margin_overflow
            # Estica o bloco além da margem direita
            extra = rng.randint(20, 46)
            new_w = min(IMG_W - x0, pw + extra)
            if new_w > pw + 10:
                stretched = cv2.resize(patch, (new_w, ph), interpolation=cv2.INTER_LINEAR)
                out[y0:y1, x0 : x0 + new_w] = np.minimum(out[y0:y1, x0 : x0 + new_w], stretched)
                labels[4] = 1

        elif d_idx == 5:  # artifact_or_underline
            # Desenha 1–3 sublinhados indevidos sob linhas do bloco
            step = max(6, min(11, ph // max(1, rng.randint(1, 3))))
            for ly in range(y0 + min(6, ph - 1), y1, step):
                ux1 = min(x1, x0 + int(pw * rng.uniform(0.45, 0.95)))
                cv2.line(out, (x0, ly), (ux1, ly), color=45, thickness=1)
            labels[5] = 1

    # Garante que ao menos 1 defeito foi efetivamente aplicado
    if sum(labels) == 0:
        x0, y0, x1, y1 = bboxes[0]
        bg = int(np.percentile(out[y0:y1, x0:x1], 95))
        out[y0:y1, x0:x1] = bg
        labels[0] = 1

    return out, labels


def _pack_3ch_jpeg(en_gray: np.ndarray, pt_gray: np.ndarray) -> bytes:
    # Filtro horizontal (11x1) transforma palavras em barras estruturais contínuas,
    # eliminando falsos alarmes pela troca natural de letras EN -> PT-BR enquanto
    # preserva cortes, colunas desalinhadas, colisões, peso/negrito, margens e sublinhados.
    en_s = cv2.blur(en_gray, (11, 1))
    pt_s = cv2.blur(pt_gray, (11, 1))
    diff = cv2.absdiff(en_s, pt_s)
    # OpenCV imencode espera BGR; salvamos como BGR para que PIL.Image.open leia [R=EN_s, G=PT_s, B=DIFF]
    bgr = np.stack([diff, pt_s, en_s], axis=-1)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    if not ok:
        raise RuntimeError("Falha ao codificar JPEG")
    return buf.tobytes()


def main() -> None:
    rng = random.Random(42)
    pdfs = sorted(
        p
        for p in DOWNLOADS_DIR.glob("*.pdf")
        if "_pt-br" not in p.name.lower() and "_pt_br" not in p.name.lower()
    )
    if not pdfs:
        raise FileNotFoundError(f"Nenhum PDF original em inglês encontrado em {DOWNLOADS_DIR}")

    # Split limpo por livro (~85% treino, ~15% validação) para evitar vazamento
    rng.shuffle(pdfs)
    val_books = set(pdfs[: max(2, len(pdfs) // 6)])

    selected_pages: List[Tuple[Path, int, str]] = []
    for pdf_path in pdfs:
        split = "val" if pdf_path in val_books else "train"
        try:
            with pymupdf.open(pdf_path) as doc:
                n_pg = len(doc)
                if n_pg < 5:
                    continue
                k = min(MAX_PAGES_PER_BOOK, n_pg)
                # Garante capa/início + amostragem uniforme pelo livro
                idxs = sorted(set([0, 1, 2, 3] + rng.sample(range(n_pg), k=k)))[:k]
                for pi in idxs:
                    selected_pages.append((pdf_path, pi, split))
        except Exception:
            continue

    rng.shuffle(selected_pages)
    selected_pages = selected_pages[:MAX_TOTAL_PAGES]

    # Agrupa por PDF para abrir cada arquivo só 1 vez
    by_pdf: dict[Path, List[Tuple[int, str]]] = {}
    for p, pi, sp in selected_pages:
        by_pdf.setdefault(p, []).append((pi, sp))

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    meta_rows: List[dict] = []
    sample_id = 0

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        for pdf_path, items in by_pdf.items():
            try:
                doc = pymupdf.open(pdf_path)
            except Exception:
                continue
            try:
                for pi, split in items:
                    if pi >= len(doc):
                        continue
                    en_gray, bboxes = _render_page_gray_and_blocks(doc[pi])
                    if len(bboxes) < 2:
                        continue

                    # 1. Exemplo OK (tradução simulada válida sem defeito estrutural)
                    pt_ok = _simulate_valid_translation(en_gray, bboxes, rng)
                    fname_ok = f"imgs/{sample_id:05d}.jpg"
                    zf.writestr(fname_ok, _pack_3ch_jpeg(en_gray, pt_ok))
                    meta_rows.append(
                        {
                            "file": fname_ok,
                            "split": split,
                            "is_defect": 0,
                            "labels": [0] * len(DEFECT_NAMES),
                        }
                    )
                    sample_id += 1

                    # 2. Exemplo ANOMALIA (defeito tipográfico real injetado sobre pt_ok)
                    pt_bad, labels = _inject_defects(pt_ok, bboxes, rng)
                    fname_bad = f"imgs/{sample_id:05d}.jpg"
                    zf.writestr(fname_bad, _pack_3ch_jpeg(en_gray, pt_bad))
                    meta_rows.append(
                        {
                            "file": fname_bad,
                            "split": split,
                            "is_defect": 1,
                            "labels": labels,
                        }
                    )
                    sample_id += 1
            finally:
                doc.close()

        zf.writestr(
            "metadata.jsonl",
            "\n".join(json.dumps(r) for r in meta_rows) + "\n",
        )
        zf.writestr(
            "defect_names.json",
            json.dumps(DEFECT_NAMES, indent=2),
        )

    n_train = sum(1 for r in meta_rows if r["split"] == "train")
    n_val = sum(1 for r in meta_rows if r["split"] == "val")
    print(
        json.dumps(
            {
                "status": "OK",
                "output_zip": str(OUT_ZIP),
                "size_mb": round(OUT_ZIP.stat().st_size / (1024 * 1024), 2),
                "source_pdfs_used": len(by_pdf),
                "total_samples": len(meta_rows),
                "train_samples": n_train,
                "val_samples": n_val,
                "defect_names": DEFECT_NAMES,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
