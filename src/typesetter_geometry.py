"""Geometria e preparo HTML da diagramação: obstáculos vetoriais, equalização de caixas irmãs, preparo de HTML inline e cálculo de retângulo-alvo."""
import html
import math
import re
from typing import Dict, Any, List, Optional, Tuple
import pymupdf

from .editorial_polisher import apply_micro_typography_nbsp
from .font_manager import get_htmlbox_css, get_pillow_font_path
from .pt_hyphenator import insert_pt_br_soft_hyphens_in_html

TAG_C_RE = re.compile(r'<c\s+id=["\']([^"\']+)["\']\s*(?:>(.*?)</c>|/>)', re.DOTALL)
TAG_M_RE = re.compile(r'<m\s+id=["\']([^"\']+)["\']\s*(?:>(.*?)</m>|/>)', re.DOTALL)
# Qualquer tag <...> que NÃO seja uma das nossas tags de formatação (b, i, sup, sub, code, span, p)
# deve ser escapada para &lt;...&gt; para que tokens técnicos como <BOS>, <EOS>, <MASK>, <UNK> não sumam no HTML!
NON_WHITELIST_TAG_RE = re.compile(
    r"<(?!/?(?:b|i|u|s|del|br|sup|sub|c|m|code|span|p)\b)([^>]+)>"
)
_TOC_LEADER_DOTS_RE = re.compile(r"^(.*?\S)(\s*(?:\.\s*){4,})(\s*(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,6})\s*)$")
_NUMBERED_LIST_LEAD_RE = re.compile(r"^(?:\d{1,2}[.)]|[a-z]\)|\(\d{1,2}\)|\([a-z]\))\s+\S")


def rebalance_toc_leader_dots(
    html_text: str,
    avail_width_pt: float,
    font_size: float,
) -> str:
    """
    Recalcula dinamicamente a sequência de pontos de condução (*Leader Dots* `. . . . 42` ou `....... 42`)
    em entradas de Sumário (TOC) de livros LaTeX/Springer/Packt/Wiley para que o título traduzido em PT-BR
    + pontilhado + número da página caibam perfeitamente em 1 única linha sem quebrar o número para a linha de baixo.
    """
    if "." not in html_text or avail_width_pt <= 40.0 or font_size <= 0:
        return html_text
    m = _TOC_LEADER_DOTS_RE.match(html_text.strip())
    if not m:
        return html_text

    title_part, dots_part, page_part = m.group(1), m.group(2), m.group(3)
    plain_title = html.unescape(re.sub(r"<[^>]+>", "", title_part))
    plain_page = html.unescape(re.sub(r"<[^>]+>", "", page_part)).strip()
    is_spaced = ". " in dots_part

    # Largura média de caractere proporcional (~0.50 * font_size) e de ponto ('.' ~ 0.27 * font_size, '. ' ~ 0.52 * font_size)
    used_w = (len(plain_title) + len(plain_page) + 2) * (font_size * 0.50)
    rem_w = max(0.0, (avail_width_pt * 0.92) - used_w)
    unit_w = (font_size * 0.52) if is_spaced else (font_size * 0.27)
    num_dots = max(3, int(rem_w / max(unit_w, 1.0)))

    new_dots = (" . " + ". " * (num_dots - 1)) if is_spaced else (" " + "." * num_dots + " ")
    return f"{title_part}{new_dots}{plain_page}"


def prepare_block_html(block: Dict[str, Any]) -> str:
    """
    Converte o texto traduzido do bloco em HTML válido para `page.insert_htmlbox`,
    restaurando 100% dos tokens protegidos de código (<c>) e matemática (<m>) a partir do dicionário original
    e escapando tokens literais entre '<...>' (como <BOS>, <EOS>, <PAD>).
    """
    raw = block.get("translated_text")
    if raw in ("[REMOVE_WATERMARK]", "[REDACT_ONLY]"):
        return ""
    if not raw or not str(raw).strip():
        raw = block.get("source_text", "")

    protected: Dict[str, str] = block.get("protected_tokens") or {}

    if block.get("type") == "CODE_COMMENT":
        marker = block.get("comment_marker", "#")
        clean_comment = html.escape(re.sub(r"<[^>]+>", "", str(raw)).strip())
        return f"<i>{html.escape(marker)} {clean_comment}</i>"

    # Converte marcadores Wingdings/Dingbats '¡' (0xA1), PUA '\uf0a1' (■) e símbolos matemáticos PUA (α, ω, Δ, Σ, ×...)
    _pua_map = str.maketrans({
        "\uf0a1": "■",
        "\uf0b7": "•",
        "\uf061": "α",
        "\uf062": "β",
        "\uf064": "δ",
        "\uf065": "ε",
        "\uf068": "θ",
        "\uf06c": "λ",
        "\uf06d": "μ",
        "\uf070": "π",
        "\uf073": "σ",
        "\uf077": "ω",
        "\uf044": "Δ",
        "\uf053": "Σ",
        "\uf0b4": "×",
        "\uf0b1": "±",
        "\uf0a3": "≤",
        "\uf0b3": "≥",
        "\uf0b9": "≠",
        "\uf0bb": "≈",
    })
    protected = {k: str(v).translate(_pua_map) for k, v in protected.items()}
    safe_raw = str(raw).translate(_pua_map).replace(">¡<", ">■<")
    safe_raw = re.sub(r"■(?=[A-Za-zÀ-ÿ0-9])", "■ ", safe_raw)
    # Corrige separadores dourados de Sumário da Manning (3.5pt ZapfDingbats #d2b581) que haviam sido extraídos como <sup>■</sup>
    safe_raw = safe_raw.replace("<sup>■</sup>", '<span style="color:#d2b581;font-size:4.5pt">■</span>')
    safe_raw = safe_raw.replace("<sub>■</sub>", '<span style="color:#d2b581;font-size:4.5pt">■</span>')
    if safe_raw.startswith("¡ "):
        safe_raw = "■ " + safe_raw[2:]
    # Escapa qualquer <TOKEN> literal que não seja tag de formatação nossa
    safe_raw = NON_WHITELIST_TAG_RE.sub(r"&lt;\1&gt;", safe_raw)

    restored_ids = set()
    link_ul_col = block.get("_link_underline_color")

    def _replace_c(match: re.Match) -> str:
        cid = match.group(1)
        restored_ids.add(cid)
        fallback = match.group(2) or ""
        token_val = protected.get(cid, fallback)
        esc_val = html.escape(token_val)
        if link_ul_col and re.match(r"^(?:https?://|www\.)", token_val.strip(), re.IGNORECASE):
            return f'<code class="code-inline"><span style="color:{link_ul_col};text-decoration:underline">{esc_val}</span></code>'
        return f'<code class="code-inline">{esc_val}</code>'

    def _replace_m(match: re.Match) -> str:
        mid = match.group(1)
        restored_ids.add(mid)
        fallback = match.group(2) or ""
        token_val = protected.get(mid, fallback)
        return f'<span class="math-inline">{html.escape(token_val)}</span>'

    processed = TAG_C_RE.sub(_replace_c, safe_raw)
    processed = TAG_M_RE.sub(_replace_m, processed)

    # Em livros Packt, hyperlinks de prosa em fonte monoespaçada (`<code>clique aqui...</code>`) perdem a cor/sublinhado
    # quando o traço vetorial azul original é removido; reaplica a cor e o sublinhado nativos diretamente dentro de `<code>`.
    if link_ul_col and not block.get("_inline_pill_color") and "<code>" in processed:
        def _style_mono_link_phrase(m_code: re.Match) -> str:
            inner_c = m_code.group(1)
            if "<span" in inner_c or " " not in inner_c.strip():
                return m_code.group(0)
            return f'<code><span style="color:{link_ul_col};text-decoration:underline">{inner_c}</span></code>'
        processed = re.sub(r"<code>(.*?)</code>", _style_mono_link_phrase, processed, flags=re.DOTALL)

    # Caso algum token protegido tenha sido omitido acidentalmente na tradução, verifica pelo ID e anexa/restaura
    for tid, tval in protected.items():
        if tid in restored_ids:
            continue
        if tid.startswith("c"):
            esc_v = html.escape(tval)
            if link_ul_col and re.match(r"^(?:https?://|www\.)", tval.strip(), re.IGNORECASE):
                processed += f' <code class="code-inline"><span style="color:{link_ul_col};text-decoration:underline">{esc_v}</span></code>'
            else:
                processed += f' <code class="code-inline">{esc_v}</code>'
        elif tid.startswith("m"):
            processed += f' <span class="math-inline">{html.escape(tval)}</span>'

    # Normaliza aninhamento de cor para que <span style="...color:..."> fique sempre DENTRO de <b>, <i>, <u>, <s>, <code> (Regra 2.2 AGENTS.md),
    # garantindo correspondência exata da tag de abertura/fechamento sem atravessar elementos irmãos (ex.: <code>a</code> e <code>b</code>).
    for _ in range(2):
        processed = re.sub(
            r'(<span\s+style="[^"]*color:[^"]*">)\s*<(b|i|u|s|code)>((?:(?!</\2>|</span>).)*?)</\2>\s*(</span>)',
            r"<\2>\1\3\4</\2>",
            processed,
            flags=re.IGNORECASE | re.DOTALL,
        )

    if block.get("bold") and not (processed.startswith("<b>") or processed.startswith("<i><b>")):
        processed = f"<b>{processed}</b>"
    if block.get("italic") and not (processed.startswith("<i>") or processed.startswith("<b><i>")):
        processed = f"<i>{processed}</i>"

    block_pill = block.get("_block_pill_color")
    if block_pill:
        processed = f'<span style="background-color: {block_pill}; padding: 1.5pt 4pt;">{processed}</span>'

    # Aplica micro-tipografia (\u00a0 em 'Figura 9.4', '200 ms' e prevenção de palavra solitária 'forca' na última linha)
    b_type = block.get("type", "PROSE")
    orig_lines = int(block.get("orig_line_count", 1))
    b_align = block.get("align", "left")
    processed = apply_micro_typography_nbsp(
        processed,
        prevent_runt_line=(b_type == "PROSE" and orig_lines >= 2 and not block.get("disable_hyphenation")),
    )

    # Aplica hifenização silábica PT-BR com soft hyphens (&shy; / \u00ad) em parágrafos multi-linha
    # ou justificados de prosa/tabelas/legendas, eliminando buracos brancos e compressão desnecessária de fonte!
    if (
        b_type in ("PROSE", "TABLE_CELL", "CAPTION", "LIST_ITEM", "FOOTNOTE")
        and not block.get("disable_hyphenation")
        and (b_align == "justify" or orig_lines >= 2)
        and len(re.sub(r"<[^>]+>", "", processed)) >= 35
    ):
        processed = insert_pt_br_soft_hyphens_in_html(processed, min_len=9)

    # Recalcula pontilhados de Sumário (Leader Dots '. . . . 42') para evitar quebra do número de página
    if orig_lines == 1 and (".." in processed or ". ." in processed):
        bbox = block.get("bbox", [0, 0, 0, 0])
        bw = float(bbox[2] - bbox[0]) if len(bbox) == 4 else 0.0
        fsize = float(block.get("font_size", 10.0))
        if bw > 60.0:
            processed = rebalance_toc_leader_dots(processed, avail_width_pt=bw, font_size=fsize)

    return f"<p>{processed}</p>"


def extract_page_vector_obstacles(
    page: pymupdf.Page,
    drawings: Optional[List[Dict[str, Any]]] = None,
) -> List[pymupdf.Rect]:
    """
    Extrai barreiras verticais de caixas vetoriais, linhas divisórias e ícones a partir de `page.get_drawings()`.
    Converte as paredes esquerda e direita de retângulos vetoriais em segmentos verticais finos [x0, y0, x0+1, y1]
    e [x1-1, y0, x1, y1] para que `compute_smart_target_rect` possa expandir rótulos DENTRO de uma caixa
    até 2.5pt antes da parede, e travar textos externos ANTES da parede!
    """
    obstacles: List[pymupdf.Rect] = []
    if drawings is None:
        try:
            drawings = page.get_drawings()
        except Exception:
            return obstacles

    pw, ph = page.rect.width, page.rect.height
    filled_boxes: List[Tuple[pymupdf.Rect, Tuple[float, ...]]] = []
    for d in drawings:
        r = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        fill = d.get("fill")
        if not r.is_empty and r.width > 14.0 and r.height >= 10.0 and not (r.width > pw * 0.90 and r.height > ph * 0.85) and isinstance(fill, (tuple, list)) and len(fill) >= 3:
            filled_boxes.append((r, tuple(float(c) for c in fill[:3])))

    for d in drawings:
        r = pymupdf.Rect(d.get("rect", (0, 0, 0, 0)))
        # Preserva linhas divisórias horizontais largas (ex.: filetes O'Reilly acima de títulos de capítulo/Prefácio/Sumário)
        # com altura <= 1.0pt para que não acionem travas de parede vertical (v_ov > 1.5), mas permitam respiro vertical abaixo da linha.
        if r.width >= 100.0 and r.height <= 2.5 and r.width <= pw * 0.92:
            cy = (r.y0 + r.y1) * 0.5
            obstacles.append(pymupdf.Rect(r.x0, cy - 0.25, r.x1, cy + 0.25))
            continue
        # Preserva linhas divisórias verticais puras (x0 == x1 -> r.is_empty == True no PyMuPDF)
        if r.height >= 7.0 and r.width <= 0.05:
            r = pymupdf.Rect(r.x0 - 0.5, r.y0, r.x1 + 0.5, r.y1)
        if r.is_empty or r.height < 6.0:
            continue
        # Ignora molduras de página inteira
        if r.width > pw * 0.90 and r.height > ph * 0.85:
            continue
        # 1. Linha vertical explícita ou ícone estreito
        if r.width <= 14.0 and r.height >= 7.0:
            obstacles.append(r)
        # 2. Caixa retangular de diagrama/tabela: adiciona as paredes verticais esquerda e direita como barreiras
        elif r.width > 14.0 and r.height >= 10.0:
            fill = d.get("fill")
            stroke = d.get("color")
            # Ignora patches internos sem borda ('stroke is None') que têm a mesma cor de preenchimento de uma caixa maior que os engloba
            # (ex: patch cinza/azul atrás do texto 'Encoder'/'Decoder' na Manning)
            if stroke is None and isinstance(fill, (tuple, list)) and len(fill) >= 3:
                f_rgb = tuple(float(c) for c in fill[:3])
                is_inner_same_color_patch = any(
                    outer_r.width > r.width + 4.0
                    and outer_r.height > r.height + 4.0
                    and outer_r.x0 - 1.0 <= r.x0
                    and outer_r.x1 + 1.0 >= r.x1
                    and outer_r.y0 - 1.0 <= r.y0
                    and outer_r.y1 + 1.0 >= r.y1
                    and max(abs(f_rgb[k] - outer_rgb[k]) for k in range(3)) <= 0.04
                    for outer_r, outer_rgb in filled_boxes
                )
                if is_inner_same_color_patch:
                    continue
            # Se for um caminho aberto sem preenchimento ('fill is None' e não 'closePath', ex: linha de chamada diagonal em diagramas),
            # extrai apenas segmentos realmente verticais em vez de criar paredes falsas nos cantos do bounding box!
            # Contornos fechados ('closePath=True', como losangos de fluxograma) mantêm as barreiras do bounding box.
            if fill is None and not d.get("closePath"):
                items = d.get("items") or []
                has_rect_prim = any(it and it[0] == "re" for it in items)
                if not has_rect_prim:
                    vert_xs: List[Tuple[float, float, float]] = []
                    for it in items:
                        if it and it[0] == "l" and len(it) >= 3:
                            p1, p2 = it[1], it[2]
                            if abs(float(p1.x) - float(p2.x)) <= 2.0 and abs(float(p1.y) - float(p2.y)) >= 7.0:
                                vx = (float(p1.x) + float(p2.x)) / 2.0
                                vert_xs.append((vx, min(float(p1.y), float(p2.y)), max(float(p1.y), float(p2.y))))
                    has_left_wall = any(abs(vx - r.x0) <= 4.0 for vx, _, _ in vert_xs)
                    has_right_wall = any(abs(vx - r.x1) <= 4.0 for vx, _, _ in vert_xs)
                    if not (has_left_wall and has_right_wall):
                        for vx, vy0, vy1 in vert_xs:
                            obstacles.append(pymupdf.Rect(vx - 0.5, vy0, vx + 0.5, vy1))
                        continue
            obstacles.append(pymupdf.Rect(r.x0, r.y0, r.x0 + 1.0, r.y1))
            obstacles.append(pymupdf.Rect(r.x1 - 1.0, r.y0, r.x1, r.y1))

    # 3. Imagens raster inline (ex.: QR codes ou miniaturas ao lado de parágrafos com quebra de texto):
    # adiciona paredes verticais para impedir que `compute_smart_target_rect` expanda o texto por cima do QR code!
    try:
        for img_info in page.get_image_info(xrefs=True) or []:
            ir = pymupdf.Rect(img_info.get("bbox", (0, 0, 0, 0)))
            if ir.is_empty:
                continue
            if 18.0 <= ir.width <= pw * 0.55 and 18.0 <= ir.height <= ph * 0.55:
                obstacles.append(pymupdf.Rect(ir.x0 - 2.0, ir.y0, ir.x0 - 1.0, ir.y1))
                obstacles.append(pymupdf.Rect(ir.x1 + 1.0, ir.y0, ir.x1 + 2.0, ir.y1))
    except Exception:
        pass

    return obstacles


def sync_dropcap_paragraph_scales(page_blocks: List[Dict[str, Any]]) -> int:
    """
    Sincroniza a escala tipográfica entre as linhas recuadas ao lado de uma letra capitular (Drop-Cap >= 28pt)
    e o bloco de continuação imediatamente abaixo, impedindo degraus de tamanho de fonte no mesmo parágrafo.
    """
    synced = 0
    dropcaps = [
        b for b in page_blocks
        if float(b.get("font_size") or 0.0) >= 28.0
        and len(re.sub(r"<[^>]+>", "", str(b.get("translated_text") or b.get("source_text") or "")).strip()) == 1
    ]
    for dc in dropcaps:
        dc_x0, dc_y0, dc_x1, dc_y1 = dc["bbox"]
        indented = [
            b for b in page_blocks
            if b is not dc
            and b.get("translated_text") not in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]")
            and b["bbox"][0] >= dc_x1 - 3.0
            and abs(b["bbox"][1] - dc_y0) <= 14.0
        ]
        for b_ind in indented:
            ix0, iy0, ix1, iy1 = b_ind["bbox"]
            cont_candidates = [
                b for b in page_blocks
                if b is not dc and b is not b_ind
                and b.get("translated_text") not in ("[REDACT_ONLY]", "[REMOVE_WATERMARK]")
                and abs(b["bbox"][0] - dc_x0) <= 10.0
                and -2.0 <= (b["bbox"][1] - iy1) <= 10.0
            ]
            for b_cont in cont_candidates:
                f_ind = float(b_ind.get("font_size") or 11.0)
                f_cont = float(b_cont.get("font_size") or 11.0)
                common_f = round(min(f_ind, f_cont), 2)
                b_ind["font_size"] = common_f
                b_cont["font_size"] = common_f
                b_ind["dropcap_paired_with"] = b_cont["id"]
                b_cont["dropcap_paired_with"] = b_ind["id"]
                synced += 1
    return synced


def compute_smart_target_rect(
    block: Dict[str, Any],
    all_page_bboxes: List[List[float]],
    page_rect: pymupdf.Rect,
    vector_obstacles: Optional[List[pymupdf.Rect]] = None,
) -> pymupdf.Rect:
    """
    Calcula o retângulo ideal de diagramação para o bloco traduzido:
    - Evita qualquer colisão com blocos vizinhos abaixo ou à direita e com barreiras vetoriais (`vector_obstacles`).
    - Para `DIAGRAM_LABEL`, expande de forma inteligente dentro do espaço livre real da caixa vetorial até 2.5pt
      antes da parede da caixa (permitindo que rótulos como 'Usuário' e 'Recuperador' mantenham 100% da fonte!).
    - Para parágrafos ao lado de diagramas, trava `right_limit` antes de linhas verticais e ícones vetoriais.
    """
    x0, y0, x1, y1 = block["bbox"]
    b_type = block.get("type", "PROSE")
    align = block.get("align", "left")
    font_size = float(block.get("font_size", 10.0))

    # 1. Preservação estrita da altura vertical e do número de linhas do bloco original:
    # Nunca expande y1 além de uma pequena folga para descendentes (ç, g, p, y),
    # impedindo que parágrafos de N linhas ganhem uma linha N+1 e engulam o espaço em branco abaixo!
    orig_h = y1 - y0
    is_single_line_orig = orig_h <= font_size * 1.65
    target_y0 = max(page_rect.y0 + 2.0, y0 - 0.5)

    if is_single_line_orig:
        extra_h = 5.5 if block.get("_block_pill_color") else 3.0
        target_y1 = target_y0 + max(orig_h + extra_h, font_size * 1.42)
    else:
        target_y1 = y1 + min(4.0, font_size * 0.28)

    # 1b. Trava anti-colisão vertical estrita pelo vizinho inferior (Strict Neighbor Y-Clamping):
    # Jamais permite que target_y1 invada a primeira linha de um bloco posicionado imediatamente abaixo na mesma coluna!
    bottom_limit = page_rect.y1 - 2.0
    has_bottom_peer = False
    for other in all_page_bboxes:
        if other == block["bbox"]:
            continue
        ox0, oy0, ox1, oy1 = other
        h_ov = min(x1, ox1) - max(x0, ox0)
        if h_ov > 4.0 and oy0 > (y0 + 3.0) and oy0 >= (y1 - 3.5) and oy0 <= (y1 + 6.5) and oy1 > (y1 + 1.5):
            bottom_limit = min(bottom_limit, oy0 - 0.5)
            has_bottom_peer = True
    block["_has_bottom_peer"] = has_bottom_peer
    if has_bottom_peer:
        if (bottom_limit - target_y0) >= max(6.0, font_size * 0.85):
            target_y1 = min(target_y1, bottom_limit)
        elif is_single_line_orig:
            target_y1 = min(target_y1, max(target_y0 + font_size * 1.15, bottom_limit + 1.0))
        else:
            target_y1 = min(target_y1, max(target_y0 + font_size * 1.15, bottom_limit))

    # 1c. Respiro vertical automático antes da borda superior de caixas escuras/coloridas/código logo abaixo:
    # `extract_page_vector_obstacles` emite paredes verticais gêmeas (width <= 2pt, mesmo y0..y1) para caixas retangulares.
    if vector_obstacles and b_type != "DIAGRAM_LABEL":
        cand_walls = [
            obs for obs in vector_obstacles
            if obs.width <= 2.5 and obs.height >= 16.0 and (y1 - 1.0) <= obs.y0 <= (y1 + 9.0)
        ]
        box_tops: List[float] = []
        for wi in range(len(cand_walls)):
            wl = cand_walls[wi]
            for wj in range(wi + 1, len(cand_walls)):
                wr = cand_walls[wj]
                if abs(wl.y0 - wr.y0) <= 1.0 and abs(wl.y1 - wr.y1) <= 1.0:
                    bx0, bx1 = min(wl.x0, wr.x0), max(wl.x1, wr.x1)
                    if (bx1 - bx0) >= 120.0 and (min(x1, bx1) - max(x0, bx0)) >= 16.0:
                        box_tops.append(min(wl.y0, wr.y0))
        if box_tops:
            box_top_y = min(box_tops)
            is_heading_like = b_type == "HEADING" or (bool(block.get("bold")) and font_size >= 11.0)
            desired_gap = 3.5 if is_heading_like else 2.0
            box_limit = box_top_y - desired_gap
            if target_y1 > box_limit:
                if is_heading_like:
                    nearest_above_y1 = max(
                        (
                            o[3]
                            for o in all_page_bboxes
                            if o != block["bbox"]
                            and o[3] <= y0 + 1.0
                            and (min(x1, o[2]) - max(x0, o[0])) > 4.0
                        ),
                        default=page_rect.y0 + 4.0,
                    )
                    avail_lift = max(0.0, target_y0 - (nearest_above_y1 + 6.0))
                    needed_h = max(orig_h + 1.5, font_size * 1.30)
                    deficit = max(0.0, needed_h - (box_limit - target_y0))
                    lift = min(3.5, avail_lift, deficit)
                    if lift > 0.0:
                        target_y0 -= lift
                target_y1 = min(target_y1, max(target_y0 + font_size * 1.15, box_limit))

    # 2. Alinhamento horizontal estrito respeitando a margem esquerda original (x0),
    # o corredor mínimo entre colunas (gutter = 18pt) e a margem direita real do conteúdo da página:
    target_x0 = x0
    target_x1 = x1 + 4.0

    in_margin_x1s = [o[2] for o in all_page_bboxes if o[2] <= page_rect.x1 - 24.0]
    ref_max_x1 = (
        max(in_margin_x1s)
        if in_margin_x1s
        else max((o[2] for o in all_page_bboxes), default=page_rect.x1 - 48.0)
    )
    page_content_right = max(page_rect.x1 - 60.0, ref_max_x1 + 6.0)
    clamped_orig_x1 = min(x1, page_rect.x1 - 36.0) if x1 > page_rect.x1 - 24.0 else x1
    right_limit = min(page_rect.x1 - 36.0, max(clamped_orig_x1 + 4.0, page_content_right))
    has_right_peer = False
    for other in all_page_bboxes:
        if other == block["bbox"]:
            continue
        ox0, oy0, ox1, oy1 = other
        v_overlap = min(target_y1, oy1) - max(target_y0, oy0)
        if v_overlap > 1.5 and ox0 >= (x1 - 12.0) and ox0 > (x0 + 8.0):
            # Para vizinhos colados à direita (ex: número de página no Sumário ou célula vizinha de tabela),
            # trava right_limit antes de ox0 (jamais expandindo sobre a coluna adjacente).
            peer_gap = ox0 - x1
            is_right_page_num = ox0 > page_rect.x1 * 0.72 and (ox1 - ox0) <= 36.0
            if is_right_page_num:
                right_limit = min(right_limit, max(x0 + 40.0, ox0 - 14.0))
            elif peer_gap < 22.0:
                right_limit = min(right_limit, max(x0 + 12.0, ox0 - 4.0))
            elif is_single_line_orig and font_size <= 9.5 and peer_gap < 65.0:
                # Célula de tabela com coluna vizinha à direita: usa folga limpa de tabela (6pt) em vez de calha larga (18pt)
                right_limit = min(right_limit, max(x1 + 2.0, ox0 - 6.0))
            else:
                right_limit = min(right_limit, max(x1 + 2.0, ox0 - 18.0))
            has_right_peer = True
        elif (
            ox0 > page_rect.x1 * 0.72
            and (ox1 - ox0) <= 36.0
            and ox0 > (x0 + 40.0)
            and abs(((oy0 + oy1) / 2.0) - ((target_y0 + target_y1) / 2.0)) <= 24.0
        ):
            # Em Sumários (TOC) de 2+ linhas, o número da página fica na linha de baixo/cima à direita;
            # impede que a primeira linha do título invada a coluna de números de página!
            right_limit = min(right_limit, max(x0 + 40.0, ox0 - 18.0))
            has_right_peer = True

        # Proteção contra sobreposição em blocos de prosa divididos por fórmulas matemáticas inline:
        # se um bloco vizinho de 1 linha começa à direita (ox0 > x0 + 20pt) DENTRO da primeira ou última
        # linha vertical deste parágrafo multi-linha, recorta target_y0/target_y1 para nunca desenhar texto sobre texto!
        if (
            b_type == "PROSE"
            and (y1 - y0) > font_size * 1.6
            and ox0 > (x0 + 20.0)
            and ox0 < (x1 - 15.0)
            and (oy1 - oy0) <= font_size * 2.2
            and v_overlap > 4.0
        ):
            if oy0 > target_y0 + font_size * 0.8 and oy1 >= target_y1 - 6.0:
                target_y1 = min(target_y1, max(target_y0 + font_size * 1.15, oy0 - 1.0))
            elif oy0 <= target_y0 + 4.0 and oy1 < target_y1 - font_size * 0.8:
                target_y0 = max(target_y0, min(target_y1 - font_size * 1.15, oy1 + 1.0))

    # Verifica barreiras vetoriais e blocos vizinhos à esquerda e à direita na mesma faixa vertical Y
    max_diagram_expand = 72.0 if (has_bottom_peer and is_single_line_orig and align == "left") else 55.0
    free_left_vec = max(95.0, x0 - (page_rect.x0 + 36.0))
    free_right_vec = max(95.0, (page_rect.x1 - 36.0) - min(x1, page_rect.x1 - 36.0))
    peer_shared_left = free_left_vec
    peer_shared_right = free_right_vec
    has_vec_left_wall = False
    has_vec_right_wall = False
    for other in all_page_bboxes:
        if other == block["bbox"]:
            continue
        ox0, oy0, ox1, oy1 = other
        if min(y1, oy1) - max(y0, oy0) > 1.5:
            if ox1 <= x0 + 1.0:
                gap_l = max(0.0, (x0 - ox1) - 4.0)
                free_left_vec = min(free_left_vec, gap_l)
                peer_shared_left = min(peer_shared_left, gap_l / 2.0)
            if ox0 >= x1 - 1.0:
                gap_r = max(0.0, (ox0 - x1) - 4.0)
                free_right_vec = min(free_right_vec, gap_r)
                peer_shared_right = min(peer_shared_right, gap_r / 2.0)

    orig_lines = int(block.get("orig_line_count", 1))
    if vector_obstacles:
        for obs in vector_obstacles:
            v_ov = min(y1, obs.y1) - max(y0, obs.y0)
            if v_ov > 1.5:
                if obs.x1 <= x0 + 1.0:
                    d_left = max(0.0, (x0 - obs.x1) - 1.5)
                    if d_left < free_left_vec:
                        free_left_vec = d_left
                        has_vec_left_wall = True
                if obs.x0 >= x1 - 1.0:
                    d_right = max(0.0, (obs.x0 - x1) - 1.5)
                    if d_right < free_right_vec:
                        free_right_vec = d_right
                        has_vec_right_wall = True
                    # Para blocos de PROSE estreitos multi-linha ao lado de diagramas (ex: Pág. 215 Fig. 8.14),
                    # trava right_limit antes da barreira vetorial vertical!
                    if obs.height >= 12.0 and orig_lines >= 2 and (x1 - x0) < 185.0:
                        right_limit = min(right_limit, max(x1, obs.x0 - 2.5))

    rule_align_right_bounds: Optional[Tuple[float, float]] = None
    body_right_x1s = sorted(
        o[2] for o in all_page_bboxes
        if (o[2] - o[0]) >= 200.0 and o[2] <= page_rect.x1 - 24.0
    )
    body_right_margin = (
        body_right_x1s[int(len(body_right_x1s) * 0.75)]
        if body_right_x1s
        else (page_rect.x1 - 54.0)
    )
    # Rodapés/cabeçalhos correntes à direita antes de separador '| <num_página>' (padrão O'Reilly: 'Preface | xv', 'The ANN Problem | 71'):
    # Mantém a extremidade direita ancorada em x1+1pt (sem invadir a barra '|') e expande livremente para a esquerda!
    is_right_running_bar = (
        is_single_line_orig
        and font_size <= 10.5
        and has_right_peer
        and x0 >= page_rect.width * 0.40
        and (y0 >= page_rect.height - 70.0 or y1 <= 75.0)
        and b_type == "PROSE"
    )
    if is_right_running_bar:
        align = "right"
        block["align"] = "right"
        rule_align_right_bounds = (max(page_rect.x0 + 36.0, x0 - min(free_left_vec, 200.0)), x1 + 1.0)
    else:
        is_flush_right_running_header = (
            is_single_line_orig
            and font_size <= 11.0
            and not has_right_peer
            and x0 >= page_rect.width * 0.45
            and (y0 >= page_rect.height - 70.0 or y1 <= 75.0)
            and b_type in ("PROSE", "HEADING")
            and (abs(x1 - body_right_margin) <= 10.0 or x1 >= page_rect.width * 0.78)
        )
        if is_flush_right_running_header:
            align = "right"
            block["align"] = "right"
            rule_align_right_bounds = (max(page_rect.x0 + 36.0, x0 - min(free_left_vec, 220.0)), x1 + 1.0)

    # Títulos display de abertura de capítulo/seção/sumário alinhados à direita (ex: Manning 30pt em x1 >= 440pt)
    if font_size >= 18.0 and x0 > 180.0 and x1 >= page_rect.width * 0.78 and not has_right_peer:
        align = "right"
        block["align"] = "right"
        if b_type == "DIAGRAM_LABEL":
            b_type = "PROSE"
            block["type"] = "PROSE"

    # Respiro editorial abaixo de filetes horizontais largos (padrão O'Reilly: Prefácio, Sumário, Folha de Rosto e Abertura de Capítulo):
    # Fontes condensadas originais (MyriadPro-SemiboldCond) têm caixa de ascendente alta que começa acima do filete;
    # ao trocar para Inter/NotoSans, o título colava ou cruzava a linha horizontal. Empurra target_y0 para baixo do filete
    # e alinha à direita rente ao fim do filete quando o título original era alinhado à direita.
    if font_size >= 15.0 and vector_obstacles:
        for obs in vector_obstacles:
            if not (obs.width >= 100.0 and obs.height <= 1.5):
                continue
            if (min(x1, obs.x1) - max(x0, obs.x0)) < 20.0:
                continue
            # Caso A: título imediatamente ABAIXO do filete horizontal
            if (y0 - 6.0) <= obs.y1 <= (y0 + font_size * 0.35):
                min_rule_gap = max(5.5, min(6.5, font_size * 0.22))
                desired_y0 = obs.y1 + min_rule_gap
                if desired_y0 > target_y0:
                    dy = desired_y0 - target_y0
                    target_y0 = desired_y0
                    y1_cap = bottom_limit if (has_bottom_peer and bottom_limit > target_y0 + 6.0) else (page_rect.y1 - 2.0)
                    target_y1 = min(y1_cap, target_y1 + dy)
                if not has_right_peer and abs(x1 - obs.x1) <= 4.0 and x0 >= obs.x0 + 30.0:
                    align = "right"
                    block["align"] = "right"
                    rule_align_right_bounds = (obs.x0, obs.x1)
                break
            # Caso B: rótulo de capítulo ("CHAPTER 1") imediatamente ACIMA do filete horizontal, rente à direita
            if (y1 - 4.0) <= obs.y0 <= (y1 + 10.0):
                if not has_right_peer and abs(x1 - obs.x1) <= 4.0 and x0 >= obs.x0 + 30.0:
                    align = "right"
                    block["align"] = "right"
                    rule_align_right_bounds = (obs.x0, obs.x1)
                break
            # Caso C: subtítulo imediatamente abaixo de um título grande que foi deslocado abaixo do filete
            # (ex.: "A Practical Introduction" logo abaixo de "Vector Databases" na folha de rosto O'Reilly)
            if obs.y1 < y0 - 15.0 and (y0 - obs.y1) <= 55.0:
                has_title_above = any(
                    o != block["bbox"]
                    and (min(x1, o[2]) - max(x0, o[0])) >= 20.0
                    and (o[1] - 6.0) <= obs.y1 <= (o[1] + 12.0)
                    and (o[3] - o[1]) >= 22.0
                    and (y0 - o[3]) <= 8.0
                    for o in all_page_bboxes
                )
                if has_title_above:
                    shift_sub = 7.5
                    target_y0 += shift_sub
                    y1_cap = bottom_limit if (has_bottom_peer and bottom_limit > target_y0 + 6.0) else (page_rect.y1 - 2.0)
                    target_y1 = min(y1_cap, target_y1 + shift_sub)
                    if not has_right_peer and abs(x1 - obs.x1) <= 4.0 and x0 >= obs.x0 + 30.0:
                        align = "right"
                        block["align"] = "right"
                        rule_align_right_bounds = (obs.x0, obs.x1)
                    break

    _plain_lead = re.sub(r"<[^>]+>", "", str(block.get("translated_text") or block.get("source_text") or "")).lstrip()
    _starts_with_bullet = (
        not block.get("toc_entry")
        and (
            _plain_lead.startswith(("•", "◦", "▪", "■", "▸", "‣", "◆", "◇", "○", "●", "□"))
            or (font_size <= 12.5 and bool(_NUMBERED_LIST_LEAD_RE.match(_plain_lead)))
        )
    )

    # Corrige automaticamente parágrafos largos de corpo (width > 280pt, font_size <= 11.5pt) que tenham sido
    # classificados anteriormente como 'center' devido ao recuo de 1ª linha em parágrafo de fim de página
    if b_type == "PROSE" and align == "center" and (x1 - x0) > 280.0 and orig_lines >= 2 and font_size <= 11.5:
        if _starts_with_bullet:
            align = "left"
            block["align"] = "left"
            block["first_line_indent"] = 0.0
        else:
            align = "justify"
            block["align"] = "justify"
            if float(block.get("first_line_indent", 0.0)) < 4.0:
                block["first_line_indent"] = 12.0

    # Se o bloco está sobreposto a uma captura de tela / imagem raster parcial (ex: caixas brancas de chamada na Fig. A.5 Pág. 279),
    # jamais expande horizontalmente além da caixa original (+1.5pt) para não estourar para fora da caixa branca na imagem!
    if block.get("_in_raster_image"):
        return pymupdf.Rect(x0, target_y0, min(right_limit, x1 + 1.5), target_y1)

    if b_type == "DIAGRAM_LABEL":
        if vector_obstacles is not None:
            # Se um rótulo de 1 a 3 linhas está dentro de uma caixa vetorial delimitada à esquerda e à direita
            # com margens originais simétricas (|free_left - free_right| <= 5.0pt), é um rótulo centralizado!
            if orig_lines <= 3 and has_vec_left_wall and has_vec_right_wall and free_left_vec <= 48.0 and free_right_vec <= 48.0 and abs(free_left_vec - free_right_vec) <= 5.0:
                align = "center"
                block["align"] = "center"
            if align == "center":
                sym_exp = min(free_left_vec, free_right_vec, 48.0 if orig_lines == 1 else 16.0)
                target_x0 = max(page_rect.x0 + 2.0, x0 - sym_exp)
                target_x1 = min(page_rect.x1 - 2.0, x1 + sym_exp)
            else:
                r_exp = min(free_right_vec, max_diagram_expand if orig_lines == 1 else 12.0)
                l_exp = 0.0
                # Se o rótulo dentro de uma caixa vetorial precisa de mais espaço para caber em PT-BR
                # e há espaço livre à esquerda dentro da mesma caixa (has_vec_left_wall), aproveita o interior da caixa!
                plain_trn = re.sub(r"<[^>]+>", "", str(block.get("translated_text") or block.get("source_text") or "")).strip()
                est_needed_w = (len(plain_trn) / max(orig_lines, 1)) * font_size * 0.54
                if (
                    orig_lines <= 3
                    and has_vec_left_wall
                    and has_vec_right_wall
                    and ((x1 - x0) + free_left_vec + free_right_vec) < 180.0
                    and ((x1 - x0) + r_exp) < est_needed_w
                ):
                    l_exp = min(free_left_vec, max(0.0, est_needed_w - ((x1 - x0) + r_exp) + 6.0), 42.0)
                target_x0 = max(page_rect.x0 + 2.0, x0 - l_exp)
                target_x1 = min(page_rect.x1 - 2.0, x1 + max(1.5, r_exp))
        else:
            if orig_lines >= 2:
                target_x0 = max(page_rect.x0 + 2.0, x0 - 1.5 if align == "center" else x0)
                target_x1 = min(right_limit, x1 + 1.5)
            else:
                target_x0 = max(page_rect.x0 + 2.0, x0 - 3.0 if align == "center" else x0)
                target_x1 = min(right_limit, x1 + (3.0 if align == "center" else 4.0))
    elif align == "left" or (align == "justify" and (x1 - x0) < 220.0):
        if align == "justify" and (x1 - x0) < 220.0:
            block["align"] = "left"
        is_narrow_multiline_diagram_prose = (not is_single_line_orig) and ((x1 - x0) < 185.0 or font_size <= 9.2)
        if b_type == "CODE_COMMENT":
            target_x1 = max(x1 + 2.0, min(right_limit, x1 + 95.0))
        elif is_narrow_multiline_diagram_prose:
            # Parágrafos multi-linha estreitos ao lado de diagramas (ex: Pág. 215 Fig. 8.14)
            # jamais devem expandir +14pt para a direita, evitando invadir setas e ícones vetoriais!
            target_x1 = min(right_limit, x1 + 2.0)
        elif is_single_line_orig and not has_right_peer:
            plain_trn_chk = str(block.get("translated_text") or "")
            if font_size >= 16.0:
                max_single_exp = max(140.0, font_size * 5.2)
            elif x0 <= page_rect.width * 0.28 and (
                " • " in plain_trn_chk or b_type == "HEADING" or (x1 - x0) >= 135.0
            ):
                max_single_exp = 220.0
            else:
                max_single_exp = 95.0
            if has_vec_right_wall:
                vec_right_cap = x1 + free_right_vec
                target_x1 = max(x1, min(right_limit, vec_right_cap, x1 + max_single_exp))
            else:
                target_x1 = max(x1 + 2.0, min(right_limit, x1 + max_single_exp))
        elif has_right_peer:
            # Em célula de tabela com outra coluna à direita, usa até o corredor seguro (ox0 - 18pt)
            target_x1 = max(x1 + 2.0, right_limit)
        elif _starts_with_bullet and not has_right_peer and not has_vec_right_wall and (x1 - x0) >= 200.0:
            target_x1 = max(x1 + 2.0, min(right_limit, max(x1 + 14.0, body_right_margin)))
        else:
            target_x1 = max(x1 + 2.0, min(right_limit, x1 + 14.0))
    elif align == "right":
        # Calcula dinamicamente a margem esquerda segura a partir do parágrafo acima ou da margem da página
        if rule_align_right_bounds is not None:
            target_x0 = max(rule_align_right_bounds[0], x0 - min(free_left_vec, 240.0))
            target_x1 = rule_align_right_bounds[1]
        else:
            above_x0s = [
                o[0] for o in all_page_bboxes
                if o != block["bbox"] and o[3] <= y0 + 2.0 and (o[2] - o[0]) > 140.0
            ]
            safe_left_margin = above_x0s[-1] if above_x0s else min((o[0] for o in all_page_bboxes), default=54.0)
            target_x1 = x1
            if is_single_line_orig or font_size >= 18.0:
                target_x0 = max(safe_left_margin, x0 - min(free_left_vec, 160.0))
            else:
                target_x0 = max(safe_left_margin, x0 - min(free_left_vec, 18.0))
    elif align == "center":
        sym_exp = min(free_left_vec, free_right_vec, peer_shared_left, peer_shared_right, 85.0 if is_single_line_orig else 18.0)
        safe_side = (
            max(16.0, min(x0, max(2.0, page_rect.x1 - x1), 36.0))
            if (x0 >= 24.0 and (page_rect.x1 - x1) >= 24.0)
            else 2.0
        )
        target_x0 = max(page_rect.x0 + safe_side, x0 - sym_exp)
        target_x1 = min(page_rect.x1 - safe_side, x1 + sym_exp)
    elif align == "justify":
        if x0 < right_limit - 30.0:
            target_x1 = min(target_x1, right_limit)

    # Trava dura de coluna de tabela detectada por PyMuPDF.find_tables():
    # 1. Se o texto original estava centralizado dentro da célula da tabela (folga >= 4pt em ambos os lados
    #    e centro a <= 4.5pt do centro da célula), centraliza na largura completa da célula ([col_x0+2, col_x1-2])!
    # 2. Caso contrário, trava target_x1 antes da borda direita da coluna para jamais invadir a coluna vizinha.
    tcol_bounds = block.get("table_col_bounds")
    if isinstance(tcol_bounds, (list, tuple)) and len(tcol_bounds) == 2:
        col_x0 = float(tcol_bounds[0])
        col_x1 = float(tcol_bounds[1])
        cell_w = col_x1 - col_x0
        if (
            cell_w > 18.0
            and (x0 - col_x0) >= 4.0
            and (col_x1 - x1) >= 4.0
            and abs(((x0 + x1) / 2.0) - ((col_x0 + col_x1) / 2.0)) <= 4.5
        ):
            target_x0 = col_x0 + 2.0
            target_x1 = col_x1 - 2.0
            block["align"] = "center"
        elif col_x1 > target_x0 + 12.0:
            target_x1 = min(target_x1, max(x1 + 1.0, col_x1 - 2.5))
    elif b_type == "TABLE_CELL" and not has_right_peer and not has_vec_right_wall:
        target_x1 = min(target_x1, x1 + 12.0)

    return pymupdf.Rect(target_x0, target_y0, target_x1, target_y1)


_TOC_TRAILING_NUM_RE = re.compile(
    r"^(.*?)(?:(?:\.\s*){2,}|…+|\.\s*(?=[\u2002\u2003])|[\u2002\u2003]+|\s+)((?:<[^>]+>)*\s*(?:\d{1,4}|[ivxlcdm]{1,6})\s*(?:</[^>]+>)*)$",
    re.DOTALL,
)


def parse_toc_entry_parts(
    block: Dict[str, Any],
    html_content: str,
    target_rect: pymupdf.Rect,
    page_width: float,
    fsize: float,
) -> Optional[Tuple[str, str, bool]]:
    """
    Identifica entradas de Sumário (TOC) — tanto com pontilhado `. . .` quanto com número de página
    alinhado à direita por espaço largo (padrão O'Reilly) — e retorna `(title_html_inner, page_num, draw_dots)`.
    Retorna `None` para prosa comum ou entradas de índice remissivo.
    """
    if block.get("type", "PROSE") != "PROSE" or target_rect.width < 130.0:
        return None
    orig_lcnt = int(block.get("orig_line_count", 1))
    if orig_lcnt > 3:
        return None

    inner = html_content.strip()
    if inner.startswith("<p>") and inner.endswith("</p>"):
        inner = inner[3:-4].strip()

    # Desembrulha tags de bloco inteiras (ex: <b>...</b> ou <i>...</i>) para não quebrar balanceamento ao dividir
    outer_wrappers: List[str] = []
    for tag in ("b", "i"):
        open_t, close_t = f"<{tag}>", f"</{tag}>"
        if inner.startswith(open_t) and inner.endswith(close_t):
            mid = inner[len(open_t):-len(close_t)]
            if close_t not in mid:
                outer_wrappers.append(tag)
                inner = mid.strip()

    m = _TOC_TRAILING_NUM_RE.match(inner)
    if not m:
        return None

    title_raw = m.group(1).rstrip(" .\u2002\u2003")
    page_num = html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
    if not title_raw or not page_num:
        return None
    # Nunca confunde entradas de índice remissivo ("termo, 91") ou intervalos ("10–20") com TOC
    plain_title = html.unescape(re.sub(r"<[^>]+>", "", title_raw)).strip()
    if not plain_title or plain_title.endswith((",", ";", "-", "–", "—", ":")):
        return None

    src_txt = str(block.get("source_text") or "")
    raw_tr = str(block.get("translated_text") or "")
    has_src_dots = bool(block.get("toc_has_dots")) or bool(
        re.search(r"(?:\.\s*){2,}\s*(?:<[^>]+>)*\s*(?:\d{1,4}|[ivxlcdm]{1,6})\s*(?:</[^>]+>)*$", src_txt)
    )
    has_em_space = any(ch in s for ch in ("\u2003", "\u2002") for s in (inner, raw_tr, src_txt))
    has_explicit_toc = bool(block.get("toc_entry"))

    if not has_src_dots and not has_explicit_toc:
        if block.get("align") == "center" or fsize >= 16.5:
            return None
        if not has_em_space and (target_rect.width < 180.0 or target_rect.x1 < page_width * 0.72):
            return None
        # Sem pontilhado no original nem marcação explícita: exige tabulação larga (\u2002/\u2003)
        # ou folga geométrica >= 24pt dentro da própria bbox original (prova de alinhamento à direita)
        if not has_em_space:
            if re.fullmatch(
                r"(?:part|parte|chapter|cap[íi]tulo|section|se[çc][ãa]o|appendix|ap[êe]ndice|"
                r"stage|etapa|step|passo|phase|fase|level|n[íi]vel|module|m[óo]dulo|unit|unidade|volume|book|livro)",
                plain_title.strip(),
                re.IGNORECASE,
            ):
                return None
            if orig_lcnt > 1:
                return None
            src_plain = html.unescape(re.sub(r"<[^>]+>", "", src_txt)).strip()
            if not re.search(r"\s+(?:\d{1,4}|[ivxlcdm]{1,6})$", src_plain):
                return None
            est_src_w = len(src_plain) * fsize * 0.42
            orig_w = float(block["bbox"][2]) - float(block["bbox"][0])
            if (orig_w - est_src_w) < 24.0:
                return None

    # Evita falso positivo em prosa comum terminada em ano ("... 2024")
    if not has_src_dots and not has_explicit_toc and len(page_num) == 4 and page_num.isdigit() and int(page_num) >= 1900:
        return None

    # Reaplica wrappers externos no título (o número já recebe <b> conforme block["bold"])
    for tag in reversed(outer_wrappers):
        title_raw = f"<{tag}>{title_raw}</{tag}>"

    return (title_raw, page_num, has_src_dots)

