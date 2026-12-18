"""Gerenciador de fontes para substituição de fontes PDF subsetted por fontes Unicode PT-BR."""
from typing import Dict, Any
import re
import pymupdf
from .config import FONT_ARCHIVE_DIRS, PILLOW_FONTS

MATH_FONT_KEYWORDS = (
    "cmmi", "cmsy", "cmex", "msam", "msbm", "math", "symbol",
    "stix", "euex", "eufm", "mtmi", "mtsy", "mtex", "rsfso", "type3",
    "advp4c4e74", "advp4c4e59", "mathematicalpi", "universalmath",
)

MONO_FONT_KEYWORDS = (
    "mono", "courier", "consolas", "menlo", "monaco", "inconsolata",
    "code", "cmtt", "typewriter", "lucide", "jetbrains", "dejavusansmono",
    "liberationmono", "nimbusmono",
)

SANS_FONT_KEYWORDS = (
    "sans", "arial", "helvetica", "inter", "calibri", "futura",
    "myriad", "tahoma", "verdana", "gill", "franklin", "trebuchet",
    "cmss", "roboto", "ubuntu", "lato", "avenir", "din", "gothic",
    "nimbussans", "liberationsans", "gilroy", "guardian", "proxima",
    "montserrat", "poppins", "nunito", "opensans", "sourcesans",
    "plexsans", "notosans", "segoe",
)

SERIF_FONT_KEYWORDS = (
    "serif", "times", "georgia", "garamond", "palatino", "cambria",
    "gelasio", "minion", "baskerville", "caslon", "bookman", "century",
    "cmr", "cmbx", "cmti", "charter", "merriweather", "utopia", "roman",
)


def strip_subset_prefix(font_name: str) -> str:
    """Remove o prefixo de subset de 6 letras do PDF (ex: 'ABCDEF+TimesNewRoman' -> 'TimesNewRoman')."""
    if not font_name:
        return ""
    if "+" in font_name and len(font_name.split("+", 1)[0]) == 6:
        return font_name.split("+", 1)[1]
    return font_name


def detect_font_category(font_name: str, flags: int = 0) -> str:
    """
    Detecta a categoria tipográfica de um span do PDF:
    Retorna: 'math', 'mono', 'sans' ou 'serif'.
    """
    clean = strip_subset_prefix(font_name).lower()

    if any(k in clean for k in MATH_FONT_KEYWORDS):
        return "math"
    if any(k in clean for k in MONO_FONT_KEYWORDS) or (flags & 8):
        return "mono"
    if any(k in clean for k in SANS_FONT_KEYWORDS):
        return "sans"
    if any(k in clean for k in SERIF_FONT_KEYWORDS) or (flags & 4):
        return "serif"
    # Padrão para livros técnicos: se não tem flag serif, verificar pelo nome
    return "serif" if (flags & 4) else "sans"


_ITALIC_TOKEN_RE = re.compile(r"(?:^|[-_])(?:it|ital)(?:$|[-_0-9])")


def detect_span_style(font_name: str, flags: int = 0) -> Dict[str, bool]:
    """Detecta se o span é negrito, itálico ou sobrescrito."""
    clean = strip_subset_prefix(font_name).lower()
    is_bold = bool(flags & 16) or any(k in clean for k in ("bold", "black", "heavy", "demi", "semibold", "cmbx"))
    is_italic = (
        bool(flags & 2)
        or any(k in clean for k in ("italic", "oblique", "slanted", "cmti"))
        or bool(_ITALIC_TOKEN_RE.search(clean))
    )
    is_super = bool(flags & 1)
    return {
        "bold": is_bold,
        "italic": is_italic,
        "superscript": is_super,
    }


def get_font_archive() -> pymupdf.Archive:
    """Retorna o objeto pymupdf.Archive com todos os diretórios de fontes Unicode PT-BR."""
    return pymupdf.Archive(FONT_ARCHIVE_DIRS)


def pick_best_unicode_family(category: str, orig_font_name: str = "", condensed: bool = False) -> str:
    """
    Escolhe automaticamente a fonte Unicode PT-BR mais fiel às métricas da fonte original de QUALQUER livro/editora:
    - Times / Liberation / Nimbus / Computer Modern (CMR) -> LiberationSerif (métrica compacta)
    - Georgia / Palatino / Garamond / Charter / Cambria -> Gelasio (métrica mais larga)
    - Helvetica / Arial / NimbusSans / LiberationSans -> LiberationSans
    - Inter / Roboto / Calibri / Segoe / Myriad -> Inter
    - Courier / Consolas / Menlo / JetBrains -> JetBrainsMono
    """
    clean = strip_subset_prefix(orig_font_name).lower()
    if category == "mono":
        return "JetBrainsMono"
    if category == "sans":
        if condensed:
            return "NotoSansCond"
        if any(k in clean for k in ("helvetica", "arial", "liberation", "nimbus", "gothic", "univers")):
            return "LiberationSans"
        return "Inter"
    # Serif
    if condensed:
        return "NotoSerifCond"
    if any(k in clean for k in ("georgia", "palatino", "garamond", "charter", "gelasio", "cambria", "bookman", "minion")):
        return "Gelasio"
    return "LiberationSerif"


def get_htmlbox_css(
    category: str = "serif",
    font_size: float = 10.5,
    color_hex: str = "#000000",
    align: str = "left",
    line_height: float = 1.25,
    condensed: bool = False,
    first_line_indent: float = 0.0,
    orig_font_name: str = "",
) -> str:
    """
    Gera a folha de estilo CSS completa com @font-face para o motor insert_htmlbox do PyMuPDF.
    """
    primary_family = pick_best_unicode_family(category, orig_font_name=orig_font_name, condensed=condensed)

    indent_Rule = f"text-indent: {first_line_indent:.1f}pt;" if first_line_indent > 2.0 else ""

    return f"""
@font-face {{ font-family: LiberationSerif; src: url(LiberationSerif-Regular.ttf); }}
@font-face {{ font-family: LiberationSerif; src: url(LiberationSerif-Bold.ttf); font-weight: bold; }}
@font-face {{ font-family: LiberationSerif; src: url(LiberationSerif-Italic.ttf); font-style: italic; }}
@font-face {{ font-family: LiberationSerif; src: url(LiberationSerif-BoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: LiberationSans; src: url(LiberationSans-Regular.ttf); }}
@font-face {{ font-family: LiberationSans; src: url(LiberationSans-Bold.ttf); font-weight: bold; }}
@font-face {{ font-family: LiberationSans; src: url(LiberationSans-Italic.ttf); font-style: italic; }}
@font-face {{ font-family: LiberationSans; src: url(LiberationSans-BoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: Gelasio; src: url(Gelasio-Regular.ttf); }}
@font-face {{ font-family: Gelasio; src: url(Gelasio-Bold.ttf); font-weight: bold; }}
@font-face {{ font-family: Gelasio; src: url(Gelasio-Italic.ttf); font-style: italic; }}
@font-face {{ font-family: Gelasio; src: url(Gelasio-BoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: NotoSerifCond; src: url(NotoSerif-SemiCondensed.ttf); }}
@font-face {{ font-family: NotoSerifCond; src: url(NotoSerif-SemiCondensedBold.ttf); font-weight: bold; }}
@font-face {{ font-family: NotoSerifCond; src: url(NotoSerif-SemiCondensedItalic.ttf); font-style: italic; }}
@font-face {{ font-family: NotoSerifCond; src: url(NotoSerif-SemiCondensedBoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: Inter; src: url(Inter-Regular.ttf); }}
@font-face {{ font-family: Inter; src: url(Inter-Bold.ttf); font-weight: bold; }}
@font-face {{ font-family: Inter; src: url(Inter-Italic.ttf); font-style: italic; }}
@font-face {{ font-family: Inter; src: url(Inter-BoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: NotoSansCond; src: url(NotoSans-SemiCondensed.ttf); }}
@font-face {{ font-family: NotoSansCond; src: url(NotoSans-SemiCondensedBold.ttf); font-weight: bold; }}
@font-face {{ font-family: NotoSansCond; src: url(NotoSans-SemiCondensedItalic.ttf); font-style: italic; }}
@font-face {{ font-family: NotoSansCond; src: url(NotoSans-SemiCondensedBoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: JetBrainsMono; src: url(JetBrainsMono-Regular.ttf); }}
@font-face {{ font-family: JetBrainsMono; src: url(JetBrainsMono-Bold.ttf); font-weight: bold; }}
@font-face {{ font-family: JetBrainsMono; src: url(JetBrainsMono-Italic.ttf); font-style: italic; }}
@font-face {{ font-family: JetBrainsMono; src: url(JetBrainsMono-BoldItalic.ttf); font-weight: bold; font-style: italic; }}

@font-face {{ font-family: DejaVuMath; src: url(DejaVuMathTeXGyre.ttf); }}

body, p, i, b, span {{
    font-family: {primary_family}, LiberationSerif, DejaVuMath;
    font-size: {font_size:.2f}pt;
    color: {color_hex};
    text-align: {align};
    line-height: {line_height:.2f};
    margin: 0;
    padding: 0;
    {indent_Rule}
}}
a {{
    text-decoration: none;
    color: inherit;
}}
code, .code-inline {{
    font-family: JetBrainsMono, DejaVuMath;
    font-size: {max(font_size * 0.90, 6.5):.2f}pt;
}}
.math-inline {{
    font-family: Gelasio, LiberationSerif, DejaVuMath;
    font-style: italic;
}}
sub, sup, sub i, sup i, sub b, sup b {{
    font-size: {max(font_size * 0.72, 6.0):.2f}pt;
}}
table.vp-list {{
    border-collapse: collapse;
    border-spacing: 0;
    margin: 0;
    padding: 0;
    width: 100%;
}}
td.vp-bul, td.vp-bbody {{
    font-family: {primary_family}, LiberationSerif, DejaVuMath;
    font-size: {font_size:.2f}pt;
    color: {color_hex};
    line-height: {line_height:.2f};
    margin: 0;
    padding: 0;
    vertical-align: top;
}}
td.vp-bul {{
    text-align: left;
}}
td.vp-bbody {{
    text-align: {align};
}}
"""


def get_pillow_font_path(category: str = "sans", bold: bool = False, italic: bool = False, condensed: bool = False) -> str:
    """Retorna o caminho do arquivo .ttf para renderização em imagens/capa via Pillow."""
    cat = category if category in PILLOW_FONTS else "sans"
    family = PILLOW_FONTS[cat]
    if condensed and "condensed" in family:
        return family["condensed_bold"] if bold and "condensed_bold" in family else family["condensed"]
    if bold and italic and "bold_italic" in family:
        return family["bold_italic"]
    if bold and "bold" in family:
        return family["bold"]
    if italic and "italic" in family:
        return family["italic"]
    return family["regular"]


def int_color_to_hex(color_int: int) -> str:
    """Converte inteiro RGB do PyMuPDF para string hexadecimal '#RRGGBB'."""
    if color_int is None:
        return "#000000"
    r = (color_int >> 16) & 255
    g = (color_int >> 8) & 255
    b = color_int & 255
    return f"#{r:02x}{g:02x}{b:02x}"
