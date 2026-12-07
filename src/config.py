"""Configurações globais do Tradutor Profissional de Livros em PDF (EN -> PT-BR)."""
from pathlib import Path
import pymupdf

# Flags padrão de extração/auditoria de texto no PyMuPDF:
# Inclui TEXT_IGNORE_ACTUALTEXT para impedir que tags /ActualText quebradas de PDFs
# (ex: Apress/Springer em cabeçalhos small-caps, pontilhados de Sumário \x08 e títulos \x07)
# truncam palavras, apaguem títulos ou encolham o bbox de redação.
PDF_EXTRACT_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT | getattr(pymupdf, "TEXT_IGNORE_ACTUALTEXT", 0)
PDF_DICT_TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT | getattr(pymupdf, "TEXT_IGNORE_ACTUALTEXT", 0)

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
WORK_DIR = BASE_DIR / "work"
BUNDLED_FONTS_DIR = BASE_DIR / "assets" / "fonts"
PROFILES_DIR = BASE_DIR / "profiles"


def resolve_font_file(filename: str, system_fallback: str) -> str:
    """Resolve primeiro a fonte embarcada em `assets/fonts/<filename>`, com fallback para o caminho do sistema."""
    bundled = BUNDLED_FONTS_DIR / filename
    if bundled.exists():
        return str(bundled)
    return system_fallback


FONT_ARCHIVE_DIRS = [
    d for d in [
        str(BUNDLED_FONTS_DIR),
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/truetype/gelasio-zorin-os",
        "/usr/share/fonts/truetype/inter-zorin-os",
        "/usr/share/fonts/truetype/jetbrains-mono-zorin-os",
        "/usr/share/fonts/truetype/noto",
    ]
    if Path(d).exists()
]

# Caminhos diretos de fontes TTF para uso no Pillow e PyMuPDF (priorizando assets/fonts/ embarcado no repositório)
PILLOW_FONTS = {
    "serif": {
        "regular": resolve_font_file("Gelasio-Regular.ttf", "/usr/share/fonts/truetype/gelasio-zorin-os/Gelasio-Regular.ttf"),
        "bold": resolve_font_file("Gelasio-Bold.ttf", "/usr/share/fonts/truetype/gelasio-zorin-os/Gelasio-Bold.ttf"),
        "italic": resolve_font_file("Gelasio-Italic.ttf", "/usr/share/fonts/truetype/gelasio-zorin-os/Gelasio-Italic.ttf"),
        "bold_italic": resolve_font_file("Gelasio-BoldItalic.ttf", "/usr/share/fonts/truetype/gelasio-zorin-os/Gelasio-BoldItalic.ttf"),
        "condensed": resolve_font_file("NotoSerif-SemiCondensed.ttf", "/usr/share/fonts/truetype/noto/NotoSerif-SemiCondensed.ttf"),
        "condensed_bold": resolve_font_file("NotoSerif-SemiCondensedBold.ttf", "/usr/share/fonts/truetype/noto/NotoSerif-SemiCondensedBold.ttf"),
    },
    "sans": {
        "regular": resolve_font_file("Inter-Regular.ttf", "/usr/share/fonts/truetype/inter-zorin-os/Inter-Regular.ttf"),
        "bold": resolve_font_file("Inter-Bold.ttf", "/usr/share/fonts/truetype/inter-zorin-os/Inter-Bold.ttf"),
        "extra_bold": resolve_font_file("Inter-ExtraBold.ttf", "/usr/share/fonts/truetype/inter-zorin-os/Inter-ExtraBold.ttf"),
        "italic": resolve_font_file("Inter-Italic.ttf", "/usr/share/fonts/truetype/inter-zorin-os/Inter-Italic.ttf"),
        "bold_italic": resolve_font_file("Inter-BoldItalic.ttf", "/usr/share/fonts/truetype/inter-zorin-os/Inter-BoldItalic.ttf"),
        "condensed": resolve_font_file("NotoSans-SemiCondensed.ttf", "/usr/share/fonts/truetype/noto/NotoSans-SemiCondensed.ttf"),
        "condensed_bold": resolve_font_file("NotoSans-SemiCondensedBold.ttf", "/usr/share/fonts/truetype/noto/NotoSans-SemiCondensedBold.ttf"),
        "ultra_condensed_light": resolve_font_file("RobotoCondensed-Light.ttf", "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Light.ttf"),
        "ultra_condensed_bold": resolve_font_file("RobotoCondensed-Bold.ttf", "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Bold.ttf"),
    },
    "mono": {
        "regular": resolve_font_file("JetBrainsMono-Regular.ttf", "/usr/share/fonts/truetype/jetbrains-mono-zorin-os/JetBrainsMono-Regular.ttf"),
        "bold": resolve_font_file("JetBrainsMono-Bold.ttf", "/usr/share/fonts/truetype/jetbrains-mono-zorin-os/JetBrainsMono-Bold.ttf"),
        "italic": resolve_font_file("JetBrainsMono-Italic.ttf", "/usr/share/fonts/truetype/jetbrains-mono-zorin-os/JetBrainsMono-Italic.ttf"),
        "bold_italic": resolve_font_file("JetBrainsMono-BoldItalic.ttf", "/usr/share/fonts/truetype/jetbrains-mono-zorin-os/JetBrainsMono-BoldItalic.ttf"),
    },
}

# Parâmetros de diagramação e Auto-Fit no PDF
DEFAULT_BATCH_MAX_BLOCKS = 45
DEFAULT_BATCH_MAX_CHARS = 18000
MIN_FONT_SCALE = 0.76
TARGET_EXPANSION_BUDGET_RATIO = 1.08

# Padrões de marcas d'água de sites de download que devem ser removidas automaticamente na extração
AUTO_WATERMARK_PATTERNS = (
    "oceanofpdf.com",
    "z-library.",
    "z-lib.sk",
    "1lib.sk",
    "allitebooks.com",
    "wowebook.org",
    "ebook-dl.com",
)

# Dicionário estrito Anti-Lusitanismo (PT-PT -> PT-BR obrigatório)
# Usado pelo verificador automático e pelo guia de estilo para bloquear português de Portugal.
PT_PT_FORBIDDEN_WORDS = {
    "ficheiro": "arquivo",
    "ficheiros": "arquivos",
    "utilizador": "usuário",
    "utilizadores": "usuários",
    "ecrã": "tela",
    "ecrãs": "telas",
    "consola": "console / terminal",
    "registar": "registrar",
    "registado": "registrado",
    "registos": "registros",
    "directoria": "diretório / pasta",
    "directorias": "diretórios / pastas",
    "directório": "diretório",
    "directórios": "diretórios",
    "planeamento": "planejamento",
    "optimização": "otimização",
    "optimizar": "otimizar",
    "óptimo": "ótimo",
    "óptima": "ótima",
    "actualizar": "atualizar",
    "actualização": "atualização",
    "actualizado": "atualizado",
    "contacto": "contato",
    "contactos": "contatos",
    "facto": "fato",
    "factos": "fatos",
    "projecto": "projeto",
    "projectos": "projetos",
    "objecto": "objeto",
    "objectos": "objetos",
    "acção": "ação",
    "acções": "ações",
    "secção": "seção",
    "secções": "seções",
    "excepção": "exceção",
    "excepções": "exceções",
    "deteção": "detecção",
    "arquitetura de computadores": None,  # válido em ambos
    "telemóvel": "celular / smartphone",
    "sítio web": "site",
    "endereço electrónico": "e-mail",
    "correio electrónico": "e-mail",
}

# Padrões regex de construções gramaticais típicas de Portugal ("a + infinitivo" progressivo)
PT_PT_FORBIDDEN_REGEX = [
    (
        r"\b(está|estão|estava|estavam|esteja|estiver)\s+a\s+(executar|processar|rodar|carregar|ler|escrever|compilar|calcular|enviar|receber|funcionar|tentar|criar|gerar|retornar|usar|utilizar)\b",
        "Use gerúndio do Português do Brasil (ex: 'está executando', 'está processando') em vez de 'está a + infinitivo'.",
    ),
]
