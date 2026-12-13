import functools
import logging

log = logging.getLogger("LiveTranslate.Theme")

ACCENTS = {
    "blue": "#2f6fed",
    "teal": "#0f9488",
    "green": "#2f8f46",
    "amber": "#c27c0e",
    "red": "#d13b3b",
    "pink": "#c2417a",
    "violet": "#7a4fd6",
    "slate": "#5b6577",
}
DEFAULT_ACCENT = "blue"

_KEYS = ("bg", "header", "text", "dim", "meta", "accent", "ok", "warn", "tok", "cost", "error")


def _p(*values):
    return dict(zip(_KEYS, values))


SCHEMES = {
    "default": {
        "dark": _p("#000000", "#1a1a2e", "#ffffff", "#cccccc", "#888899", "#66ccff", "#88bb88", "#ddbb88", "#cc99cc", "#ffaa55", "#f87171"),
        "light": _p("#f6f7f9", "#e4e7ec", "#111318", "#3c424d", "#6b7280", "#0969da", "#1a7f37", "#9a6700", "#8250df", "#bc4c00", "#cf222e"),
    },
    "high_contrast": {
        "dark": _p("#000000", "#1a1a1a", "#ffffff", "#b3b3b3", "#a5a5a5", "#1aebff", "#3ff23f", "#ffd370", "#c586c0", "#f38518", "#f48771"),
        "light": _p("#ffffff", "#ebebeb", "#000000", "#696969", "#7f7f7f", "#0f4a85", "#136c13", "#895503", "#5e2cbc", "#811f3f", "#b5200d"),
    },
    "sepia": {
        "dark": _p("#342e25", "#40382c", "#ffd595", "#d2b07c", "#a48a63", "#48d1cc", "#879a39", "#d0a215", "#8b7ec8", "#da702c", "#ff7f6f"),
        "light": _p("#f1e8d0", "#e6ddc5", "#5b4636", "#705c4b", "#8a7966", "#008b8b", "#66800b", "#a97f00", "#5e409d", "#bc5215", "#af3029"),
    },
    "flexoki": {
        "dark": _p("#100f0f", "#1c1b1a", "#cecdc3", "#b7b5ac", "#878580", "#4385be", "#879a39", "#d0a215", "#8b7ec8", "#da702c", "#de594c"),
        "light": _p("#fffcf0", "#f2f0e5", "#100f0f", "#575653", "#6f6e69", "#205ea6", "#66800b", "#ad8301", "#5e409d", "#bc5215", "#af3029"),
    },
    "solarized": {
        "dark": _p("#002b36", "#073642", "#eee8d5", "#93a1a1", "#677e86", "#268bd2", "#859900", "#b58900", "#6c71c4", "#cb4b16", "#e25452"),
        "light": _p("#fdf6e3", "#eee8d5", "#073642", "#586e75", "#748585", "#268bd2", "#859900", "#b58900", "#6c71c4", "#cb4b16", "#dc322f"),
    },
    "gruvbox": {
        "dark": _p("#282828", "#3c3836", "#fbf1c7", "#ebdbb2", "#928374", "#83a598", "#b8bb26", "#fabd2f", "#d3869b", "#fe8019", "#fb4934"),
        "light": _p("#fbf1c7", "#ebdbb2", "#282828", "#3c3836", "#7c6f64", "#076678", "#79740e", "#b57614", "#8f3f71", "#af3a03", "#9d0006"),
    },
    "nord": {
        "dark": _p("#2e3440", "#3b4252", "#eceff4", "#d8dee9", "#7c89a2", "#88c0d0", "#a3be8c", "#ebcb8b", "#b48ead", "#d08770", "#ca7c84"),
        "light": _p("#eceff4", "#dfe3eb", "#2e3440", "#434c5e", "#717f9a", "#5e81ac", "#5d8243", "#a5822a", "#8f6b88", "#b5603d", "#b04652"),
    },
    "tokyo_night": {
        "dark": _p("#1a1b26", "#24283b", "#c0caf5", "#a9b1d6", "#656f9e", "#7aa2f7", "#9ece6a", "#e0af68", "#bb9af7", "#ff9e64", "#f7768e"),
        "light": _p("#e1e2e7", "#d0d5e3", "#343b58", "#4c505e", "#6172b0", "#2e7de9", "#587539", "#8c6c3e", "#9854f1", "#b15c00", "#d80a46"),
    },
    "catppuccin": {
        "dark": _p("#1e1e2e", "#313244", "#cdd6f4", "#bac2de", "#6f748a", "#89b4fa", "#a6e3a1", "#f9e2af", "#cba6f7", "#fab387", "#f38ba8"),
        "light": _p("#eff1f5", "#e6e9ef", "#4c4f69", "#5c5f77", "#7b7f93", "#1e66f5", "#40a02b", "#df8e1d", "#8839ef", "#fe640b", "#d20f39"),
    },
    "dracula": {
        "dark": _p("#282a36", "#44475a", "#f8f8f2", "#e2e2dc", "#6f7eab", "#8be9fd", "#50fa7b", "#f1fa8c", "#bd93f9", "#ffb86c", "#ff5555"),
        "light": _p("#fffbeb", "#efeddc", "#1f1f1f", "#3a3a3a", "#6c664b", "#036a96", "#14710a", "#846e15", "#644ac9", "#a34d14", "#cb3a2a"),
    },
    "rose_pine": {
        "dark": _p("#191724", "#1f1d2e", "#e0def4", "#908caa", "#706c88", "#9ccfd8", "#95b1ac", "#f6c177", "#c4a7e7", "#ebbcba", "#eb6f92"),
        "light": _p("#faf4ed", "#f2e9e1", "#464261", "#686482", "#868193", "#286983", "#6d8f89", "#c87d00", "#907aa9", "#ca7773", "#9c4e65"),
    },
    "ayu": {
        "dark": _p("#0d1017", "#141821", "#fcf8ec", "#bebcb5", "#60697e", "#e6b450", "#aad94c", "#ffb454", "#d2a6ff", "#ff8f40", "#f07178"),
        "light": _p("#fcfcfc", "#ebeef0", "#020a12", "#5c6166", "#7d8999", "#d67d00", "#74a000", "#ca8400", "#a37acc", "#e57214", "#c83237"),
    },
}

# Schemes dropped in 1.0; saved styles move to the closest remaining one.
RETIRED_SCHEMES = {"monokai": "dracula", "one_dark": "tokyo_night", "everforest": "gruvbox", "kanagawa": "flexoki"}

SCHEME_ORDER = list(SCHEMES) + ["custom"]

_CUSTOM_MAP = {"bg": "bg_color", "header": "header_color", "text": "translation_color",
               "dim": "original_color", "meta": "timestamp_color"}


def system_is_dark() -> bool:
    try:
        import darkdetect
        return bool(darkdetect.isDark())
    except Exception:
        return True


def resolve_mode(mode: str) -> str:
    if mode == "light":
        return "light"
    if mode == "dark":
        return "dark"
    return "dark" if system_is_dark() else "light"


def migrate_style(style: dict) -> dict:
    s = dict(style or {})
    for k in ("original_font_family", "translation_font_family"):
        if s.get(k) == "Microsoft YaHei":
            s[k] = "Microsoft YaHei UI"
    if "scheme" in s:
        s["scheme"] = RETIRED_SCHEMES.get(s["scheme"], s["scheme"])
        return s
    preset = s.get("preset", "default")
    preset = RETIRED_SCHEMES.get(preset, preset)
    if preset in SCHEMES:
        s["scheme"] = preset
    elif preset == "custom":
        s["scheme"] = "custom"
    else:
        s["scheme"] = "default"
    if preset == "light":
        s["overlay_mode"] = "light"
    s.setdefault("overlay_mode", "dark")
    return s


def _rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return f"{int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)}"


def _linear(hex_color: str) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (int(x) for x in _rgb(hex_color).split(","))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_linear(a), _linear(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@functools.lru_cache(maxsize=256)
def fade_limit(fg: str, bg: str, floor: float) -> float:
    """Largest blend of fg toward bg that keeps WCAG contrast at or above floor."""
    def mix(k):
        f, b = _rgb(fg).split(","), _rgb(bg).split(",")
        return "#" + "".join(f"{round(int(x) + (int(y) - int(x)) * k):02x}" for x, y in zip(f, b))
    if contrast(fg, bg) <= floor:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if contrast(mix(mid), bg) >= floor else (lo, mid)
    return lo


def _luma(hex_color: str) -> float:
    r, g, b = (int(x) for x in _rgb(hex_color).split(","))
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255


def overlay_tokens(style: dict) -> dict:
    s = migrate_style(style)
    scheme = s.get("scheme", "default")
    mode = resolve_mode(s.get("overlay_mode", "dark"))
    if scheme == "custom":
        base = dict(SCHEMES["default"]["dark" if _luma(s.get("bg_color", "#000000")) < 0.5 else "light"])
        for k, sk in _CUSTOM_MAP.items():
            if s.get(sk):
                base[k] = s[sk]
    else:
        base = dict(SCHEMES.get(scheme, SCHEMES["default"])[mode])
    dark = _luma(base["bg"]) < 0.5
    base["is_dark"] = dark
    base["fg_rgb"] = "255,255,255" if dark else "0,0,0"
    base["chrome"] = base["dim"]
    base["chrome_hover"] = base["text"]
    base["error_rgb"] = _rgb(base["error"])
    base["ok_rgb"] = _rgb(base["ok"])
    base["warn_rgb"] = _rgb(base["warn"])
    return base


def crisp(font):
    """Full hinting snaps CJK stems to the pixel grid; default DirectWrite hinting looks blurry at 100% scale."""
    from PySide6.QtGui import QFont

    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    return font


def ui_font(point_size: float):
    """The interface font chain at a given size; follows the ui_font setting."""
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    font = QFont(QApplication.font())
    font.setPointSizeF(point_size)
    return crisp(font)


def ui_font_families(family: str = "") -> list[str]:
    from PySide6.QtGui import QFontDatabase

    available = set(QFontDatabase.families())
    chain = [family] if family else []
    chain += ["Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei"]
    out = []
    for f in chain:
        if f and f in available and f not in out:
            out.append(f)
    return out


def apply_app_font(family: str = "", refresh: bool = False):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    fams = ui_font_families(family)
    font = QFont(app.font())
    if fams:
        font.setFamilies(fams)
    font.setPointSize(9)
    app.setFont(crisp(font))
    try:
        from qfluentwidgets import fontFamilies, setFontFamilies
        from qfluentwidgets.common.style_sheet import updateStyleSheet
    except ImportError:
        return
    old = fontFamilies()
    if fams:
        setFontFamilies(fams)
    if refresh:
        updateStyleSheet()
        for w in app.allWidgets():
            f = w.font()
            if f.families() == old:
                f.setFamilies(fams)
                w.setFont(f)


def apply_app_theme(settings: dict):
    try:
        from qfluentwidgets import Theme, setTheme, setThemeColor
    except ImportError:
        log.warning("qfluentwidgets missing, skipping app theme")
        return
    mode = (settings or {}).get("theme_mode", "system")
    accent = (settings or {}).get("accent_color", DEFAULT_ACCENT)
    theme = {"light": Theme.LIGHT, "dark": Theme.DARK}.get(mode, Theme.AUTO)
    setTheme(theme, lazy=True)
    apply_palette(resolve_mode(mode) == "dark")
    setThemeColor(ACCENTS.get(accent, accent if str(accent).startswith("#") else ACCENTS[DEFAULT_ACCENT]))


def apply_palette(dark: bool):
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    # Replacing the QStyle under widgets that have style sheets leaves them with a freed style (crash on accent change).
    if app.style().name().lower() != "fusion":
        app.setStyle("Fusion")
    pal = QPalette()
    if dark:
        base, alt, text, window, button = "#1f1f1f", "#2b2b2b", "#e8e8e8", "#202020", "#2d2d2d"
        disabled = "#7a7a7a"
    else:
        base, alt, text, window, button = "#ffffff", "#f3f3f3", "#1b1b1b", "#f3f3f3", "#fbfbfb"
        disabled = "#a0a0a0"
    for role, c in (
        (QPalette.ColorRole.Window, window),
        (QPalette.ColorRole.WindowText, text),
        (QPalette.ColorRole.Base, base),
        (QPalette.ColorRole.AlternateBase, alt),
        (QPalette.ColorRole.Text, text),
        (QPalette.ColorRole.Button, button),
        (QPalette.ColorRole.ButtonText, text),
        (QPalette.ColorRole.ToolTipBase, alt),
        (QPalette.ColorRole.ToolTipText, text),
        (QPalette.ColorRole.PlaceholderText, disabled),
    ):
        pal.setColor(role, QColor(c))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(disabled))
    try:
        from qfluentwidgets import themeColor
        pal.setColor(QPalette.ColorRole.Highlight, themeColor())
    except Exception:
        pass
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal)
