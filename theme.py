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
    "nord": {
        "dark": _p("#2e3440", "#3b4252", "#eceff4", "#d8dee9", "#7b88a1", "#88c0d0", "#a3be8c", "#ebcb8b", "#b48ead", "#d08770", "#bf616a"),
        "light": _p("#eceff4", "#dfe3eb", "#2e3440", "#434c5e", "#7b88a1", "#5e81ac", "#5d8243", "#a5822a", "#8f6b88", "#b5603d", "#b04652"),
    },
    "dracula": {
        "dark": _p("#282a36", "#44475a", "#f8f8f2", "#e2e2dc", "#6272a4", "#8be9fd", "#50fa7b", "#f1fa8c", "#bd93f9", "#ffb86c", "#ff5555"),
        "light": _p("#fffbeb", "#efeddc", "#1f1f1f", "#3a3a3a", "#6c664b", "#036a96", "#14710a", "#846e15", "#644ac9", "#a34d14", "#cb3a2a"),
    },
    "monokai": {
        "dark": _p("#272822", "#3e3d32", "#f8f8f2", "#d6d6cc", "#75715e", "#66d9ef", "#a6e22e", "#e6db74", "#ae81ff", "#fd971f", "#f92672"),
        "light": _p("#fafafa", "#ececec", "#272822", "#49483e", "#8a8a80", "#0089b3", "#5c8a00", "#998f2f", "#684d99", "#cf7000", "#d91e5b"),
    },
    "solarized": {
        "dark": _p("#002b36", "#073642", "#eee8d5", "#93a1a1", "#657b83", "#268bd2", "#859900", "#b58900", "#6c71c4", "#cb4b16", "#dc322f"),
        "light": _p("#fdf6e3", "#eee8d5", "#073642", "#586e75", "#93a1a1", "#268bd2", "#859900", "#b58900", "#6c71c4", "#cb4b16", "#dc322f"),
    },
    "gruvbox": {
        "dark": _p("#282828", "#3c3836", "#fbf1c7", "#ebdbb2", "#928374", "#83a598", "#b8bb26", "#fabd2f", "#d3869b", "#fe8019", "#fb4934"),
        "light": _p("#fbf1c7", "#ebdbb2", "#282828", "#3c3836", "#7c6f64", "#076678", "#79740e", "#b57614", "#8f3f71", "#af3a03", "#9d0006"),
    },
    "tokyo_night": {
        "dark": _p("#1a1b26", "#24283b", "#c0caf5", "#a9b1d6", "#565f89", "#7aa2f7", "#9ece6a", "#e0af68", "#bb9af7", "#ff9e64", "#f7768e"),
        "light": _p("#e1e2e7", "#d0d5e3", "#343b58", "#4c505e", "#6172b0", "#2e7de9", "#587539", "#8c6c3e", "#9854f1", "#b15c00", "#f52a65"),
    },
    "catppuccin": {
        "dark": _p("#1e1e2e", "#313244", "#cdd6f4", "#bac2de", "#6c7086", "#89b4fa", "#a6e3a1", "#f9e2af", "#cba6f7", "#fab387", "#f38ba8"),
        "light": _p("#eff1f5", "#e6e9ef", "#4c4f69", "#5c5f77", "#8c8fa1", "#1e66f5", "#40a02b", "#df8e1d", "#8839ef", "#fe640b", "#d20f39"),
    },
    "one_dark": {
        "dark": _p("#282c34", "#3e4452", "#e5c07b", "#abb2bf", "#636d83", "#61afef", "#98c379", "#e5c07b", "#c678dd", "#d19a66", "#e06c75"),
        "light": _p("#fafafa", "#eaeaeb", "#383a42", "#50525a", "#a0a1a7", "#4078f2", "#50a14f", "#986801", "#a626a4", "#c18401", "#e45649"),
    },
    "everforest": {
        "dark": _p("#2d353b", "#343f44", "#d3c6aa", "#c5b99f", "#859289", "#7fbbb3", "#a7c080", "#dbbc7f", "#d699b6", "#e69875", "#e67e80"),
        "light": _p("#fdf6e3", "#f4f0d9", "#5c6a72", "#6b7a82", "#939f91", "#3a94c5", "#8da101", "#dfa000", "#df69ba", "#f57d26", "#f85552"),
    },
    "kanagawa": {
        "dark": _p("#1f1f28", "#2a2a37", "#dcd7ba", "#c8c093", "#727169", "#7e9cd8", "#98bb6c", "#e6c384", "#957fb8", "#ffa066", "#e82424"),
        "light": _p("#f2ecbc", "#e7dba0", "#545464", "#43436c", "#8a8980", "#4d699b", "#6f894e", "#77713f", "#624c83", "#cc6d00", "#c84053"),
    },
}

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
        return s
    preset = s.get("preset", "default")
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
