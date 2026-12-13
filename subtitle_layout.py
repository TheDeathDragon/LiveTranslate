"""Long-text layout options shared by the subtitle window and the OBS page (no Qt)."""

LAYOUT_MODES = ("wrap", "ellipsis", "shrink", "rollup")
GROWS = ("up", "center", "down")
LAYOUT_PRESETS = {
    "wrap": {"max_lines": 2, "overflow_keep": "tail", "fixed_height": True, "grow": "up"},
    "ellipsis": {"max_lines": 1, "overflow_keep": "tail", "fixed_height": True, "grow": "up"},
    "shrink": {"max_lines": 2, "overflow_keep": "tail", "fixed_height": True, "grow": "up"},
    "rollup": {"max_lines": 3, "overflow_keep": "tail", "fixed_height": True, "grow": "up"},
}
# Settings saved before the layout options keep the old look: unlimited lines, height follows text.
LEGACY_LAYOUT = {"layout_mode": "wrap", "max_lines": 0, "overflow_keep": "tail", "fixed_height": False, "grow": "center"}
SHRINK_MIN = 0.7


def layout_options(settings: dict) -> dict:
    s = settings or {}
    mode = s.get("layout_mode") if s.get("layout_mode") in LAYOUT_MODES else "wrap"
    try:
        max_lines = max(0, min(4, int(s.get("max_lines", 2))))
    except (TypeError, ValueError):
        max_lines = 2
    if mode in ("ellipsis", "rollup") and max_lines == 0:
        max_lines = LAYOUT_PRESETS[mode]["max_lines"]
    return {
        "mode": mode,
        "max_lines": max_lines,
        "keep": "head" if s.get("overflow_keep") == "head" else "tail",
        "fixed": bool(s.get("fixed_height", False)) and max_lines > 0,
        "grow": s.get("grow") if s.get("grow") in GROWS else "center",
    }
