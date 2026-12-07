import theme


def test_migrate_style_upgrades_yahei_to_ui_variant():
    s = theme.migrate_style({"scheme": "default", "original_font_family": "Microsoft YaHei", "translation_font_family": "Segoe UI"})
    assert s["original_font_family"] == "Microsoft YaHei UI"
    assert s["translation_font_family"] == "Segoe UI"
