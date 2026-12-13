## Summary

What does this change and why? Link the issue: `Fixes #`

## Testing

- [ ] `pytest -q tests` passes (with `QT_QPA_PLATFORM=offscreen`)
- [ ] `ruff check --select F,E,W --ignore E501,E402 *.py tests/*.py` passes
- [ ] Tested in the running app (describe how)

## Checklist

- [ ] New UI text added to both `i18n/en.yaml` and `i18n/zh.yaml`
- [ ] User-visible changes noted in `i18n/CHANGELOG_en.md` and `i18n/CHANGELOG_zh.md`
- [ ] Screenshots attached for UI changes
- [ ] No API keys, settings files, logs or models committed
