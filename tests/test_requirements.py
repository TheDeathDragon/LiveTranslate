from pathlib import Path


def _requirement_lines() -> set[str]:
    return {
        line.split("#", 1)[0].strip().lower()
        for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }


def test_funasr_uses_published_dependency_metadata():
    """Install a current FunASR normally instead of copying its dependencies."""
    requirements = _requirement_lines()

    assert {
        "funasr>=1.3.28",
        "hydra-core>=1.3.2",
        "soundfile>=0.12.1",
    } <= requirements
    assert "editdistance-s>=1.0.0" not in requirements


def test_numpy_numba_versions_support_python_312_resolution():
    requirements = _requirement_lines()

    assert "numpy>=1.24.0,<2.3" in requirements
    assert "numba>=0.59.0" in requirements


def test_full_requirements_pin_yasbd_and_drop_pysbd():
    requirements = _requirement_lines()

    assert "yasbd-lib>=1.0,<2.0" in requirements
    assert not any(r.startswith("pysbd") for r in requirements)


def test_readmes_do_not_describe_the_removed_editdistance_workaround():
    for path in (Path("README.md"), Path("README_zh.md")):
        text = path.read_text(encoding="utf-8").lower()
        assert "editdistance-s" not in text


def test_min_requirements_omit_torch_stack():
    lines = {
        line.split("#", 1)[0].strip().lower()
        for line in Path("requirements-min.txt").read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }

    assert any(line.startswith("sherpa-onnx==") for line in lines)
    assert any(line.startswith("onnxruntime==") for line in lines)
    blob = "\n".join(lines)
    assert "torch" not in blob
    assert "funasr" not in blob
    assert "transformers" not in blob


def test_ui_requirements_skip_webengine():
    requirements = _requirement_lines()
    assert "pyqt6>=6.5.0" not in requirements
    assert any(r.startswith("pyside6-essentials") for r in requirements)
    ui = Path("requirements-ui.txt").read_text(encoding="utf-8").lower()
    assert "pyside6-fluent-widgets" in ui
    assert "[full]" not in ui
