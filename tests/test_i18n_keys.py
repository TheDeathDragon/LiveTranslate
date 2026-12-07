import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".venv", ".tmp", ".git", ".uv-cache", "__pycache__", "models", "logs", "release"}


def _load(name: str) -> dict:
    data = yaml.safe_load((ROOT / "i18n" / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert all(isinstance(key, str) and isinstance(value, str) for key, value in data.items())
    return data


def _literal_t_keys(tree: ast.AST) -> set[str]:
    found = set()

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "t" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.add(arg.value)
                elif isinstance(arg, ast.JoinedStr) and arg.values and all(
                    isinstance(part, ast.Constant) and isinstance(part.value, str)
                    for part in arg.values
                ):
                    found.add("".join(part.value for part in arg.values))
            self.generic_visit(node)

    Visitor().visit(tree)
    return found


def test_zh_and_en_have_identical_keys():
    zh = _load("zh.yaml")
    en = _load("en.yaml")
    assert set(zh) == set(en)


def test_literal_t_keys_exist_in_catalogs():
    used = set()
    for path in ROOT.rglob("*.py"):
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        used |= _literal_t_keys(tree)
    catalogs = set(_load("en.yaml"))
    assert used <= catalogs
