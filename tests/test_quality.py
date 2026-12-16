"""REV2-2: guardas baratas de calidad de la suite."""
import ast
import pathlib

HERE = pathlib.Path(__file__).parent


def test_no_duplicate_test_names():
    dups = {}
    for f in HERE.rglob("test_*.py"):
        names = [n.name for n in ast.parse(f.read_text(encoding="utf-8")).body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")]
        d = sorted({n for n in names if names.count(n) > 1})
        if d:
            dups[f.name] = d
    assert not dups, f"tests con nombre duplicado (el último oculta al primero): {dups}"
