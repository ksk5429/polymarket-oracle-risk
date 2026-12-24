"""Packaging regressions: what a clean ``pip install`` must provide."""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "polymarket_oracle_risk"


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared_runtime_deps() -> set[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        _normalize(re.split(r"[\[<>=!~; ]", d, maxsplit=1)[0])
        for d in data["project"]["dependencies"]
    }


def _third_party_imports() -> set[str]:
    mods: set[str] = set()
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
    return {m for m in mods if m not in sys.stdlib_module_names and m != "polymarket_oracle_risk"}


def test_every_runtime_import_is_a_declared_dependency() -> None:
    declared = _declared_runtime_deps()
    dist_of = packages_distributions()
    missing = sorted(
        m
        for m in _third_party_imports()
        if not {_normalize(d) for d in dist_of.get(m, [])} & declared
    )
    assert missing == [], f"imported in src/ but not in [project].dependencies: {missing}"


def test_gamma_client_constructs_without_network() -> None:
    from polymarket_oracle_risk.ingest.polymarket import GammaClient

    GammaClient().close()  # http2=True needs the 'h2' package


def test_readme_usage_example_runs() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("## Usage", 1)[1].split("```python", 1)[1].split("```", 1)[0]
    exec(compile(block, "README.md", "exec"), {})
