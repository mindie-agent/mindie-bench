"""Package isolation checks for evolution fixtures and product controllers."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "src/mindie_bench"
FIXTURE_ROOT = ROOT / "tests/fixtures/evolution"
FIXTURE_AGENT = FIXTURE_ROOT / "evolution_fixture_agent.py"
SELECTION_DEMO = FIXTURE_ROOT / "evolution_selection.py"
ANSWER_CONSTANTS = frozenset({"_SERVICE_28", "_SERVICE_90"})


def _package_texts() -> dict[str, str]:
    """Read non-cache production package files as UTF-8 text."""
    texts: dict[str, str] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        texts[path.relative_to(ROOT).as_posix()] = path.read_text(
            encoding="utf-8", errors="ignore"
        )
    return texts


def _fixture_answers(path: Path) -> list[str]:
    """Extract literal development answers from the repository-only fixture."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    answers: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id in ANSWER_CONSTANTS
            for target in node.targets
        ):
            continue
        value = ast.literal_eval(node.value)
        assert isinstance(value, str)
        answers.append(value)
    return answers


def _controller_symbols() -> set[str]:
    """Collect demo controller symbols that must not ship in production."""
    tree = ast.parse(SELECTION_DEMO.read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and not node.name.startswith("_")
    }


def test_production_package_excludes_fixture_answers_and_controller_demo() -> None:
    """The wheel target includes only src/mindie_bench, with no answers/controller."""
    assert not (PACKAGE_ROOT / "runner/evolution_fixture_agent.py").exists()
    assert not (PACKAGE_ROOT / "evaluation/evolution_selection.py").exists()
    assert FIXTURE_AGENT.is_file() and FIXTURE_AGENT.is_relative_to(FIXTURE_ROOT)
    assert SELECTION_DEMO.is_file() and SELECTION_DEMO.is_relative_to(FIXTURE_ROOT)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel_packages = project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert wheel_packages == ["src/mindie_bench"]
    assert not FIXTURE_ROOT.is_relative_to(PACKAGE_ROOT)
    answers = _fixture_answers(FIXTURE_AGENT)
    assert len(answers) == len(ANSWER_CONSTANTS)
    markers = ["_SERVICE_28", "_SERVICE_90", "request_reordered_page_writeback"]
    for answer in answers:
        markers.append(answer)
        markers.append(answer.splitlines()[0].strip().strip('"'))
    controller_symbols = _controller_symbols()
    assert "VersionSelectionController" in controller_symbols
    assert "authorize_branch_dispatch" in controller_symbols
    assert "conditional_deploy" in controller_symbols
    for relative, text in _package_texts().items():
        for marker in markers:
            assert marker not in text, f"fixture answer marker leaked into {relative}"
        for symbol in controller_symbols:
            assert symbol not in text, f"controller demo symbol {symbol} leaked into {relative}"
