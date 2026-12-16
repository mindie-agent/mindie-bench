"""Trusted runtime identity checks for native evolution isolation."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.runner.evolution_native import (
    NativeIsolationError,
    _resolve_interpreter,
    inspect_python_runtime,
)


def _trusted_interpreter() -> Path:
    return Path(sys.executable).resolve(strict=True)


def _alternate_interpreter() -> Path:
    trusted = _trusted_interpreter()
    candidates = [
        Path("/usr/bin/python3"),
        Path("/usr/local/bin/python3"),
        Path("/opt/homebrew/bin/python3"),
    ]
    for name in ("python3.12", "python3.11", "python3.10", "python3"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved == trusted or not os.access(resolved, os.X_OK):
            continue
        if resolved.name.lower().startswith("python"):
            return resolved
    pytest.skip("no alternate real local Python interpreter available")
    raise AssertionError("unreachable")


def test_resolve_interpreter_accepts_running_bench_interpreter(tmp_path: Path) -> None:
    trusted = _trusted_interpreter()
    resolved = _resolve_interpreter(sys.executable, base=tmp_path, repo=tmp_path)
    assert resolved == trusted


def test_resolve_interpreter_accepts_venv_link_to_same_interpreter(tmp_path: Path) -> None:
    trusted = _trusted_interpreter()
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(trusted)
    resolved = _resolve_interpreter(str(link), base=tmp_path, repo=tmp_path)
    assert resolved == trusted


def test_resolve_interpreter_rejects_alternate_interpreter(tmp_path: Path) -> None:
    alternate = _alternate_interpreter()
    with pytest.raises(ValueError, match="must match the running Bench interpreter"):
        _resolve_interpreter(str(alternate), base=tmp_path, repo=tmp_path)


def test_inspect_python_runtime_accepts_running_bench_interpreter(tmp_path: Path) -> None:
    trusted = _trusted_interpreter()
    runtime = inspect_python_runtime(Path(sys.executable), repo=tmp_path)
    assert runtime.interpreter == trusted
    assert runtime.read_roots[0] == trusted
    assert runtime.info["implementation"] == "cpython"


def test_inspect_python_runtime_accepts_venv_link_to_same_interpreter(
    tmp_path: Path,
) -> None:
    trusted = _trusted_interpreter()
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(trusted)
    runtime = inspect_python_runtime(link, repo=tmp_path)
    assert runtime.interpreter == trusted
    assert runtime.read_roots[0] == trusted


def test_inspect_python_runtime_rejects_alternate_interpreter_before_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    alternate = _alternate_interpreter()

    def _unexpected_probe(*args: object, **kwargs: object) -> None:
        raise AssertionError("unauthorized interpreter must be validated before probing")

    monkeypatch.setattr(subprocess, "run", _unexpected_probe)
    with pytest.raises(NativeIsolationError, match="must match the running Bench interpreter"):
        inspect_python_runtime(alternate, repo=tmp_path)
