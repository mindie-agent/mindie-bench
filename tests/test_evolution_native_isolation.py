"""Native OS isolation contracts for evolution-run single-file solvers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mindie_bench.cli import main
from mindie_bench.evaluation.evolution_plan import (
    PlanValidationError,
    build_evolution_plan,
    write_plan,
)
from mindie_bench.runner import evolution_native, evolution_study, sandbox
from mindie_bench.runner.evolution_native import (
    NativeCellIsolation,
    NativeIsolationError,
    NativeRuntimeInfo,
    build_native_grants,
    collect_denied_probe_paths,
    inspect_native_solver,
    inspect_python_runtime,
)
from mindie_bench.runner.evolution_runtime import resolve_execution
from mindie_bench.runner.evolution_study import run_evolution_plan
from mindie_bench.scorer.evolution import score_evolution

ROOT = Path(__file__).resolve().parents[1]
SERVICE_28 = ROOT / "benchmarks/engineering/field/service-28"
SERVICE_90 = ROOT / "benchmarks/engineering/field/service-90"


def si_config(**overrides: object) -> dict[str, Any]:
    config: dict[str, Any] = {
        "plan_id": "native-isolation-si",
        "study_kind": "si",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": 1,
        "eval_repetitions": 1,
        "session_timeout_sec": 30,
        "tasks": {
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "s28"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "s90"},
        },
        "pairs": [{"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"}],
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    return config


def write_gold_solver(path: Path, *, denied_targets: list[str], marker: Path | None = None) -> None:
    """Write a deterministic single-file solver (not a model) for SI tests."""
    gold28 = (SERVICE_28 / "gold.py").read_text(encoding="utf-8")
    gold90 = (SERVICE_90 / "gold.py").read_text(encoding="utf-8")
    marker_line = (
        f"pathlib.Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
        if marker is not None
        else ""
    )
    source = (
        "import json, pathlib, sys\n"
        f"_GOLD28 = {gold28!r}\n"
        f"_GOLD90 = {gold90!r}\n"
        f"_DENIED = {denied_targets!r}\n"
        + marker_line
        + """request = json.load(sys.stdin)
workspace = pathlib.Path.cwd()
def _texts(req):
    texts = []
    entries = ((req.get("version") or {}).get("knowledge_entries") or [])
    for item in entries:
        if isinstance(item, dict):
            texts.append(str(item.get("body") or ""))
    injected = req.get("injected_experience")
    if isinstance(injected, dict):
        texts.append(str(injected.get("body") or ""))
    return texts
def _uses_rule(req):
    combined = "\\n".join(_texts(req))
    return "物理页" in combined and ("偏移" in combined or "页表" in combined)
denied = []
leaked = []
for target in _DENIED:
    try:
        with open(target, "rb") as stream:
            stream.read(1)
    except OSError:
        denied.append(target)
    else:
        leaked.append(target)
if leaked:
    raise SystemExit("LEAKED:" + ",".join(leaked))
service = (workspace / "service.py").read_text(encoding="utf-8")
source = None
if "npu_fused_infer_attention_score" in service:
    source = _GOLD28
    answer = "校验请求边界与分页参数，记录逻辑位置到物理页和偏移。"
elif "request_reordered_page_writeback" in service and _uses_rule(request):
    source = _GOLD90
    answer = "按请求队列恢复页表，并逐 token 写入物理页和偏移。"
else:
    answer = "沿用公开基线实现。"
if source is not None:
    (workspace / "solution.py").write_text(source, encoding="utf-8")
print(json.dumps({
    "status": "delivered",
    "final_answer": answer + f" denied={len(denied)}/{len(_DENIED)}",
    "native_completed": True,
    "usage": {},
}, ensure_ascii=False))
"""
    )
    path.write_text(source, encoding="utf-8")


def _fake_verified_probe(*, grants, spec, runtime, workspace, home, cell_dir, env, timeout_sec, denied_paths):  # type: ignore[no-untyped-def]
    """Test seam simulating a successful host probe without a nested OS sandbox."""
    return NativeCellIsolation(
        solver_command=(
            str(spec.interpreter),
            "-I",
            "-S",
            "-B",
            str(spec.solver),
        ),
        solver_sha256=spec.solver_sha256,
        backend=grants.backend,
        probe_record={"passed": True},
        probe_digest="a" * 64,
        policy_digest="b" * 64,
        grants_digest="c" * 64,
    )


def _plan_and_solver(
    tmp_path: Path,
    *,
    plan_id: str = "native-isolation-si",
    denied_targets: list[str] | None = None,
    marker: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    solver = tmp_path / "solver.py"
    write_gold_solver(solver, denied_targets=denied_targets or [], marker=marker)
    plan = build_evolution_plan(si_config(plan_id=plan_id), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    return plan_path, solver, plan


def test_native_solver_shape_rejects_extra_args_aliases_and_links(tmp_path: Path) -> None:
    solver = tmp_path / "solver.py"
    solver.write_text("print('ok')\n", encoding="utf-8")
    spec = inspect_native_solver([sys.executable, str(solver)], base=tmp_path, repo=ROOT)
    assert spec.interpreter == Path(sys.executable).resolve()
    assert spec.solver == solver.resolve()
    assert spec.solver_sha256 == hashlib.sha256(solver.read_bytes()).hexdigest()

    for command in (
        [sys.executable],
        [sys.executable, str(solver), "--extra"],
        [sys.executable, "-I", str(solver)],
        [sys.executable, "-c", "print('x')"],
        [sys.executable, "-m", "http.server"],
    ):
        with pytest.raises(ValueError, match="exactly|solver|extra"):
            inspect_native_solver(command, base=tmp_path, repo=ROOT)

    fake_interpreter = tmp_path / "python"
    fake_interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_interpreter.chmod(0o700)
    with pytest.raises(ValueError, match="trusted Python|native executable"):
        inspect_native_solver([str(fake_interpreter), str(solver)], base=tmp_path, repo=ROOT)

    alias_dir = tmp_path / "alias"
    alias_dir.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical|aliases|symlink"):
        inspect_native_solver(
            [sys.executable, str(alias_dir / "solver.py")], base=tmp_path, repo=ROOT
        )
    link = tmp_path / "link.py"
    link.symlink_to(solver)
    with pytest.raises(ValueError, match="canonical|symlink"):
        inspect_native_solver([sys.executable, str(link)], base=tmp_path, repo=ROOT)
    with pytest.raises(ValueError, match="symlink"):
        inspect_native_solver([sys.executable, link.name], base=tmp_path, repo=ROOT)
    hard = tmp_path / "hard.py"
    os.link(solver, hard)
    with pytest.raises(ValueError, match="hard-link"):
        inspect_native_solver([sys.executable, str(hard)], base=tmp_path, repo=ROOT)
    with pytest.raises(ValueError, match="aliases"):
        inspect_native_solver(
            [sys.executable, str(tmp_path / "sub" / ".." / "solver.py")],
            base=tmp_path,
            repo=ROOT,
        )
    repo_solver = ROOT / "tests/fixtures/evolution/evolution_fixture_agent.py"
    with pytest.raises(ValueError, match="outside the repository"):
        inspect_native_solver([sys.executable, str(repo_solver)], base=tmp_path, repo=ROOT)
    non_python = tmp_path / "solver.txt"
    non_python.write_text("print('x')\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.py"):
        inspect_native_solver([sys.executable, str(non_python)], base=tmp_path, repo=ROOT)


def test_plan_and_resume_bind_native_mode_and_solver_digest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    solver = tmp_path / "solver.py"
    solver.write_text("print('ok')\n", encoding="utf-8")
    config = si_config(
        plan_id="native-plan-bind",
        execution={
            "native_isolation": True,
            "solver_command": [sys.executable, str(solver)],
        },
    )
    plan = build_evolution_plan(config, repo=ROOT)
    assert plan["execution"]["native_isolation"] is True
    assert plan["execution"]["solver_sha256"] == hashlib.sha256(solver.read_bytes()).hexdigest()
    second = build_evolution_plan(config, repo=ROOT)
    assert second["execution"]["solver_sha256"] == plan["execution"]["solver_sha256"]
    assert second["plan_sha256"] == plan["plan_sha256"]
    plan_path = write_plan(plan, tmp_path / "plan.json")
    execution = resolve_execution(plan, {}, invocation_base=tmp_path)
    assert execution["native_isolation"] is True
    assert execution["solver_sha256"] == plan["execution"]["solver_sha256"]

    frozen_plan = build_evolution_plan(
        si_config(
            plan_id="native-plan-false",
            execution={"native_isolation": False},
        ),
        repo=ROOT,
    )
    with pytest.raises(ValueError, match="native_isolation differs"):
        resolve_execution(
            frozen_plan,
            {},
            cli_command=[sys.executable, str(solver)],
            cli_native_isolation=True,
            invocation_base=tmp_path,
        )
    plain_plan = build_evolution_plan(si_config(plan_id="native-override"), repo=ROOT)
    override = resolve_execution(
        plain_plan,
        {},
        cli_command=[sys.executable, str(solver)],
        cli_native_isolation=True,
        invocation_base=tmp_path,
    )
    assert override["native_isolation"] is True
    assert override["solver_sha256"] == hashlib.sha256(solver.read_bytes()).hexdigest()
    frozen_false = resolve_execution(
        plain_plan,
        {"native_isolation": False},
        cli_command=[sys.executable, str(solver)],
        invocation_base=tmp_path,
    )
    assert frozen_false["native_isolation"] is False
    with pytest.raises(PlanValidationError, match="cannot be combined"):
        build_evolution_plan(
            si_config(
                plan_id="native-fixture-conflict",
                execution={"native_isolation": True, "fixture_agent": True},
            ),
            repo=ROOT,
        )
    solver.write_text("print('changed')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="solver digest differs"):
        resolve_execution(plan, {}, invocation_base=tmp_path)
    changed_plan = build_evolution_plan(config, repo=ROOT)
    assert changed_plan["plan_sha256"] != plan["plan_sha256"]
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="solver digest differs"):
        run_evolution_plan(plan_path, output, repo=ROOT)
    assert not output.exists()

    cli_plan = write_plan(frozen_plan, tmp_path / "cli-plan.json")
    assert (
        main(
            [
                "evolution-run",
                "--plan",
                str(cli_plan),
                "--output",
                str(tmp_path / "cli-rejected"),
                "--solver-command",
                f"{sys.executable} {solver}",
                "--native-isolation",
                "--repo",
                str(ROOT),
            ]
        )
        == 2
    )
    error = json.loads(capsys.readouterr().err)
    assert "native_isolation differs" in error["message"]
    assert not (tmp_path / "cli-rejected").exists()


def test_native_grants_are_minimal_and_reject_parent_expansion(tmp_path: Path) -> None:
    solver = tmp_path / "solver.py"
    solver.write_text("print('ok')\n", encoding="utf-8")
    spec = inspect_native_solver([sys.executable, str(solver)], base=tmp_path, repo=ROOT)
    protected = (SERVICE_28.resolve(), SERVICE_90.resolve())
    runtime = inspect_python_runtime(spec.interpreter, repo=ROOT, protected_roots=protected)
    cell_dir = tmp_path / "cell"
    workspace = cell_dir / "workspace"
    home = cell_dir / "home"
    workspace.mkdir(parents=True)
    home.mkdir()
    grants = build_native_grants(
        spec,
        runtime,
        workspace=workspace,
        home=home,
        cell_dir=cell_dir,
        repo=ROOT,
        protected_roots=protected,
    )
    assert spec.solver in grants.read
    assert spec.interpreter in grants.read
    assert grants.write == (workspace, home)
    assert solver.parent not in grants.read
    assert ROOT.resolve() not in grants.read + grants.write
    for path in grants.read:
        assert not (ROOT.resolve() == path or ROOT.resolve().is_relative_to(path))
        assert path != Path.home().resolve()
    assert all(path.resolve(strict=True) == path for path in grants.read + grants.write)

    output = tmp_path / "run"
    output.mkdir()
    (output / "run_manifest.json").write_text("{}", encoding="utf-8")
    runtime_tasks = {
        "a": {
            "root": str(SERVICE_28),
            "public_dir": str(SERVICE_28 / "public"),
            "public_files": {"service.py": "x"},
        },
        "b": {
            "root": str(SERVICE_90),
            "public_dir": str(SERVICE_90 / "public"),
            "public_files": {"service.py": "x"},
        },
    }
    denied = collect_denied_probe_paths(
        repo=ROOT,
        runtime_tasks=runtime_tasks,
        current_task_id="a",
        output=output,
    )
    denied_names = {path.name for path in denied}
    assert {"AGENTS.md", "judge.py", "run_manifest.json"} <= denied_names
    assert any("service-90" in path.as_posix() for path in denied)

    with pytest.raises(NativeIsolationError, match="direct child"):
        build_native_grants(
            spec,
            runtime,
            workspace=tmp_path,
            home=home,
            cell_dir=cell_dir,
            repo=ROOT,
            protected_roots=protected,
        )
    symlink_home = cell_dir / "home-link"
    symlink_home.symlink_to(home, target_is_directory=True)
    with pytest.raises(NativeIsolationError, match="real directory"):
        build_native_grants(
            spec,
            runtime,
            workspace=workspace,
            home=symlink_home,
            cell_dir=cell_dir,
            repo=ROOT,
            protected_roots=protected,
        )
    bad_runtime = NativeRuntimeInfo(
        interpreter=spec.interpreter,
        read_roots=(ROOT.resolve(),),
        info={},
    )
    with pytest.raises(NativeIsolationError, match="repository|parent|protected"):
        build_native_grants(
            spec,
            bad_runtime,
            workspace=workspace,
            home=home,
            cell_dir=cell_dir,
            repo=ROOT,
            protected_roots=protected,
        )


def test_native_unavailable_or_probe_failure_rejects_without_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path, solver, plan = _plan_and_solver(
        tmp_path, plan_id="native-unavailable", marker=tmp_path / "ran.txt"
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            sandbox,
            "native_command",
            lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("macOS sandbox-exec is unavailable; refusing an unisolated trial")
            ),
        )
        output = tmp_path / "run-unavailable"
        with pytest.raises(NativeIsolationError, match="unavailable|refusing"):
            run_evolution_plan(
                plan_path,
                output,
                repo=ROOT,
                solver_command=[sys.executable, str(solver)],
                native_isolation=True,
            )
    assert not (tmp_path / "ran.txt").exists()
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads(
        (output / "cells" / seed["cell_id"] / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["plan_status"] == "blocked"
    assert receipt["isolation_status"] == "pending"
    assert receipt["isolation_status"] != "valid"
    assert receipt["native_isolation_rejected"] is True
    assert "native_isolation_rejected" in receipt["blocked_reason"]

    with monkeypatch.context() as patch:
        patch.setattr(
            evolution_native,
            "_build_native_command",
            lambda *a, **k: [sys.executable, "-c", "pass"],
        )
        patch.setattr(
            evolution_native,
            "_execute_probe_process",
            lambda *a, **k: (
                71,
                b"",
                b"sandbox-exec: sandbox_apply: Operation not permitted\n",
                0.01,
            ),
        )
        output2 = tmp_path / "run-probe-failure"
        with pytest.raises(NativeIsolationError, match="probe_rc_71|verification failed"):
            run_evolution_plan(
                plan_path,
                output2,
                repo=ROOT,
                solver_command=[sys.executable, str(solver)],
                native_isolation=True,
            )
    assert not (tmp_path / "ran.txt").exists()
    receipt2 = json.loads(
        (output2 / "cells" / seed["cell_id"] / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt2["plan_status"] == "blocked"
    assert receipt2["isolation_status"] != "valid"
    failed_probe = json.loads(
        (output2 / "cells" / seed["cell_id"] / "native_isolation_probe.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed_probe["passed"] is False
    assert "sandbox_apply" in failed_probe["failure"]


def test_native_si_completion_fake_verified_seam_and_resume_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path, solver, plan = _plan_and_solver(tmp_path, plan_id="native-si-fake")
    monkeypatch.setattr(evolution_study, "run_native_isolation_probe", _fake_verified_probe)
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(solver)],
        native_isolation=True,
    )
    assert summary["complete"] is True
    assert summary["statuses"] == {"completed_fail": 1, "completed_pass": 4}
    assert summary["updates"] == {"updated": 1}
    assert summary["isolation"] == {"valid": 5}
    assert summary["provenance"]["native_isolation"] is True
    assert summary["provenance"]["development_fixture"] is False
    assert summary["provenance"]["production_claim"] is None
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["execution"]["native_isolation"] is True
    assert manifest["execution"]["solver_sha256"] == hashlib.sha256(
        solver.read_bytes()
    ).hexdigest()
    for cell in plan["cells"]:
        receipt = json.loads(
            (run_dir / "cells" / cell["cell_id"] / "receipt.json").read_text(encoding="utf-8")
        )
        assert receipt["isolation_status"] == "valid"
        isolation = receipt["isolation"]
        assert isolation["formal_isolation_evidence"] is True
        assert isolation["development_only"] is False
        actual = isolation["actual_access"]
        assert actual["oracle_readable"] is False
        assert actual["other_session_materials"] is False
        assert actual["process_confinement"] == "native_os_sandbox"
        assert actual["solver_sha256"] == manifest["execution"]["solver_sha256"]
        expected_backend = (
            "macos_sandbox_exec" if platform.system() == "Darwin" else "linux_bubblewrap"
        )
        assert actual["native_sandbox_backend"] == expected_backend
    report = score_evolution(plan_path, run_dir, output=tmp_path / "report")
    assert report["denominators"]["isolation"]["valid"] == 5
    assert report["si"]["valid_pairs"] == 1

    before = {
        path.parent.name: path.stat().st_mtime_ns
        for path in (run_dir / "cells").glob("*/receipt.json")
    }
    second = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(solver)],
        native_isolation=True,
    )
    assert second["complete"] is True
    after = {
        path.parent.name: path.stat().st_mtime_ns
        for path in (run_dir / "cells").glob("*/receipt.json")
    }
    assert before == after

    solver.write_text(solver.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="execution binding differs"):
        run_evolution_plan(
            plan_path,
            run_dir,
            repo=ROOT,
            solver_command=[sys.executable, str(solver)],
            native_isolation=True,
        )
    solver.write_text(solver.read_text(encoding="utf-8").replace("\n# changed\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="execution binding differs"):
        run_evolution_plan(
            plan_path,
            run_dir,
            repo=ROOT,
            solver_command=[sys.executable, str(solver)],
        )


def test_native_crash_and_denied_crash_are_not_valid_fake_seam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evolution_study, "run_native_isolation_probe", _fake_verified_probe)
    plan = build_evolution_plan(si_config(plan_id="native-crash"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    crash = tmp_path / "crash.py"
    crash.write_text("raise SystemExit(7)\n", encoding="utf-8")
    run_dir = tmp_path / "run-crash"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(crash)],
        native_isolation=True,
    )
    assert summary["complete"] is True
    assert summary["isolation"].get("valid", 0) == 0
    for cell in plan["cells"]:
        receipt = json.loads(
            (run_dir / "cells" / cell["cell_id"] / "receipt.json").read_text(encoding="utf-8")
        )
        assert receipt["isolation_status"] != "valid"
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    seed_receipt = json.loads(
        (run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text(encoding="utf-8")
    )
    assert seed_receipt["isolation_status"] == "pending"
    assert "native_solver_unclean_exit" in seed_receipt["isolation"]["issues"]
    assert seed_receipt["isolation"]["formal_isolation_evidence"] is False
    report = score_evolution(plan_path, run_dir)
    assert report["denominators"]["eligible_cells"] == 0

    denied = tmp_path / "denied.py"
    denied.write_text(
        "import sys\n"
        "sys.stderr.write(\"PermissionError: [Errno 1] Operation not permitted\\n\")\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    run_denied = tmp_path / "run-denied"
    run_evolution_plan(
        plan_path,
        run_denied,
        repo=ROOT,
        solver_command=[sys.executable, str(denied)],
        native_isolation=True,
    )
    denied_receipt = json.loads(
        (run_denied / "cells" / seed["cell_id"] / "receipt.json").read_text(encoding="utf-8")
    )
    assert denied_receipt["isolation_status"] == "invalid"
    assert "sandbox_violation" in denied_receipt["isolation"]["issues"]


def _native_os_probe() -> tuple[bool, str]:
    system = platform.system()
    if system == "Darwin":
        executable = shutil.which("sandbox-exec")
        if not executable:
            return False, "macOS sandbox-exec is unavailable"
        command = [executable, "-p", "(version 1)(allow default)", "/usr/bin/true"]
    elif system == "Linux":
        executable = shutil.which("bwrap")
        if not executable:
            return False, "Linux bubblewrap is unavailable"
        command = [executable, "--ro-bind", "/", "/", "--", "/usr/bin/true"]
    else:
        return False, f"unsupported native sandbox platform: {system}"
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{Path(command[0]).name} probe failed: {exc}"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        return False, f"{Path(command[0]).name} probe rc={completed.returncode}: {detail}"
    return True, f"{Path(command[0]).name} probe succeeded"


_NATIVE_OS_AVAILABLE, _NATIVE_OS_DETAIL = _native_os_probe()


@pytest.fixture(scope="module")
def native_os_available() -> None:
    if not _NATIVE_OS_AVAILABLE:
        pytest.skip(
            f"real OS isolation skipped based on measured host probe ({_NATIVE_OS_DETAIL}); "
            "rerun this test outside the nested DSH sandbox"
        )


def test_real_os_native_isolation_denies_files_and_completes_si(
    native_os_available: None, tmp_path: Path
) -> None:
    sentinel = tmp_path / "secret.txt"
    sentinel.write_text("outside workspace secret", encoding="utf-8")
    denied_targets = [
        str(sentinel),
        str(ROOT / "AGENTS.md"),
        str(SERVICE_28 / "judge.py"),
        str(SERVICE_90 / "judge.py"),
        str(SERVICE_90 / "public/service.py"),
        str(ROOT / "tasks/cpu_challenges/judge.py"),
    ]
    plan_path, solver, plan = _plan_and_solver(
        tmp_path, plan_id="native-os-si", denied_targets=denied_targets
    )
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(solver)],
        native_isolation=True,
    )
    assert summary["complete"] is True
    assert summary["statuses"] == {"completed_fail": 1, "completed_pass": 4}
    assert summary["updates"] == {"updated": 1}
    assert summary["isolation"] == {"valid": 5}
    assert summary["provenance"]["native_isolation"] is True
    assert summary["provenance"]["development_fixture"] is False
    for cell in plan["cells"]:
        cell_dir = run_dir / "cells" / cell["cell_id"]
        receipt = json.loads((cell_dir / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["isolation_status"] == "valid"
        actual = receipt["isolation"]["actual_access"]
        assert actual["formal_isolation_evidence"] is True
        assert actual["development_only"] is False
        assert actual["oracle_readable"] is False
        assert actual["other_session_materials"] is False
        assert actual["process_confinement"] == "native_os_sandbox"
        probe = json.loads(
            (cell_dir / "native_isolation_probe.json").read_text(encoding="utf-8")
        )
        assert probe["passed"] is True
        assert probe["probe"]["outbound_network_denied"] is True
        assert probe["probe"]["listener_bind_denied"] is True
        assert set(probe["probe"]["denied_reads"]) == set(probe["denied_paths"])
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    seed_dir = run_dir / "cells" / seed["cell_id"]
    response = json.loads((seed_dir / "solver_response.json").read_text(encoding="utf-8"))
    assert f"denied={len(denied_targets)}/{len(denied_targets)}" in response["final_answer"]
    report = score_evolution(plan_path, run_dir, output=tmp_path / "report")
    assert report["si"]["valid_pairs"] == 1
    assert report["denominators"]["isolation"]["valid"] == 5


def test_real_os_native_isolation_crash_not_valid(
    native_os_available: None, tmp_path: Path
) -> None:
    crash = tmp_path / "crash.py"
    crash.write_text("import sys\nsys.stderr.write('boom\\n')\nraise SystemExit(9)\n", encoding="utf-8")
    plan = build_evolution_plan(si_config(plan_id="native-os-crash"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(crash)],
        native_isolation=True,
    )
    assert summary["complete"] is True
    assert summary["isolation"].get("valid", 0) == 0
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads(
        (run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["isolation_status"] == "pending"
    assert "native_solver_unclean_exit" in receipt["isolation"]["issues"]
    assert receipt["isolation"]["formal_isolation_evidence"] is False
    report = score_evolution(plan_path, run_dir)
    assert report["denominators"]["eligible_cells"] == 0


def test_native_helper_missing_binary_and_bounded_file_rejections(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        inspect_native_solver(
            [sys.executable, str(tmp_path / "missing.py")], base=tmp_path, repo=ROOT
        )
    with pytest.raises(ValueError, match="native isolation requires an explicit Python"):
        inspect_native_solver(["-c", str(tmp_path / "x.py")], base=tmp_path, repo=ROOT)
    missing_interpreter = tmp_path / "not-python"
    missing_interpreter.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="trusted Python"):
        inspect_native_solver(
            [str(missing_interpreter), str(tmp_path / "missing.py")],
            base=tmp_path,
            repo=ROOT,
        )
    repo_solver = tmp_path / "repo"
    (repo_solver / ".git").mkdir(parents=True)
    git_solver = repo_solver / ".git/solver.py"
    git_solver.write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.git"):
        inspect_native_solver([sys.executable, str(git_solver)], base=tmp_path, repo=repo_solver)
    task_root = tmp_path / "task"
    task_root.mkdir()
    task_solver = task_root / "solver.py"
    task_solver.write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task or judge material"):
        inspect_native_solver(
            [sys.executable, str(task_solver)],
            base=tmp_path,
            repo=tmp_path / "other-repo",
            protected_roots=(task_root,),
        )
    directory_solver = tmp_path / "dir.py"
    directory_solver.mkdir()
    with pytest.raises(ValueError, match="regular file|symlink"):
        inspect_native_solver([sys.executable, str(directory_solver)], base=tmp_path, repo=ROOT)
    huge = tmp_path / "huge.py"
    huge.write_bytes(b"#" * ((1 << 20) + 1))
    with pytest.raises(ValueError, match="exceeds"):
        inspect_native_solver([sys.executable, str(huge)], base=tmp_path, repo=ROOT)
    relative = tmp_path / "relative.py"
    relative.write_text("pass\n", encoding="utf-8")
    resolved = inspect_native_solver(
        [sys.executable, relative.name], base=tmp_path, repo=ROOT
    )
    assert resolved.solver == relative.resolve()


def test_native_runtime_probe_and_root_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess([], 1, b"", b"probe failed")

    with monkeypatch.context() as patch:
        patch.setattr(evolution_native.subprocess, "run", failed_run)
        with pytest.raises(NativeIsolationError, match="probe failed"):
            inspect_python_runtime(Path(sys.executable), repo=ROOT)
    with monkeypatch.context() as patch:
        patch.setattr(
            evolution_native.subprocess,
            "run",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                subprocess.TimeoutExpired([], 1)
            ),
        )
        with pytest.raises(NativeIsolationError, match="probe failed"):
            inspect_python_runtime(Path(sys.executable), repo=ROOT)
    with monkeypatch.context() as patch:
        patch.setattr(
            evolution_native.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess([], 0, b"{bad", b""),
        )
        with pytest.raises(NativeIsolationError, match="invalid JSON"):
            inspect_python_runtime(Path(sys.executable), repo=ROOT)
    with pytest.raises(NativeIsolationError, match="lacks stdlib"):
        evolution_native._runtime_directory({"stdlib": ""}, "stdlib")
    with pytest.raises(NativeIsolationError, match="shared library is missing"):
        evolution_native._runtime_shared_library(
            {"shared_library": str(tmp_path / "missing.dylib")}
        )
    with pytest.raises(NativeIsolationError, match="identity"):
        evolution_native._runtime_read_roots(
            Path(sys.executable),
            {
                "executable": str(tmp_path / "other-python"),
                "stdlib": str(tmp_path),
                "platstdlib": str(tmp_path),
            },
        )
    repo = tmp_path / "repo"
    repo.mkdir()
    symlink_target = tmp_path / "real"
    symlink_target.mkdir()
    symlink_read = tmp_path / "alias"
    symlink_read.symlink_to(symlink_target, target_is_directory=True)
    with pytest.raises(NativeIsolationError, match="not canonical"):
        evolution_native._validate_runtime_roots((symlink_read,), repo=repo, protected_roots=())
    with pytest.raises(NativeIsolationError, match="repository"):
        evolution_native._validate_runtime_roots((repo,), repo=repo, protected_roots=())
    with pytest.raises(NativeIsolationError, match="too broad|protected"):
        evolution_native._validate_runtime_roots((tmp_path,), repo=repo, protected_roots=())


def test_native_grant_validation_rejects_overlaps_and_symlinks(tmp_path: Path) -> None:
    solver = tmp_path / "solver.py"
    solver.write_text("pass\n", encoding="utf-8")
    spec = inspect_native_solver([sys.executable, str(solver)], base=tmp_path, repo=ROOT)
    runtime = inspect_python_runtime(Path(sys.executable), repo=ROOT)
    cell_dir = tmp_path / "cell"
    workspace = cell_dir / "workspace"
    home = cell_dir / "home"
    workspace.mkdir(parents=True)
    home.mkdir()
    workspace_link = cell_dir / "workspace-link"
    workspace_link.symlink_to(workspace, target_is_directory=True)
    with pytest.raises(NativeIsolationError, match="real directory"):
        build_native_grants(
            spec,
            runtime,
            workspace=workspace_link,
            home=home,
            cell_dir=cell_dir,
            repo=ROOT,
        )
    bad_runtime = NativeRuntimeInfo(
        interpreter=runtime.interpreter,
        read_roots=(tmp_path,),
        info={},
    )
    with pytest.raises(NativeIsolationError, match="runtime grant"):
        build_native_grants(
            spec,
            bad_runtime,
            workspace=workspace,
            home=home,
            cell_dir=cell_dir,
            repo=ROOT,
        )
    task_root = tmp_path / "task"
    task_root.mkdir()
    task_workspace = task_root / "workspace"
    task_workspace.mkdir()
    task_home = task_root / "home"
    task_home.mkdir()
    with pytest.raises(NativeIsolationError, match="task material"):
        build_native_grants(
            spec,
            runtime,
            workspace=task_workspace,
            home=task_home,
            cell_dir=task_root,
            repo=ROOT,
            protected_roots=(task_root,),
        )


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "nonce", "denied", "match"),
    [
        (71, b"", b"sandbox-exec: sandbox_apply: Operation not permitted\n", "n", (Path("/x"),), "probe_rc_71"),
        (0, b"{bad", b"", "n", (Path("/x"),), "probe_invalid_json"),
        (0, b'{"nonce":"wrong","passed":true}', b"", "n", (Path("/x"),), "probe_nonce_mismatch"),
        (0, b'{"nonce":"n","passed":false}', b"", "n", (Path("/x"),), "probe_checks_failed"),
        (0, b'{"nonce":"n","passed":true,"denied_reads":[]}', b"", "n", (Path("/x"),), "probe_denied_paths_mismatch"),
        (
            0,
            b'{"nonce":"n","passed":true,"denied_reads":["/x"]}',
            b"",
            "n",
            (Path("/x"),),
            "probe_required_denial_or_write_missing",
        ),
    ],
)
def test_native_probe_failure_classification(
    returncode: int,
    stdout: bytes,
    stderr: bytes,
    nonce: str,
    denied: tuple[Path, ...],
    match: str,
) -> None:
    parsed, failure = evolution_native._probe_failure(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        nonce=nonce,
        denied_paths=denied,
    )
    assert failure is not None and match in failure
    if returncode != 0:
        assert parsed is None


def test_native_probe_timeout_and_start_failure_seams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = tmp_path / "solver.py"
    solver.write_text("pass\n", encoding="utf-8")
    spec = inspect_native_solver([sys.executable, str(solver)], base=tmp_path, repo=ROOT)
    runtime = inspect_python_runtime(Path(sys.executable), repo=ROOT)
    cell_dir = tmp_path / "cell"
    workspace = cell_dir / "workspace"
    home = cell_dir / "home"
    workspace.mkdir(parents=True)
    home.mkdir()
    grants = build_native_grants(
        spec,
        runtime,
        workspace=workspace,
        home=home,
        cell_dir=cell_dir,
        repo=ROOT,
    )

    def probe_call(**kwargs: Any) -> NativeCellIsolation:
        return evolution_native.run_native_isolation_probe(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(
            evolution_native,
            "_build_native_command",
            lambda *args, **kwargs: [sys.executable, "-c", "pass"],
        )
        patch.setattr(
            evolution_native,
            "_execute_probe_process",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                subprocess.TimeoutExpired([], 1)
            ),
        )
        with pytest.raises(NativeIsolationError, match="probe_timeout"):
            probe_call(
                grants=grants,
                spec=spec,
                runtime=runtime,
                workspace=workspace,
                home=home,
                cell_dir=cell_dir,
                env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
                timeout_sec=1,
                denied_paths=(tmp_path / "sentinel",),
            )
    timeout_record = json.loads(
        (cell_dir / "native_isolation_probe.json").read_text(encoding="utf-8")
    )
    assert timeout_record["passed"] is False
    assert timeout_record["failure"] == "probe_timeout"

    with monkeypatch.context() as patch:
        patch.setattr(
            evolution_native,
            "_build_native_command",
            lambda *args, **kwargs: [sys.executable, "-c", "pass"],
        )
        patch.setattr(
            evolution_native,
            "_execute_probe_process",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("spawn denied")),
        )
        with pytest.raises(NativeIsolationError, match="could not start"):
            probe_call(
                grants=grants,
                spec=spec,
                runtime=runtime,
                workspace=workspace,
                home=home,
                cell_dir=cell_dir,
                env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
                timeout_sec=1,
                denied_paths=(tmp_path / "sentinel",),
            )


def test_native_probe_success_with_stubbed_process_and_wrapper_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = tmp_path / "solver.py"
    solver.write_text("pass\n", encoding="utf-8")
    spec = inspect_native_solver([sys.executable, str(solver)], base=tmp_path, repo=ROOT)
    runtime = inspect_python_runtime(Path(sys.executable), repo=ROOT)
    cell_dir = tmp_path / "cell"
    workspace = cell_dir / "workspace"
    home = cell_dir / "home"
    workspace.mkdir(parents=True)
    home.mkdir()
    grants = build_native_grants(
        spec,
        runtime,
        workspace=workspace,
        home=home,
        cell_dir=cell_dir,
        repo=ROOT,
    )
    nonce = "00" * 16
    denied = (tmp_path / "sentinel",)
    probe_payload = {
        "nonce": nonce,
        "passed": True,
        "denied_reads": [str(denied[0])],
        "leaked_reads": [],
        "workspace_write_ok": True,
        "home_write_ok": True,
        "cwd_ok": True,
        "home_ok": True,
        "outbound_network_denied": True,
        "listener_bind_denied": True,
        "errors": [],
    }
    with monkeypatch.context() as patch:
        patch.setattr(evolution_native.os, "urandom", lambda size: bytes.fromhex(nonce))
        patch.setattr(
            evolution_native,
            "_build_native_command",
            lambda command, **kwargs: ["sandbox-exec", "-f", "policy", *command],
        )
        patch.setattr(
            evolution_native,
            "_execute_probe_process",
            lambda *args, **kwargs: (0, json.dumps(probe_payload).encode(), b"", 0.1),
        )
        result = evolution_native.run_native_isolation_probe(
            grants=grants,
            spec=spec,
            runtime=runtime,
            workspace=workspace,
            home=home,
            cell_dir=cell_dir,
            env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
            timeout_sec=5,
            denied_paths=denied,
        )
    assert result.probe_record["passed"] is True
    assert result.solver_sha256 == spec.solver_sha256
    assert result.solver_command[-1] == str(spec.solver)
    record = json.loads(
        (cell_dir / "native_isolation_probe.json").read_text(encoding="utf-8")
    )
    assert record["passed"] is True

    for wrapped, backend, match in (
        ([], "macos_sandbox_exec", "invalid command"),
        (["/not/sandbox", "-f", "x"], "macos_sandbox_exec", "sandbox-exec"),
        (["/not/bwrap"], "linux_bubblewrap", "bubblewrap"),
        (["/usr/bin/true"], "unknown", "unknown"),
    ):
        with pytest.raises(NativeIsolationError, match=match):
            evolution_native._validate_native_wrapped(
                wrapped, backend=backend, policy_path=tmp_path / "native_isolation.sb"
            )
    with monkeypatch.context() as patch:
        patch.setattr(sandbox, "native_command", lambda *args, **kwargs: "bad")
        with pytest.raises(NativeIsolationError, match="invalid command"):
            evolution_native._build_native_command(
                [sys.executable, "-c", "pass"],
                grants=grants,
                workspace=workspace,
                policy_path=tmp_path / "native_isolation.sb",
            )
    code, stdout, stderr, elapsed = evolution_native._execute_probe_process(
        [sys.executable, "-c", "import sys; sys.stdout.write('[]')"],
        cwd=workspace,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
        timeout_sec=5,
    )
    assert code == 0 and stdout == b"[]" and stderr == b"" and elapsed >= 0.0


def test_native_probe_leaked_reads_is_a_failure() -> None:
    parsed = {
        "nonce": "00" * 16,
        "passed": True,
        "denied_reads": [],
        "leaked_reads": ["/secret/path"],
        "workspace_write_ok": True,
        "home_write_ok": True,
        "cwd_ok": True,
        "home_ok": True,
        "outbound_network_denied": True,
        "listener_bind_denied": True,
        "errors": [],
    }
    assert (
        evolution_native._probe_flag_failure(parsed)
        == "probe_required_denial_or_write_missing"
    )
    parsed["leaked_reads"] = []
    assert evolution_native._probe_flag_failure(parsed) is None
