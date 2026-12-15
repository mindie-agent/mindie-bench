"""Real CPU end-to-end execution, dependency, update and recovery checks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from mindie_bench.evaluation.evolution_exposure import reserve_exposure
from mindie_bench.evaluation.evolution_plan import build_evolution_plan, write_plan
from mindie_bench.runner import evolution_runtime
from mindie_bench.runner.evolution_runtime import resolve_execution
from mindie_bench.runner.evolution_study import run_evolution_plan
from mindie_bench.scorer.evolution import score_evolution

ROOT = Path(__file__).resolve().parents[1]


def si_fixture_config(**overrides: object) -> dict[str, Any]:
    config = {
        "plan_id": "si-cpu-e2e",
        "study_kind": "si",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": 1,
        "eval_repetitions": 1,
        "session_timeout_sec": 60,
        "tasks": {
            "a": {
                "locator": "benchmarks/engineering/field/service-28",
                "source_group": "svc28-dev",
            },
            "b": {
                "locator": "benchmarks/engineering/field/service-90",
                "source_group": "svc90-dev",
            },
        },
        "pairs": [{"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"}],
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    return config


def test_fixture_si_end_to_end_real_cpu_judgement(tmp_path: Path) -> None:
    plan = build_evolution_plan(si_fixture_config(), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert summary["complete"] is True
    assert summary["provenance"]["development_fixture"] is True
    assert summary["provenance"]["production_claim"] is False
    assert summary["provenance"]["label"] == "development_cpu_fixture"
    assert summary["statuses"] == {"completed_fail": 1, "completed_pass": 4}
    assert summary["updates"] == {"updated": 1}
    assert summary["isolation"] == {"valid": 5}
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert run_manifest["provenance"]["development_fixture"] is True
    assert run_manifest["provenance"]["production_claim"] is False
    assert run_manifest["provenance"]["label"] == "development_cpu_fixture"
    # Real independent judges produced the pass/fail outcomes.
    cells = {cell["role"]: cell for cell in plan["cells"]}

    def receipt(role: str) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(
            (run_dir / "cells" / cells[role]["cell_id"] / "receipt.json").read_text()
        )
        return result

    assert receipt("seed_learning")["terminal_status"] == "completed_pass"
    assert receipt("near_baseline")["terminal_status"] == "completed_fail"
    assert receipt("near_candidate")["terminal_status"] == "completed_pass"
    assert receipt("near_baseline")["auxiliary_metrics"]["judge_binding_ok"] is True
    assert receipt("near_candidate")["isolation"]["actual_access"]["process_confinement"] == "python_audit_hook"
    assert receipt("near_candidate")["isolation"]["development_only"] is True
    assert receipt("near_candidate")["isolation"]["formal_isolation_evidence"] is False
    assert receipt("near_candidate")["isolation"]["actual_access"]["evidence_scope"] == "development_only"
    for role in cells:
        assert receipt(role)["provenance"]["production_claim"] is False
        assert receipt(role)["provenance"]["development_fixture"] is True
        assert receipt(role)["provenance"]["label"] == "development_cpu_fixture"
    # Every judge result carries the honest fallback record when nested sandbox is unavailable.
    if receipt("near_candidate")["auxiliary_metrics"].get("judge_isolation_mode") == "python_audit_worker_fallback":
        assert any("judge_isolation_fallback" in warning for warning in summary["warnings"])
    update = json.loads(next((run_dir / "updates").glob("*.json")).read_text())
    assert update["status"] == "updated"
    assert update["source"] == "controlled_injection"
    assert update["readback"]["status"] == "verified"
    assert update["child_manifest_digest"]
    assert (run_dir / "exchange" / "manifest.json").is_file()
    assert len(list((run_dir / "exchange" / "reports").glob("*.json"))) == 5
    report = score_evolution(plan_path, run_dir, output=tmp_path / "report")
    assert report["provenance"]["development_fixture"] is True
    assert report["provenance"]["production_claim"] is False
    assert report["si"]["counts"]["W"] == 1
    assert report["si"]["delta_si"] == 1.0
    assert report["si"]["delta_si_pp"] == 100.0
    assert report["denominators"]["eligible_cells"] == 5
    markdown = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    assert "development_cpu_fixture" in markdown
    assert str(tmp_path) not in markdown


def test_fixture_resolution_is_fixed_to_development_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = build_evolution_plan(si_fixture_config(plan_id="fixture-resolution"), repo=ROOT)
    fake_cwd = tmp_path / "user-checkout"
    fake_script = fake_cwd / "tests/fixtures/evolution/evolution_fixture_agent.py"
    fake_script.parent.mkdir(parents=True)
    fake_script.write_text("raise SystemExit('user fixture must not load')\n", encoding="utf-8")
    monkeypatch.chdir(fake_cwd)
    execution = resolve_execution(plan, {}, cli_fixture=True, invocation_base=fake_cwd)
    assert execution["fixture_agent"] is True
    assert execution["mode"] == "development_cpu_fixture"
    fixture_script = Path(execution["solver_command"][-1])
    expected = (ROOT / "tests/fixtures/evolution/evolution_fixture_agent.py").resolve()
    assert fixture_script == expected
    assert fixture_script.is_file()
    assert not fixture_script.is_relative_to(fake_cwd)
    # Simulate an installed wheel: the fixed checkout path has no fixture and
    # must fail closed even though the user's working directory has a fake one.
    installed = (
        tmp_path / "venv/lib/python3.13/site-packages/mindie_bench/runner/evolution_runtime.py"
    )
    installed.parent.mkdir(parents=True)
    installed.write_text("# installed placeholder\n", encoding="utf-8")
    deceptive_fixture = (
        tmp_path / "venv/lib/python3.13/tests/fixtures/evolution/evolution_fixture_agent.py"
    )
    deceptive_fixture.parent.mkdir(parents=True)
    deceptive_fixture.write_text("raise SystemExit('deceptive fixture')\n", encoding="utf-8")
    monkeypatch.setattr(evolution_runtime, "__file__", str(installed))
    with pytest.raises(ValueError, match="development fixture agent is unavailable"):
        resolve_execution(plan, {}, cli_fixture=True, invocation_base=fake_cwd)
    # Real external solvers remain available without the development fixture.
    solver = tmp_path / "solver.py"
    solver.write_text("pass\n", encoding="utf-8")
    external = resolve_execution(
        plan,
        {},
        cli_command=[sys.executable, str(solver)],
        invocation_base=fake_cwd,
    )
    assert external["fixture_agent"] is False
    assert external["mode"] == "external_solver"
    assert external["solver_command"] == [sys.executable, str(solver)]


def test_seed_failure_blocks_dependents_but_keeps_baseline(tmp_path: Path) -> None:
    solver = tmp_path / "leave_public_solution.py"
    solver.write_text(
        """import json, sys
request = json.load(sys.stdin)
print(json.dumps({"status": "delivered", "final_answer": "no change", "native_completed": True}))
""",
        encoding="utf-8",
    )
    config = si_fixture_config(
        plan_id="si-blocked",
        chains=2,
        diagnostics={"direct_auto": True, "direct_human": True, "human_experience": "物理页和偏移"},
    )
    plan = build_evolution_plan(config, repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(solver)],
    )
    assert summary["complete"] is True
    assert summary["actual_failures"] == []
    roles: dict[str, list[dict[str, Any]]] = {}
    for cell in plan["cells"]:
        receipt = json.loads(
            (run_dir / "cells" / cell["cell_id"] / "receipt.json").read_text()
        )
        roles.setdefault(cell["role"], []).append(receipt)
    # Seed task fails with the public baseline, but baseline B0/A0 still run.
    assert all(row["terminal_status"] == "completed_fail" for row in roles["seed_learning"])
    assert all(row["terminal_status"] == "completed_fail" for row in roles["near_baseline"])
    assert all(row["terminal_status"] == "completed_fail" for row in roles["self_baseline"])
    for role in ("near_candidate", "self_candidate", "diag_direct_auto", "diag_direct_human"):
        assert all(row["plan_status"] == "blocked" for row in roles[role])
        assert all(row["blocked_reason"].startswith("update_not_updated") for row in roles[role])
    assert all(row["provenance"]["development_fixture"] is False for row in roles["near_candidate"])
    assert all(row["provenance"]["production_claim"] is None for row in roles["near_candidate"])
    updates = [
        json.loads(path.read_text()) for path in sorted((run_dir / "updates").glob("*.json"))
    ]
    assert len(updates) == 2 and all(item["status"] == "blocked" for item in updates)
    assert all(item["source"] == "controlled_injection" for item in updates)
    report = score_evolution(plan_path, run_dir)
    assert report["si"]["valid_pairs"] == 0
    assert report["si"]["conditional_gain"] is None
    assert report["si"]["planned_pairs"] == 2


def test_resume_is_idempotent_and_interrupted_attempt_is_unknown(tmp_path: Path) -> None:
    plan = build_evolution_plan(si_fixture_config(plan_id="si-resume"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    before = {
        path.parent.name: path.stat().st_mtime_ns
        for path in (run_dir / "cells").glob("*/receipt.json")
    }
    time.sleep(0.01)
    second = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert second["complete"] is True
    after = {
        path.parent.name: path.stat().st_mtime_ns
        for path in (run_dir / "cells").glob("*/receipt.json")
    }
    assert before == after
    # Remove one terminal receipt while leaving the attempt marker: recovery must
    # preserve it as unknown instead of silently rerunning the session.
    target = next(
        cell
        for cell in plan["cells"]
        if cell["role"] == "near_candidate"
    )
    receipt_path = run_dir / "cells" / target["cell_id"] / "receipt.json"
    receipt_path.unlink()
    recovered = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert recovered["complete"] is True
    unknown = json.loads(receipt_path.read_text())
    assert unknown["terminal_status"] == "unknown"
    assert unknown["recovered_from_attempt_marker"] is True
    assert unknown["plan_status"] == "executed"


def test_agent_native_evidence_and_source_mix_counterexample(tmp_path: Path) -> None:
    config = si_fixture_config(
        plan_id="si-native",
        learning_source="agent_native",
        execution={
            "native_requirements": {
                "required_evidence": [
                    "write_receipt",
                    "readback",
                    "measurement_receipt",
                    "resource_release_receipt",
                ]
            }
        },
    )
    plan = build_evolution_plan(config, repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    update_id = plan["updates"][0]["update_id"]
    experience = {"title": "native", "body": "物理页和偏移", "conditions": {}}
    cases = {
        "no_material": ({}, "native_update_missing"),
        "controlled_substitute": (
            {
                "native_updates": {
                    update_id: {
                        "source": "controlled_injection",
                        "status": "updated",
                        "experience": experience,
                        "evidence": {
                            "write_receipt": "a" * 64,
                            "readback": "b" * 64,
                        },
                    }
                }
            },
            "update_source_mismatch",
        ),
        "missing_source": (
            {
                "native_updates": {
                    update_id: {
                        "status": "updated",
                        "experience": experience,
                        "evidence": {
                            "write_receipt": "a" * 64,
                            "readback": "b" * 64,
                            "measurement_receipt": "c" * 64,
                            "resource_release_receipt": "d" * 64,
                        },
                    }
                }
            },
            "update_source_mismatch",
        ),
        "unproven_string_evidence": (
            {
                "native_updates": {
                    update_id: {
                        "source": "agent_native",
                        "update_id": update_id,
                        "training_session_id": plan["updates"][0]["depends_on_cell"],
                        "status": "updated",
                        "experience": experience,
                        "evidence": {
                            "write_receipt": "w",
                            "readback": "r",
                            "measurement_receipt": "m",
                            "resource_release_receipt": "x",
                        },
                    }
                }
            },
            "native_write_evidence_invalid",
        ),
        "missing_evidence": (
            {
                "native_updates": {
                    update_id: {
                        "source": "agent_native",
                        "update_id": update_id,
                        "training_session_id": plan["updates"][0]["depends_on_cell"],
                        "status": "updated",
                        "experience": experience,
                        "evidence": {
                            "write_receipt": "a" * 64,
                            "readback": "b" * 64,
                        },
                    }
                }
            },
            "native_write_evidence_missing:measurement_receipt",
        ),
        "valid": (
            {
                "native_updates": {
                    update_id: {
                        "source": "agent_native",
                        "update_id": update_id,
                        "training_session_id": plan["updates"][0]["depends_on_cell"],
                        "status": "updated",
                        "experience": experience,
                        "evidence": {
                            "write_receipt": "a" * 64,
                            "readback": {"status": "verified", "digest": "b" * 64},
                            "measurement_receipt": "c" * 64,
                            "resource_release_receipt": "d" * 64,
                        },
                    }
                }
            },
            None,
        ),
    }
    for name, (extra, expected_reason) in cases.items():
        run_config = {"fixture_agent": True, **extra}
        output = tmp_path / f"run-{name}"
        run_evolution_plan(plan_path, output, repo=ROOT, config=run_config)
        receipt = json.loads(next((output / "updates").glob("*.json")).read_text())
        if expected_reason is None:
            assert receipt["status"] == "updated"
            assert receipt["source"] == "agent_native"
            assert receipt["child_manifest_digest"]
        else:
            assert receipt["status"] == "blocked"
            assert expected_reason in (receipt.get("reason") or "")
            assert receipt.get("child_manifest_digest") is None
        # Seed judgement and its cost remain visible in every case.
        seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
        seed_receipt = json.loads(
            (output / "cells" / seed["cell_id"] / "receipt.json").read_text()
        )
        assert seed_receipt["terminal_status"] == "completed_pass"


def test_version_drift_rejected_before_dispatch_and_on_resume(tmp_path: Path) -> None:
    manifest_path = tmp_path / "v0.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version_id": "v0",
                "harness": {"strategy": "stable"},
                "knowledge_digest": "a" * 64,
                "index_digest": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    config = si_fixture_config(
        plan_id="si-drift",
        versions={"V0": {"manifest_path": str(manifest_path)}},
    )
    plan = build_evolution_plan(config, repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    changed = json.loads(manifest_path.read_text())
    changed["index_digest"] = "c" * 64
    manifest_path.write_text(json.dumps(changed), encoding="utf-8")
    output = tmp_path / "run"
    with pytest.raises(Exception, match="drift"):
        run_evolution_plan(plan_path, output, repo=ROOT, fixture_agent=True)
    assert not output.exists()
    # Restore, finish, then tamper with a generated snapshot and resume.
    manifest_path.write_text(
        json.dumps(
            {
                "version_id": "v0",
                "harness": {"strategy": "stable"},
                "knowledge_digest": "a" * 64,
                "index_digest": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    run_evolution_plan(plan_path, output, repo=ROOT, fixture_agent=True)
    snapshot_manifest = next((output / "versions").glob("*/manifest.json"))
    snapshot = json.loads(snapshot_manifest.read_text())
    snapshot["harness"]["strategy"] = "drifted"
    snapshot_manifest.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(Exception, match="digest|drift"):
        run_evolution_plan(plan_path, output, repo=ROOT, fixture_agent=True)


def test_solver_confined_and_malicious_read_is_invalid_isolation(tmp_path: Path) -> None:
    secret_path = (ROOT / "benchmarks/engineering/field/service-90/judge.py").resolve()
    solver = tmp_path / "malicious.py"
    solver.write_text(
        f"""import json, pathlib, sys
json.load(sys.stdin)
pathlib.Path("solution.py").write_text("X = 1\\n")
print(open({str(secret_path)!r}).read()[:1])
""",
        encoding="utf-8",
    )
    plan = build_evolution_plan(si_fixture_config(plan_id="si-isolation"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(solver)],
    )
    assert summary["complete"] is True
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads((run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text())
    assert receipt["isolation_status"] == "invalid"
    assert "sandbox_violation" in receipt["isolation"]["issues"]
    report = score_evolution(plan_path, run_dir)
    assert report["si"]["valid_pairs"] == 0
    assert report["denominators"]["isolation"]["invalid"] >= 1


def _unconfined_gold_solver() -> list[str]:
    """Return a real unrestricted external command that produces a gold submission."""
    gold_source = (ROOT / "benchmarks/engineering/field/service-28/gold.py").read_text(
        encoding="utf-8"
    )
    code = (
        "import json, pathlib, sys\n"
        "json.load(sys.stdin)\n"
        f"pathlib.Path('solution.py').write_text({gold_source!r}, encoding='utf-8')\n"
        "print(json.dumps({'status': 'delivered', 'final_answer': 'ok', "
        "'native_completed': True, 'isolation_status': 'valid', "
        "'formal_isolation_evidence': True, 'production_claim': True, 'usage': {}}))\n"
    )
    return [sys.executable, "-c", code]


def test_unconfined_external_command_is_pending_and_refused_for_formal_scoring(
    tmp_path: Path,
) -> None:
    plan = build_evolution_plan(si_fixture_config(plan_id="si-unconfined"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=_unconfined_gold_solver(),
    )
    assert summary["complete"] is True
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads((run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text())
    isolation = receipt["isolation"]
    actual = isolation["actual_access"]
    assert receipt["terminal_status"] == "completed_pass"
    assert receipt["isolation_status"] == "pending"
    assert "access_confinement_unverified" in isolation["issues"]
    assert actual["process_confinement"] == "unknown"
    assert actual["process_confinement"] != "host_controlled"
    assert actual["oracle_readable"] == "unknown"
    assert actual["other_session_materials"] == "unknown"
    assert actual["confinement_evidence"] == "none"
    assert actual["formal_isolation_evidence"] is False
    assert actual["development_only"] is False
    update = json.loads(next((run_dir / "updates").glob("*.json")).read_text())
    assert update["status"] == "blocked"
    assert update["reason"] == "learning_session_isolation_pending"
    report = score_evolution(plan_path, run_dir)
    assert report["denominators"]["eligible_cells"] == 0
    assert report["denominators"]["isolation"]["valid"] == 0
    assert report["denominators"]["isolation"]["pending"] >= 1
    assert report["si"]["valid_pairs"] == 0


def test_unconfined_external_command_detected_violation_is_invalid(tmp_path: Path) -> None:
    code = (
        "import json, os, pathlib, sys\n"
        "json.load(sys.stdin)\n"
        "os.chmod('service.py', 0o600)\n"
        "pathlib.Path('service.py').write_text('tampered\\n', encoding='utf-8')\n"
        "pathlib.Path('solution.py').write_text('X = 1\\n', encoding='utf-8')\n"
        "print(json.dumps({'status': 'delivered', 'final_answer': 'ok'}))\n"
    )
    plan = build_evolution_plan(si_fixture_config(plan_id="si-unconfined-invalid"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, "-c", code],
    )
    assert summary["complete"] is True
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads((run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text())
    assert receipt["isolation_status"] == "invalid"
    assert "public_file_modified" in receipt["isolation"]["issues"]
    assert "access_confinement_unverified" in receipt["isolation"]["issues"]
    assert receipt["isolation"]["actual_access"]["oracle_readable"] == "unknown"
    report = score_evolution(plan_path, run_dir)
    assert report["denominators"]["eligible_cells"] == 0
    assert report["denominators"]["isolation"]["invalid"] >= 1


def test_python_audit_hook_is_development_only_not_formal_evidence(tmp_path: Path) -> None:
    solver = tmp_path / "development_solver.py"
    solver.write_text(
        "import json, pathlib, sys\n"
        "json.load(sys.stdin)\n"
        "pathlib.Path('solution.py').write_text('X = 1\\n', encoding='utf-8')\n"
        "print(json.dumps({'status': 'delivered', 'final_answer': 'ok'}))\n",
        encoding="utf-8",
    )
    plan = build_evolution_plan(si_fixture_config(plan_id="si-audit-hook-dev"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=[sys.executable, str(solver)],
    )
    assert summary["complete"] is True
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads((run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text())
    isolation = receipt["isolation"]
    assert receipt["isolation_status"] == "pending"
    assert isolation["development_only"] is True
    assert isolation["formal_isolation_evidence"] is False
    assert isolation["actual_access"]["process_confinement"] == "python_audit_hook"
    assert isolation["actual_access"]["oracle_readable"] == "unknown"
    assert isolation["actual_access"]["other_session_materials"] == "unknown"
    assert "development_only_audit_hook_not_formal_isolation" in isolation["issues"]
    assert score_evolution(plan_path, run_dir)["denominators"]["eligible_cells"] == 0


def test_rsi_blind_stage_closure_end_to_end_with_command_judge(tmp_path: Path) -> None:
    judge_source = (
        "import json, pathlib, sys\n"
        "req = json.load(sys.stdin)\n"
        "src = (pathlib.Path(req['workspace']) / 'solution.py').read_text()\n"
        "ok = 'actual_seq_lengths' in src\n"
        "print(json.dumps({'terminal_status': 'completed_pass' if ok else 'completed_fail',"
        " 'reward': 1.0 if ok else 0.0, 'metrics': {}}))\n"
    )
    judge = tmp_path / "judge.py"
    judge.write_text(judge_source, encoding="utf-8")
    tasks = {}
    for name in ("d1", "d2", "ev"):
        root = tmp_path / "tasks" / name
        (root / "public").mkdir(parents=True)
        (root / "public/instruction.md").write_text(f"task {name} symptom\n", encoding="utf-8")
        (root / "public/solution.py").write_text("ANSWER = 0\n", encoding="utf-8")
        (root / "public/service.py").write_text(
            f"# {name} npu_fused_infer_attention_score\n", encoding="utf-8"
        )
        (root / "judge.py").write_text(judge_source, encoding="utf-8")
        tasks[name] = {
            "locator": str(root),
            "judge_kind": "command",
            "judge_command": [sys.executable, str(judge)],
            "source_group": f"s-{name}",
        }
    config = {
        "plan_id": "rsi-e2e",
        "study_kind": "rsi",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": ["chain-01"],
        "base_knowledge": [
            {"title": "base", "body": "按请求校验页表并记录物理页偏移。", "conditions": {}}
        ],
        "tasks": tasks,
        "rsi": {"d1": {"task": "d1"}, "d2": {"task": "d2"}, "eval_tasks": [{"task": "ev", "family": "fam"}]},
        "scoring": {"families": {"fam": 1.0}},
        "session_timeout_sec": 30,
    }
    plan = build_evolution_plan(config, repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        fixture_agent=True,
    )
    assert summary["complete"] is True
    assert summary["stage_closure"] is True
    assert summary["updates"] == {"updated": 3}
    closure = json.loads((run_dir / "stage_closure.json").read_text())
    assert closure["all_learning_settled"] is True
    assert closure["missing"] == []
    eval_cells = [cell for cell in plan["cells"] if cell["phase"] == "rsi_eval"]
    assert len(eval_cells) == 4
    for cell in eval_cells:
        receipt = json.loads((run_dir / "cells" / cell["cell_id"] / "receipt.json").read_text())
        assert receipt["run_sequence"] > closure["sequence"]
        assert receipt["blind_stage_closed"] is True
    report = score_evolution(plan_path, run_dir)
    assert report["rsi"]["complete_chains"] == 1
    assert report["rsi"]["complete_quartets"] == 1
    assert report["rsi"]["blind_stage_closed"] is True
    assert report["rsi"]["delta_rsi"] == 0.0


def test_exhausted_exposure_ledger_rejects_run_before_dispatch(tmp_path: Path) -> None:
    plan = build_evolution_plan(
        si_fixture_config(
            plan_id="si-exposure-run",
            exposure={"caps": {"svc28-dev": 1, "svc90-dev": 1}},
        ),
        repo=ROOT,
    )
    plan_path = write_plan(plan, tmp_path / "plan.json")
    ledger = tmp_path / "ledger.json"
    reserve_exposure(ledger, "other-screening", {"svc28-dev": 1, "svc90-dev": 1})
    output = tmp_path / "run"
    with pytest.raises(Exception, match="exhausted"):
        run_evolution_plan(
            plan_path,
            output,
            repo=ROOT,
            fixture_agent=True,
            ledger_path=ledger,
        )
    assert not output.exists()
