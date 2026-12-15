"""CLI integration for evolution-plan/run/score and redacted Markdown output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mindie_bench.cli import main

ROOT = Path(__file__).resolve().parents[1]


def write_si_config(path: Path, **overrides) -> Path:
    config = {
        "plan_id": "cli-cpu-e2e",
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
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "svc28"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "svc90"},
        },
        "pairs": [{"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"}],
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_cli_plan_run_score_and_reports(tmp_path: Path, capsys):
    config = write_si_config(tmp_path / "study.json")
    plan_path = tmp_path / "plan.json"
    assert main(["evolution-plan", "--config", str(config), "--output", str(plan_path)]) == 0
    plan_summary = json.loads(capsys.readouterr().out)
    assert plan_summary["planned_summary"]["cells"] == 5
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["plan_sha256"] == plan_summary["plan_sha256"]
    # Plan is immutable.
    assert main(["evolution-plan", "--config", str(config), "--output", str(plan_path)]) == 2
    capsys.readouterr()
    run_dir = tmp_path / "run"
    assert (
        main(
            [
                "evolution-run",
                "--plan",
                str(plan_path),
                "--output",
                str(run_dir),
                "--fixture-agent",
                "--repo",
                str(ROOT),
            ]
        )
        == 0
    )
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["complete"] is True
    assert run_summary["provenance"]["development_fixture"] is True
    report_dir = tmp_path / "score"
    assert (
        main(
            [
                "evolution-score",
                "--plan",
                str(plan_path),
                "--run",
                str(run_dir),
                "--output",
                str(report_dir),
            ]
        )
        == 0
    )
    scores = json.loads(capsys.readouterr().out)
    assert scores["delta_si"] == 1.0
    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == "mindie-bench/evolution-study-report/1"
    markdown = (report_dir / "report.md").read_text(encoding="utf-8")
    assert "development_cpu_fixture" in markdown
    assert "si-cpu-e2e" not in markdown or "cli-cpu-e2e" in markdown
    assert str(tmp_path) not in markdown
    # JSON-only and Markdown-only output modes.
    json_copy = tmp_path / "copy.json"
    markdown_copy = tmp_path / "copy.md"
    assert (
        main(
            [
                "evolution-score",
                "--plan",
                str(plan_path),
                "--run",
                str(run_dir),
                "--output",
                str(json_copy),
                "--markdown",
                str(markdown_copy),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert json.loads(json_copy.read_text())["scores"]["delta_si"] == 1.0
    assert "Evolution evaluation report" in markdown_copy.read_text(encoding="utf-8")


def test_cli_score_accepts_receipts_document_revocations_and_redacts(tmp_path: Path, capsys):
    config = write_si_config(tmp_path / "study.json", plan_id="cli-doc-score")
    plan_path = tmp_path / "plan.json"
    assert main(["evolution-plan", "--config", str(config), "--output", str(plan_path)]) == 0
    capsys.readouterr()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cells = {cell["role"]: cell for cell in plan["cells"]}
    # Minimal synthetic document: one blocked candidate pair and private sentinels.
    receipts = []
    for role, terminal in (
        ("seed_learning", "completed_pass"),
        ("near_baseline", "completed_pass"),
        ("self_baseline", "completed_pass"),
    ):
        cell = cells[role]
        receipts.append(
            {
                "cell_id": cell["cell_id"],
                "task_id": cell["task_id"],
                "version_role": cell["version_role"],
                "repetition": cell["repetition"],
                "input_digest": cell["input_digest"],
                "terminal_status": terminal,
                "isolation_status": "valid",
                "version_binding": {"matched": True},
                "cost": {"wall_seconds": 1.0, "tokens": 0, "metering_complete": True},
                "failure_reason": "PRIVATE_SENTINEL_SHOULD_NOT_APPEAR",
            }
        )
    candidate = cells["near_candidate"]
    receipts.append(
        {
            "cell_id": candidate["cell_id"],
            "task_id": candidate["task_id"],
            "version_role": candidate["version_role"],
            "repetition": candidate["repetition"],
            "input_digest": candidate["input_digest"],
            "terminal_status": None,
            "plan_status": "blocked",
            "blocked_reason": "update_not_updated:blocked:seed_failed",
            "isolation_status": "pending",
            "version_binding": {"matched": False},
            "cost": {"wall_seconds": None, "not_started": True},
        }
    )
    self_candidate = cells["self_candidate"]
    receipts.append(
        {
            "cell_id": self_candidate["cell_id"],
            "task_id": self_candidate["task_id"],
            "version_role": self_candidate["version_role"],
            "repetition": self_candidate["repetition"],
            "input_digest": self_candidate["input_digest"],
            "terminal_status": None,
            "plan_status": "blocked",
            "blocked_reason": "update_not_updated:blocked:seed_failed",
            "isolation_status": "pending",
            "version_binding": {"matched": False},
            "cost": {"wall_seconds": None, "not_started": True},
        }
    )
    update = plan["updates"][0]
    document = {
        "receipts": receipts,
        "updates": [
            {
                "plan_sha256": plan["plan_sha256"],
                "update_id": update["update_id"],
                "branch": update["branch"],
                "parent_version_id": update["parent_version_id"],
                "parent_manifest_digest": "a" * 64,
                "source": "controlled_injection",
                "status": "blocked",
                "reason": "seed_failed",
            }
        ],
    }
    doc_path = tmp_path / "receipts.json"
    doc_path.write_text(json.dumps(document), encoding="utf-8")
    revocations = tmp_path / "revocations.json"
    revocations.write_text(json.dumps({"revocations": []}), encoding="utf-8")
    report_dir = tmp_path / "report"
    assert (
        main(
            [
                "evolution-score",
                "--plan",
                str(plan_path),
                "--receipts",
                str(doc_path),
                "--revocations",
                str(revocations),
                "--output",
                str(report_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    assert report["si"]["valid_pairs"] == 0
    markdown = (report_dir / "report.md").read_text(encoding="utf-8")
    assert "PRIVATE_SENTINEL_SHOULD_NOT_APPEAR" not in markdown
    assert str(tmp_path) not in markdown


def test_cli_help_lists_evolution_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    for command in ("evolution-plan", "evolution-run", "evolution-score"):
        assert command in output
