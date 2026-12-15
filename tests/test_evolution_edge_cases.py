"""Edge branches for validation, diagnostics, timeouts and revocation propagation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mindie_bench.evaluation.evolution_plan import (
    PlanValidationError,
    build_evolution_plan,
    load_plan,
    write_plan,
)
from mindie_bench.evaluation.evolution_protocol import canonical_digest
from mindie_bench.integrations import evolution_exchange as exchange
from mindie_bench.runner.evolution_study import run_evolution_plan
from mindie_bench.scorer.evolution import score_evolution
from mindie_bench.scorer.evolution_retention import evaluate_continuous_metric

ROOT = Path(__file__).resolve().parents[1]


def minimal_si(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "plan_id": "edge-si",
        "study_kind": "si",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": 1,
        "session_timeout_sec": 30,
        "tasks": {
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "sa"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "sb"},
        },
        "pairs": [{"pair_id": "p1", "base": "a", "near_dev": "b", "family": "f"}],
        "scoring": {"families": {"f": 1.0}},
    }
    config.update(overrides)
    return config


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"plan_id": None}, "plan_id"),
        ({"schema": "other/1"}, "unsupported evolution schema"),
        ({"study_kind": "unknown"}, "unknown study kind"),
        ({"study_kind": "level0"}, "Level 0"),
        ({"learning_source": "unknown"}, "unknown learning_source"),
        ({"mutable": ["harness_only"]}, "controlled_injection requires"),
        ({"chains": 0}, "chain count"),
        ({"chains": ["c", "c"]}, "duplicate chain"),
        ({"eval_repetitions": 0}, "eval_repetitions"),
        ({"pairs": [{"pair_id": "p", "base": "a"}, {"pair_id": "p", "base": "a", "near_dev": "b"}]}, "near_dev"),
    ],
)
def test_plan_validation_errors(overrides: dict[str, Any], message: str):
    config = minimal_si(**overrides)
    if "plan_id" in overrides and overrides["plan_id"] is None:
        config.pop("plan_id")
    with pytest.raises(PlanValidationError, match=message):
        build_evolution_plan(config, repo=ROOT)


def test_plan_validation_retention_growth_versions_and_paths(tmp_path: Path):
    tasks = [
        {
            "task_id": f"t{i}",
            "locator": "benchmarks/engineering/field/service-28",
            "domain": "attn",
        }
        for i in range(2)
    ]
    base = {
        "plan_id": "edge-ret",
        "study_kind": "retention",
        "purpose": "development",
        "tasks": tasks,
        "versions": {
            "candidate": {"manifest": {"version_id": "vc", "knowledge_digest": "a" * 64, "index_digest": "b" * 64}},
            "parent": {"manifest": {"version_id": "vp", "knowledge_digest": "c" * 64, "index_digest": "d" * 64}},
            "anchor": {"manifest": {"version_id": "va", "knowledge_digest": "e" * 64, "index_digest": "f" * 64}},
        },
        "retention": {
            "candidate": "candidate",
            "parent": "parent",
            "anchor": "anchor",
            "tasks": ["t0", "t1"],
            "domains": {"attn": {"anchor": "anchor"}},
            "thresholds": {"max_loss_rate": 0.1},
        },
        "scoring": {"families": {"f": 1.0}},
    }
    with pytest.raises(PlanValidationError, match="within"):
        build_evolution_plan(
            {
                **base,
                "retention": {**base["retention"], "thresholds": {"max_loss_rate": 2}},
            },
            repo=ROOT,
        )
    with pytest.raises(PlanValidationError, match="direction"):
        build_evolution_plan(
            {
                **base,
                "retention": {
                    **base["retention"],
                    "continuous_metrics": [{"metric": "tps", "direction": "sideways"}],
                },
            },
            repo=ROOT,
        )
    with pytest.raises(PlanValidationError, match="authorization|selected"):
        build_evolution_plan(
            {**base, "authorization": {"branch_type": "product"}},
            repo=ROOT,
        )
    plan = build_evolution_plan(base, repo=ROOT)
    directory = tmp_path / "plans"
    directory.mkdir()
    (directory / "frozen.json").write_text(json.dumps(plan), encoding="utf-8")
    assert load_plan(directory)["plan_sha256"] == plan["plan_sha256"]
    (directory / "other.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unambiguous"):
        load_plan(directory)
    (directory / "other.json").unlink()
    target = tmp_path / "plan-dir"
    assert write_plan(plan, target).name == "plan.json"
    with pytest.raises(FileExistsError):
        write_plan(plan, target)


def test_exchange_validation_errors_and_evaluator_error():
    spec = exchange.BenchmarkSpec(
        benchmark_id="b1",
        revision="1",
        dataset_digest=exchange.canonical_digest("dataset", {"x": 1}),
        evaluator_digest=exchange.canonical_digest("eval", {"x": 1}),
    )
    case = exchange.CaseSpec(
        task_id="t1",
        dataset_digest=spec.dataset_digest,
        source_digest=exchange.canonical_digest("source", {"x": 1}),
        scenario="cpu",
        instructions="fix it",
        required_metrics=(("reward", "ratio"),),
    )
    assignment = exchange.CaseAssignment(case=case, group_id="g1", split="holdout")
    document = exchange.manifest_document(spec, (assignment,))
    with pytest.raises(ValueError, match="duplicate JSON key|invalid benchmark JSON"):
        exchange.load_json_bytes(b'{"a": 1, "a": 2}', max_bytes=1024)
    with pytest.raises(ValueError, match="invalid benchmark JSON"):
        exchange.load_json_bytes(b"{", max_bytes=1024)
    with pytest.raises(ValueError, match="manifest (requires|must contain)"):
        exchange.validate_exchange_manifest(spec, b'{"benchmark": {}}')
    mismatch_case = exchange.CaseSpec(
        task_id="t1",
        dataset_digest="0" * 64,
        source_digest=case.source_digest,
        scenario="cpu",
        instructions="fix it",
        required_metrics=(("reward", "ratio"),),
    )
    mismatch_doc = exchange.manifest_document(
        spec,
        (exchange.CaseAssignment(case=mismatch_case, group_id="g1", split="holdout"),),
    )
    with pytest.raises(ValueError, match="dataset"):
        exchange.validate_exchange_manifest(
            spec, json.dumps(mismatch_doc).encode()
        )
    with pytest.raises(ValueError, match="duplicate (required )?metric"):
        exchange.CaseSpec(
            task_id="t1",
            dataset_digest=spec.dataset_digest,
            source_digest=case.source_digest,
            scenario="cpu",
            instructions="fix it",
            required_metrics=(("reward", "ratio"), ("reward", "ratio")),
        ).validate()
    bad_rows = json.loads(json.dumps(document))
    bad_rows["assignments"][0]["split"] = "unknown"
    with pytest.raises(ValueError, match="split"):
        exchange.validate_exchange_manifest(
            spec, json.dumps(bad_rows).encode()
        )
    submission = exchange.Submission(
        observation_id=exchange.canonical_digest("obs", {"c": 1}),
        attempt_id=1,
        version_id=exchange.canonical_digest("v", {"id": "v1"}),
        environment_digest=exchange.canonical_digest("env", {"e": 1}),
        case_digest=exchange.case_digest(case),
        source_digest=case.source_digest,
        status="delivered",
        artifact_digest=exchange.canonical_digest("artifact", {"a": 1}),
    )
    evaluator_verdict = exchange.CaseVerdict(
        submission_digest=exchange.submission_digest(case, submission),
        status="evaluator_error",
        metrics=(),
        evaluation_cost=None,
        evidence_digest=exchange.canonical_digest("evidence", {"e": 1}),
    )
    report = exchange.verdict_document(spec, case, submission, evaluator_verdict)
    exchange.validate_exchange_report(
        spec,
        case,
        submission,
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode(),
    )
    malformed_report = {
        "evaluator_digest": spec.evaluator_digest,
        "verdict": {
            "submission_digest": evaluator_verdict.submission_digest,
            "status": "passed",
            "metrics": [["reward", "ratio", 1.0]],
            "evaluation_cost": {"wall_seconds": 1.0, "card_seconds": 0.0, "tokens": 0},
            "evidence_digest": "not-a-digest",
        },
    }
    with pytest.raises(ValueError, match="evidence_digest|requires"):
        exchange.validate_exchange_report(
            spec, case, submission, json.dumps(malformed_report).encode()
        )


def test_direct_human_missing_blocks_only_human_and_auto_runs(tmp_path: Path):
    plan = build_evolution_plan(
        minimal_si(
            plan_id="direct-human-missing",
            diagnostics={"direct_auto": True, "direct_human": True},
        ),
        repo=ROOT,
    )
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert summary["complete"] is True
    roles = {}
    for cell in plan["cells"]:
        roles[cell["role"]] = json.loads(
            (run_dir / "cells" / cell["cell_id"] / "receipt.json").read_text()
        )
    assert roles["seed_learning"]["terminal_status"] == "completed_pass"
    assert roles["diag_direct_auto"]["terminal_status"] == "completed_pass"
    assert roles["diag_direct_human"]["plan_status"] == "blocked"
    assert "human_experience_missing" in roles["diag_direct_human"]["blocked_reason"]
    score = score_evolution(plan_path, run_dir)
    assert score["si"]["diagnostics"]["direct_auto"]["valid_pairs"] == 1
    assert score["si"]["diagnostics"]["direct_human"]["valid_pairs"] == 0


def test_solver_timeout_is_infra_failed_without_business_verdict(tmp_path: Path):
    solver = tmp_path / "sleep_solver.py"
    solver.write_text(
        "import os, time\nos.remove('solution.py')\ntime.sleep(5)\n",
        encoding="utf-8",
    )
    plan = build_evolution_plan(
        minimal_si(plan_id="timeout", session_timeout_sec=0.5),
        repo=ROOT,
    )
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(
        plan_path,
        run_dir,
        repo=ROOT,
        solver_command=["python3", str(solver)],
    )
    assert summary["complete"] is True
    assert summary["actual_failures"]
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    receipt = json.loads((run_dir / "cells" / seed["cell_id"] / "receipt.json").read_text())
    assert receipt["terminal_status"] == "infra_failed"
    assert receipt["timed_out"] is True
    assert receipt["failure_reason"] == "solver_timeout"
    update = json.loads(next((run_dir / "updates").glob("*.json")).read_text())
    assert update["status"] == "blocked"


def test_learning_strategy_diagnostic_and_incomplete_swap(tmp_path: Path):
    config = {
        "plan_id": "rsi-diagnostics-edge",
        "study_kind": "rsi",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": ["chain-01"],
        "tasks": {
            "d1": {"locator": "benchmarks/engineering/field/service-28", "source_group": "d1"},
            "d2": {"locator": "benchmarks/engineering/field/service-90", "source_group": "d2"},
            "ev": {"locator": "benchmarks/engineering/field/service-16", "source_group": "ev"},
            "swap": {"locator": "benchmarks/engineering/field/service-17", "source_group": "swap"},
            "strat": {"locator": "benchmarks/engineering/field/service-41", "source_group": "strat"},
        },
        "rsi": {
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": [{"task": "ev", "family": "fam"}],
            "eval_repetitions": 2,
        },
        "diagnostics": {
            "experience_swap": {"tasks": ["swap"], "receivers": ["V0", "V1"]},
            "learning_strategy": {
                "tasks": ["strat"],
                "groups": ["initial", "old_rule", "new_rule"],
                "knowledge": {
                    "old_rule": [{"title": "old", "body": "旧规则", "conditions": {}}],
                    "new_rule": [{"title": "new", "body": "新规则", "conditions": {}}],
                },
            },
        },
        "scoring": {"families": {"fam": 1.0}},
    }
    plan = build_evolution_plan(config, repo=ROOT)
    updates = []
    update_by_role = {}
    for update in plan["updates"]:
        update_r = {
            "plan_sha256": plan["plan_sha256"],
            "plan_id": plan["plan_id"],
            "branch": update["branch"],
            "update_id": update["update_id"],
            "parent_role": update["parent_role"],
            "child_role": update["child_role"],
            "parent_version_id": update["parent_version_id"],
            "parent_manifest_digest": canonical_digest({"p": update["parent_role"]}),
            "child_version_id": f"v-{update['child_role']}",
            "child_manifest_digest": canonical_digest({"u": update["update_id"]}),
            "source": "controlled_injection",
            "status": "updated",
            "training_session_id": update["depends_on_cell"],
        }
        updates.append(update_r)
        update_by_role[update["child_role"]] = (update, update_r)
    receipts = []
    for cell in plan["cells"]:
        if cell["phase"] not in {"rsi_eval", "rsi_diagnostic"}:
            continue
        role = cell["version_role"]
        if role == "V0":
            binding = {"matched": True, "loaded_manifest_digest": plan["versions"]["V0"]["manifest_digest"]}
        else:
            update, update_r = update_by_role[role if role in update_by_role else "V1"]
            binding = {
                "matched": True,
                "update_id": update["update_id"],
                "loaded_manifest_digest": update_r["child_manifest_digest"],
            }
        terminal = "completed_pass"
        if cell["phase"] == "rsi_diagnostic" and cell.get("scoring_scope") == "diagnostic_learning_strategy":
            group = cell["intervention"]["group"]
            terminal = "completed_pass" if group == "new_rule" else "completed_fail"
        if (
            cell["phase"] == "rsi_diagnostic"
            and cell.get("scoring_scope") == "diagnostic_experience_swap"
            and cell["intervention"]["variant"] == "E2_1"
            and cell["intervention"]["receiver"] == "V0"
        ):
            continue  # leave one swap combination incomplete
        receipt = {
            "cell_id": cell["cell_id"],
            "task_id": cell["task_id"],
            "version_role": cell["version_role"],
            "chain_id": cell.get("chain_id"),
            "repetition": cell["repetition"],
            "input_digest": cell["input_digest"],
            "terminal_status": terminal,
            "plan_status": "executed",
            "isolation_status": "valid",
            "version_binding": binding,
            "cost": {"wall_seconds": 1.0, "tokens": 1, "metering_complete": True},
            "metrics": {},
        }
        if cell["phase"] == "rsi_eval":
            receipt["blind_stage_closed"] = True
        receipts.append(receipt)
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    rsi = report["rsi"]
    strategy = rsi["learning_strategy"]
    assert strategy["enabled"] is True
    assert strategy["status"] == "observed"
    assert strategy["valid_triples"] == 2
    assert strategy["old_rule_gain"] == 0.0
    assert strategy["new_rule_gain"] == 1.0
    assert strategy["strategy_effect"] == 1.0
    swap = rsi["experience_swap"]
    assert swap["enabled"] is True
    assert swap["status"] == "incomplete_or_no_groups"
    assert swap["attribution_available"] is False
    assert swap["complete_groups"] == 0


def test_revocation_propagates_from_v1_to_experimental_descendant(tmp_path: Path):
    plan = build_evolution_plan(
        {
            "plan_id": "rsi-revoke",
            "study_kind": "rsi",
            "purpose": "development",
            "host": "local",
            "evidence_kind": "field_cpu",
            "learning_source": "controlled_injection",
            "mutable": ["knowledge_append"],
            "chains": ["chain-01"],
            "tasks": {
                "d1": {"locator": "benchmarks/engineering/field/service-28", "source_group": "d1"},
                "d2": {"locator": "benchmarks/engineering/field/service-90", "source_group": "d2"},
                "ev": {"locator": "benchmarks/engineering/field/service-16", "source_group": "ev"},
            },
            "rsi": {
                "d1": {"task": "d1"},
                "d2": {"task": "d2"},
                "eval_tasks": [{"task": "ev", "family": "fam"}],
            },
            "scoring": {"families": {"fam": 1.0}},
        },
        repo=ROOT,
    )
    updates = []
    update_by_role = {}
    for update in plan["updates"]:
        update_r = {
            "plan_sha256": plan["plan_sha256"],
            "plan_id": plan["plan_id"],
            "branch": update["branch"],
            "update_id": update["update_id"],
            "parent_role": update["parent_role"],
            "child_role": update["child_role"],
            "parent_version_id": update["parent_version_id"],
            "parent_manifest_digest": canonical_digest({"p": update["parent_role"]}),
            "child_version_id": f"v-{update['child_role']}",
            "child_manifest_digest": canonical_digest({"u": update["update_id"]}),
            "source": "controlled_injection",
            "status": "updated",
        }
        updates.append(update_r)
        update_by_role[update["child_role"]] = (update, update_r)
    receipts = []
    for cell in plan["cells"]:
        if cell["phase"] != "rsi_eval":
            continue
        role = cell["version_role"]
        if role == "V0":
            binding = {"matched": True, "loaded_manifest_digest": plan["versions"]["V0"]["manifest_digest"]}
        else:
            update, update_r = update_by_role[role]
            binding = {
                "matched": True,
                "update_id": update["update_id"],
                "loaded_manifest_digest": update_r["child_manifest_digest"],
            }
        receipts.append(
            {
                "cell_id": cell["cell_id"],
                "task_id": cell["task_id"],
                "version_role": role,
                "chain_id": cell.get("chain_id"),
                "repetition": cell["repetition"],
                "input_digest": cell["input_digest"],
                "terminal_status": "completed_pass",
                "isolation_status": "valid",
                "version_binding": binding,
                "blind_stage_closed": True,
                "cost": {"wall_seconds": 1.0, "tokens": 1, "metering_complete": True},
            }
        )
    report = score_evolution(
        plan,
        {
            "receipts": receipts,
            "updates": updates,
            "revocations": [{"revocation_id": "r1", "affected_versions": ["V1"], "reason": "late leak"}],
        },
    )
    revoked = report["revocations"]["revoked_cells"]
    assert any("__eval__" in cell_id and "V1" in cell_id for cell_id in revoked)
    assert any("__eval__" in cell_id and "V2_exp" in cell_id for cell_id in revoked)
    assert not any("__eval__" in cell_id and "V2_control" in cell_id for cell_id in revoked)
    assert report["rsi"]["complete_chains"] == 0
    assert report["rsi"]["delta_rsi"] is None


def test_retention_recheck_zero_denominator_and_metric_directions(tmp_path: Path):
    tasks = [
        {"task_id": f"t{i}", "locator": "benchmarks/engineering/field/service-28", "domain": "attn"}
        for i in range(2)
    ]
    base_config = {
        "plan_id": "ret-threshold",
        "study_kind": "retention",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "tasks": tasks,
        "versions": {
            "candidate": {"manifest": {"version_id": "vc", "knowledge_digest": "a" * 64, "index_digest": "b" * 64}},
            "parent": {"manifest": {"version_id": "vp", "knowledge_digest": "c" * 64, "index_digest": "d" * 64}},
            "anchor": {"manifest": {"version_id": "va", "knowledge_digest": "e" * 64, "index_digest": "f" * 64}},
        },
        "retention": {
            "candidate": "candidate",
            "parent": "parent",
            "anchor": "anchor",
            "tasks": ["t0", "t1"],
            "domains": {"attn": {"anchor": "anchor"}},
            "thresholds": {"max_loss_rate": 0.1, "rechecks": 1},
        },
        "scoring": {"families": {"f": 1.0}},
    }
    plan = build_evolution_plan(base_config, repo=ROOT)
    cells = {(cell["task_id"], cell["version_role"]): cell for cell in plan["cells"]}
    empty = score_evolution(plan, {"receipts": []})["retention"]
    assert empty["verdict"] == "HOLD"
    assert any("zero_valid_pairs" in reason for reason in empty["reasons"])

    def rec(cell, terminal, reconfirmed=False):
        return {
            "cell_id": cell["cell_id"],
            "task_id": cell["task_id"],
            "version_role": cell["version_role"],
            "repetition": 1,
            "input_digest": cell["input_digest"],
            "terminal_status": terminal,
            "isolation_status": "valid",
            "version_binding": {
                "matched": True,
                "loaded_manifest_digest": plan["versions"][cell["version_role"]]["manifest_digest"],
            },
            "cost": {"wall_seconds": 1.0, "tokens": 1, "metering_complete": True},
            "reconfirmed": reconfirmed,
        }

    receipts = []
    for task_id in ("t0", "t1"):
        receipts.append(rec(cells[(task_id, "anchor")], "completed_pass"))
        receipts.append(rec(cells[(task_id, "parent")], "completed_pass"))
    receipts.append(rec(cells[("t0", "candidate")], "completed_fail"))
    receipts.append(rec(cells[("t1", "candidate")], "completed_pass"))
    pending = score_evolution(plan, {"receipts": receipts})["retention"]
    assert pending["verdict"] == "HOLD"
    assert any("loss_over_threshold_awaiting_recheck" in reason for reason in pending["reasons"])
    receipts[4] = rec(cells[("t0", "candidate")], "completed_fail", reconfirmed=True)
    confirmed = score_evolution(plan, {"receipts": receipts})["retention"]
    assert confirmed["verdict"] == "BLOCK"
    assert any("loss_over_threshold_confirmed" in reason for reason in confirmed["reasons"])

    lower = evaluate_continuous_metric(
        samples=[{"reference": 2.0, "candidate": 2.4, "reconfirmed": True}],
        direction="lower_better",
        tolerance=0.05,
    )
    assert lower["over_limit"] is True and lower["status"] == "block"
    absolute = evaluate_continuous_metric(
        samples=[{"reference": 0.1, "candidate": 0.2, "reconfirmed": False}],
        direction="absolute_error",
        tolerance=0.05,
    )
    assert absolute["value"] == pytest.approx(0.1)
    assert absolute["status"] == "hold"
    median = evaluate_continuous_metric(
        samples=[
            {"reference": 100, "candidate": 90, "reconfirmed": False},
            {"reference": 100, "candidate": 90, "reconfirmed": False},
            {"reference": 100, "candidate": 110, "reconfirmed": False},
        ],
        direction="higher_better",
        tolerance=0.05,
        aggregation="median",
    )
    assert median["value"] == pytest.approx(0.10)
    assert median["status"] == "hold"
    hard_plan = build_evolution_plan(
        {
            **base_config,
            "plan_id": "ret-hard",
            "retention": {
                **base_config["retention"],
                "hard_limits": {"max_wall_seconds": 0.5},
            },
        },
        repo=ROOT,
    )
    receipts_hard = []
    for cell_id, cell in ((c["cell_id"], c) for c in plan["cells"]):
        receipt = {
            "cell_id": cell_id,
            "task_id": cell["task_id"],
            "version_role": cell["version_role"],
            "repetition": 1,
            "input_digest": cell["input_digest"],
            "terminal_status": "completed_pass",
            "isolation_status": "valid",
            "version_binding": {
                "matched": True,
                "loaded_manifest_digest": plan["versions"][cell["version_role"]]["manifest_digest"],
            },
            "cost": {"wall_seconds": 1.0, "tokens": 1, "metering_complete": True},
        }
        receipts_hard.append(receipt)
    hard_report = score_evolution(hard_plan, {"receipts": receipts_hard})
    assert hard_report["retention"]["verdict"] == "BLOCK"
    assert any("hard_limit_exceeded" in reason for reason in hard_report["retention"]["reasons"])
