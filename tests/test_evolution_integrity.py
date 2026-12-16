"""End-to-end and adversarial integrity tests for evolution evidence scoring."""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from evolution_test_support import (
    cell_receipt,
    frozen_binding,
    generated_binding,
    sign_receipt,
    sign_update,
    update_receipt,
)

from mindie_bench.evaluation.evolution_exposure import (
    ExposureConflictError,
    reserve_exposure,
    validate_exposure,
)
from mindie_bench.evaluation.evolution_plan import (
    PlanValidationError,
    build_evolution_plan,
    write_plan,
)
from mindie_bench.evaluation.evolution_protocol import IsolationEvidence
from mindie_bench.runner.evolution_study import run_evolution_plan
from mindie_bench.scorer.evolution import score_evolution
from mindie_bench.scorer.evolution_retention import (
    evaluate_retention,
    joint_retention_verdict,
)

ROOT = Path(__file__).resolve().parents[1]


def si_config(plan_id: str = "integrity-si", **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "plan_id": plan_id,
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
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "sa"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "sb"},
        },
        "pairs": [{"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"}],
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    return config


def si_evidence(
    plan: dict[str, Any],
    *,
    baseline_pass: bool = False,
    candidate_pass: bool = True,
    seed_pass: bool = True,
    update_status: str = "updated",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    update_spec = plan["updates"][0]
    update_r = update_receipt(plan, update_spec, status=update_status)
    receipts: list[dict[str, Any]] = []
    for cell in plan["cells"]:
        role = cell["role"]
        if role == "seed_learning":
            terminal = "completed_pass" if seed_pass else "completed_fail"
        elif role in {"near_baseline", "self_baseline"}:
            terminal = "completed_pass" if baseline_pass else "completed_fail"
        else:
            terminal = "completed_pass" if candidate_pass else "completed_fail"
        binding = (
            generated_binding(update_spec, update_r)
            if plan["versions"][cell["version_role"]].get("generated")
            else frozen_binding(plan, cell)
        )
        receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    return receipts, [update_r]


def rsi_config(plan_id: str, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "plan_id": plan_id,
        "study_kind": "rsi",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": ["chain-01"],
        "session_timeout_sec": 30,
        "tasks": {
            "d1": {"locator": "benchmarks/engineering/field/service-28", "source_group": "d1"},
            "d2": {"locator": "benchmarks/engineering/field/service-90", "source_group": "d2"},
            "ev": {"locator": "benchmarks/engineering/field/service-16", "source_group": "ev"},
        },
        "rsi": {
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": [{"task": "ev", "family": "fam"}],
            "eval_repetitions": 20,
        },
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    return config


def rsi_evidence(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    updates: list[dict[str, Any]] = []
    update_by_role: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for update in plan["updates"]:
        update_r = update_receipt(plan, update, status="updated")
        updates.append(update_r)
        update_by_role[update["child_role"]] = (update, update_r)
    thresholds = {"V0": 8, "V1": 8, "V2_exp": 13, "V2_control": 10}
    receipts: list[dict[str, Any]] = []
    for cell in plan["cells"]:
        role = cell["version_role"]
        binding = (
            frozen_binding(plan, cell)
            if role == "V0"
            else generated_binding(*update_by_role[role])
        )
        if cell["phase"] in {"rsi_d1", "rsi_d2"}:
            terminal = "completed_pass"
        else:
            terminal = (
                "completed_pass"
                if cell["repetition"] <= thresholds[role]
                else "completed_fail"
            )
        receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    return receipts, updates


def retention_config(
    plan_id: str,
    *,
    thresholds: dict[str, Any] | None = None,
    continuous: bool = False,
) -> dict[str, Any]:
    retention: dict[str, Any] = {
        "candidate": "candidate",
        "parent": "parent",
        "anchor": "anchor",
        "tasks": ["t0", "t1"],
        "domains": {"attn": {"anchor": "anchor"}},
        "thresholds": thresholds
        or {"max_loss_rate": 1.0, "min_retention_rate": 0.0},
    }
    if continuous:
        retention["continuous_metrics"] = [
            {
                "metric": "throughput",
                "direction": "higher_better",
                "unit": "tps",
                "tolerance": 0.05,
                "aggregation": "mean",
                "rechecks": 1,
            }
        ]
    return {
        "plan_id": plan_id,
        "study_kind": "retention",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "tasks": [
            {
                "task_id": "t0",
                "locator": "benchmarks/engineering/field/service-28",
                "domain": "attn",
            },
            {
                "task_id": "t1",
                "locator": "benchmarks/engineering/field/service-90",
                "domain": "attn",
            },
        ],
        "versions": {
            "candidate": {
                "manifest": {
                    "version_id": "vc",
                    "knowledge_digest": "a" * 64,
                    "index_digest": "b" * 64,
                }
            },
            "parent": {
                "manifest": {
                    "version_id": "vp",
                    "knowledge_digest": "c" * 64,
                    "index_digest": "d" * 64,
                }
            },
            "anchor": {
                "manifest": {
                    "version_id": "va",
                    "knowledge_digest": "e" * 64,
                    "index_digest": "f" * 64,
                }
            },
        },
        "retention": retention,
        "scoring": {"families": {"fam": 1.0}},
    }


def test_incomplete_receipts_are_denied_but_denominator_is_preserved() -> None:
    plan = build_evolution_plan(si_config("incomplete-receipts"), repo=ROOT)
    cells = {cell["role"]: cell for cell in plan["cells"]}
    receipts = [
        {
            "cell_id": cells["near_baseline"]["cell_id"],
            "terminal_status": "completed_fail",
            "isolation_status": "valid",
        },
        {
            "cell_id": cells["near_candidate"]["cell_id"],
            "terminal_status": "completed_pass",
            "isolation_status": "valid",
        },
    ]
    update = plan["updates"][0]
    report = score_evolution(
        plan,
        {
            "receipts": receipts,
            "updates": [
                {
                    "update_id": update["update_id"],
                    "status": "updated",
                    "source": plan["learning_source"],
                    "child_role": "V1",
                    "child_manifest_digest": "d" * 64,
                }
            ],
        },
    )
    assert report["si"]["valid_pairs"] == 0
    assert report["si"]["delta_si"] is None
    assert report["denominators"]["planned_cells"] == len(plan["cells"])
    assert report["denominators"]["eligible_cells"] == 0
    assert report["warnings"]
    reasons = next(
        row["reasons"]
        for row in report["cells"]
        if row["cell_id"] == cells["near_baseline"]["cell_id"]
    )
    assert "receipt_sha256_missing" in reasons
    assert "missing_receipt_field:task_digest" in reasons


def test_mismatched_and_unknown_update_receipts_are_rejected() -> None:
    plan = build_evolution_plan(si_config("update-lineage"), repo=ROOT)
    receipts, updates = si_evidence(plan)
    bad = copy.deepcopy(updates)
    update = plan["updates"][0]
    bad[0].update(
        {
            "plan_id": "wrong-plan",
            "branch": "wrong-branch",
            "parent_role": "wrong-parent",
            "parent_version_id": "wrong-parent-version",
            "parent_manifest_digest": "f" * 64,
            "training_session_id": "wrong-session",
        }
    )
    sign_update(bad[0])
    candidate_id = next(
        cell["cell_id"] for cell in plan["cells"] if cell["role"] == "near_candidate"
    )
    report = score_evolution(plan, {"receipts": receipts, "updates": bad})
    candidate = report["cells"]
    row = next(item for item in candidate if item["cell_id"] == candidate_id)
    assert row["eligible"] is False
    assert "update_receipt_rejected" in row["reasons"]
    assert "update_parent_manifest_mismatch" in row["reasons"]
    assert report["si"]["valid_pairs"] == 0

    forged_id = "totally-forged-update"
    forged = copy.deepcopy(receipts)
    candidate_receipt = next(item for item in forged if item["cell_id"] == candidate_id)
    forged_update = copy.deepcopy(update)
    forged_update.update(
        {
            "update_id": forged_id,
            "child_role": "V1",
            "child_version_id": "forged-child",
            "child_manifest_digest": "e" * 64,
            "parent_version_id": "wrong",
            "parent_manifest_digest": "f" * 64,
            "experience_identity": "1" * 64,
            "changes": [{"component": "knowledge_append"}],
            "readback": {"status": "verified"},
            "task_cost": {},
            "learning_cost": {"wall_seconds": 1.0, "metering_complete": True},
        }
    )
    # A forged ID must not be silently accepted through a matching binding.
    forged_update.pop("schema_version", None)
    candidate_receipt["version_binding"] = {
        "matched": True,
        "update_id": forged_id,
        "loaded_manifest_digest": "e" * 64,
    }
    sign_receipt(candidate_receipt)
    report_forged = score_evolution(
        plan,
        {
            "receipts": forged,
            "updates": [forged_update],
        },
    )
    row = next(item for item in report_forged["cells"] if item["cell_id"] == candidate_id)
    assert row["eligible"] is False
    assert "unknown_update_receipt" in row["reasons"]
    assert report_forged["si"]["valid_pairs"] == 0


def test_forged_receipt_sha_and_duplicate_conflicts_are_rejected() -> None:
    plan = build_evolution_plan(si_config("receipt-digest"), repo=ROOT)
    receipts, updates = si_evidence(plan)
    candidate_id = next(
        cell["cell_id"] for cell in plan["cells"] if cell["role"] == "near_candidate"
    )
    tampered = copy.deepcopy(receipts)
    row = next(item for item in tampered if item["cell_id"] == candidate_id)
    row["receipt_sha256"] = "0" * 64
    report = score_evolution(plan, {"receipts": tampered, "updates": updates})
    info = next(item for item in report["cells"] if item["cell_id"] == candidate_id)
    assert info["eligible"] is False
    assert "receipt_sha256_mismatch" in info["reasons"]
    assert report["si"]["valid_pairs"] == 0

    field_tampered = copy.deepcopy(receipts)
    row = next(item for item in field_tampered if item["cell_id"] == candidate_id)
    row["terminal_status"] = "completed_fail"
    report2 = score_evolution(plan, {"receipts": field_tampered, "updates": updates})
    info2 = next(item for item in report2["cells"] if item["cell_id"] == candidate_id)
    assert "receipt_sha256_mismatch" in info2["reasons"]

    conflict = copy.deepcopy(receipts[0])
    conflict["terminal_status"] = (
        "completed_fail"
        if conflict["terminal_status"] == "completed_pass"
        else "completed_pass"
    )
    sign_receipt(conflict)
    with pytest.raises(ValueError, match="conflicting duplicate receipt"):
        score_evolution(
            plan,
            {"receipts": receipts + [conflict], "updates": updates},
        )


def test_isolation_evidence_gaps_and_forged_access_are_rejected() -> None:
    plan = build_evolution_plan(si_config("isolation-evidence"), repo=ROOT)
    receipts, updates = si_evidence(plan)
    candidate_id = next(
        cell["cell_id"] for cell in plan["cells"] if cell["role"] == "near_candidate"
    )

    def mutate_and_score(
        mutator: Callable[[dict[str, Any]], Any], **kwargs: Any
    ) -> dict[str, Any]:
        changed = copy.deepcopy(receipts)
        row = next(item for item in changed if item["cell_id"] == candidate_id)
        mutator(row)
        sign_receipt(row)
        report = score_evolution(
            plan, {"receipts": changed, "updates": updates}, **kwargs
        )
        return next(item for item in report["cells"] if item["cell_id"] == candidate_id)

    top_only = mutate_and_score(lambda row: row.pop("isolation"))
    assert top_only["eligible"] is False
    assert top_only["isolation_status"] != "valid"
    assert "isolation_evidence_missing" in top_only["reasons"]

    missing_access = mutate_and_score(
        lambda row: row["isolation"].pop("actual_access")
    )
    assert missing_access["eligible"] is False
    assert missing_access["isolation_status"] != "valid"

    oracle_str = mutate_and_score(
        lambda row: row["isolation"]["actual_access"].update(oracle_readable="true")
    )
    assert oracle_str["eligible"] is False
    assert oracle_str["isolation_status"] == "invalid"
    assert "isolation_oracle_readable" in oracle_str["reasons"]

    violation_flag = mutate_and_score(
        lambda row: row["isolation"]["actual_access"].update(
            unauthorized_read=True, process_confinement="native_os_sandbox"
        )
    )
    assert violation_flag["eligible"] is False
    assert "isolation_unauthorized_read" in violation_flag["reasons"]

    mismatch = copy.deepcopy(receipts)
    row = next(item for item in mismatch if item["cell_id"] == candidate_id)
    row["isolation"]["status"] = "pending"
    row["isolation_status"] = "valid"
    sign_receipt(row)
    report = score_evolution(plan, {"receipts": mismatch, "updates": updates})
    info = next(item for item in report["cells"] if item["cell_id"] == candidate_id)
    assert info["isolation_status"] == "invalid"
    assert "isolation_status_mismatch" in info["reasons"]


def test_development_fixture_is_valid_only_for_development_and_not_formal() -> None:
    plan = build_evolution_plan(si_config("dev-fixture"), repo=ROOT)
    receipts, updates = si_evidence(plan)
    fixture_receipts = copy.deepcopy(receipts)
    for cell, row in zip(plan["cells"], fixture_receipts, strict=True):
        rebuilt = cell_receipt(
            plan,
            cell,
            terminal=row["terminal_status"],
            binding=row["version_binding"],
            development_fixture=True,
        )
        row.clear()
        row.update(rebuilt)
    report = score_evolution(plan, {"receipts": fixture_receipts, "updates": updates})
    assert report["provenance"]["development_fixture"] is True
    assert report["provenance"]["formal_evidence"] is False
    assert report["formal_conclusion_valid"] is False
    assert report["si"]["confirmatory_conclusion_valid"] is False
    assert report["si"]["delta_si"] == pytest.approx(1.0)

    formal_plan = build_evolution_plan(
        si_config("formal-fixture"), repo=ROOT
    )
    formal_plan = copy.deepcopy(formal_plan)
    formal_plan["purpose"] = "confirmatory"
    # Recompute the digest for this direct plan-shape test.
    from mindie_bench.evaluation.evolution_plan import plan_semantic_digest

    digest = plan_semantic_digest(formal_plan)
    formal_plan["plan_sha256"] = digest
    formal_plan["plan_digest"] = digest
    receipts2, updates2 = si_evidence(formal_plan)
    for cell, row in zip(formal_plan["cells"], receipts2, strict=True):
        rebuilt = cell_receipt(
            formal_plan,
            cell,
            terminal=row["terminal_status"],
            binding=row["version_binding"],
            development_fixture=True,
        )
        row.clear()
        row.update(rebuilt)
    report2 = score_evolution(formal_plan, {"receipts": receipts2, "updates": updates2})
    assert report2["denominators"]["eligible_cells"] == 0
    assert report2["si"]["valid_pairs"] == 0


def test_rsi_source_mix_and_strategy_threshold_are_enforced() -> None:
    conflicting = rsi_config("rsi-source-mix", learning_source="agent_native")
    conflicting["rsi"]["learning_source"] = "controlled_injection"
    with pytest.raises(PlanValidationError, match="learning_source conflicts"):
        build_evolution_plan(conflicting, repo=ROOT)

    plan = build_evolution_plan(
        rsi_config(
            "rsi-strategy-threshold",
            scoring={
                "families": {"fam": 1.0},
                "min_rsi_gain": 0.05,
                "min_strategy_gain": 0.5,
                "claim_mode": "strategy",
            },
        ),
        repo=ROOT,
    )
    receipts, updates = rsi_evidence(plan)
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    rsi = report["rsi"]
    assert rsi["delta_rsi"] == pytest.approx(0.15)
    assert rsi["quantities"]["min_strategy_gain"] == pytest.approx(0.5)
    assert rsi["quantities"]["strategy_threshold"] == pytest.approx(0.5)
    assert rsi["quantities"]["strategy_gain_condition_met"] is False
    assert rsi["strategy_criterion_met"] is False

    positive_plan = build_evolution_plan(
        rsi_config(
            "rsi-strategy-positive",
            scoring={
                "families": {"fam": 1.0},
                "min_rsi_gain": 0.05,
                "min_strategy_gain": 0.10,
                "claim_mode": "strategy",
            },
        ),
        repo=ROOT,
    )
    receipts2, updates2 = rsi_evidence(positive_plan)
    report2 = score_evolution(
        positive_plan, {"receipts": receipts2, "updates": updates2}
    )
    assert report2["rsi"]["delta_rsi"] == pytest.approx(0.15)
    assert report2["rsi"]["threshold_condition_met"] is False
    assert report2["rsi"]["strategy_gain_condition_met"] is False
    assert report2["rsi"]["strategy_criterion_met"] is False
    assert report2["rsi"]["capability_improvement_supported"] is False
    interval = report2["rsi"]["delta_rsi_interval"]
    assert interval["method"] == "observed_only_insufficient_independent_families"
    assert interval["observed"] == pytest.approx(0.15)
    assert interval["lower"] is None
    assert interval["upper"] is None


def test_si_frozen_thresholds_and_non_inferiority_take_effect() -> None:
    plan = build_evolution_plan(
        si_config(
            "si-thresholds",
            scoring={
                "families": {"fam": 1.0},
                "min_si_gain": 1.5,
                "min_e2e_gain": 0.5,
                "non_inferiority": 0.5,
            },
        ),
        repo=ROOT,
    )
    receipts, updates = si_evidence(plan)
    si = score_evolution(plan, {"receipts": receipts, "updates": updates})["si"]
    assert si["delta_si"] == pytest.approx(1.0)
    assert si["threshold_condition_met"] is False
    assert si["e2e_threshold_condition_met"] is False
    assert si["conditions_met"] is False
    assert si["non_inferiority_condition_met"] is False
    assert si["capability_improvement_supported"] is False
    interval = si["delta_si_interval"]
    assert interval["observed"] == pytest.approx(1.0)
    assert interval["lower"] is None
    assert interval["upper"] is None

    regressed_plan = build_evolution_plan(
        si_config(
            "si-threshold-regress",
            scoring={
                "families": {"fam": 1.0},
                "min_si_gain": 0.0,
                "min_e2e_gain": 0.0,
                "non_inferiority": 0.5,
            },
        ),
        repo=ROOT,
    )
    reg_receipts, reg_updates = si_evidence(
        regressed_plan, baseline_pass=True, candidate_pass=False
    )
    reg_si = score_evolution(
        regressed_plan, {"receipts": reg_receipts, "updates": reg_updates}
    )["si"]
    assert reg_si["non_inferiority_condition_met"] is False

    with pytest.raises(PlanValidationError, match="non_inferiority"):
        build_evolution_plan(
            si_config(
                "si-bad-non-inferiority",
                scoring={"families": {"fam": 1.0}, "non_inferiority": -0.1},
            ),
            repo=ROOT,
        )


def test_duplicate_pairs_and_diagnostics_disabled_are_rejected() -> None:
    duplicate_pairs = si_config(
        "duplicate-pairs",
        pairs=[
            {"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"},
            {"pair_id": "p2", "base": "a", "near_dev": "b", "family": "fam"},
        ],
    )
    with pytest.raises(PlanValidationError, match="duplicate scoring pair"):
        build_evolution_plan(duplicate_pairs, repo=ROOT)

    disabled = build_evolution_plan(
        si_config(
            "diagnostics-disabled",
            diagnostics={
                "same_version_rerun": {"enabled": False},
                "direct_auto": {"enabled": False},
                "direct_human": {"enabled": False},
            },
        ),
        repo=ROOT,
    )
    assert disabled["planned_summary"]["diagnostic_cells"] == 0
    assert disabled["diagnostics"]["declared"] == []
    assert all(
        not str(cell.get("scoring_scope") or "").startswith("diagnostic")
        for cell in disabled["cells"]
    )


def test_retention_domain_identity_self_compare_threshold_and_partial_metrics() -> None:
    plan = build_evolution_plan(
        retention_config(
            "retention-threshold",
            thresholds={
                "max_loss_rate": 1.0,
                "max_regression_rate": 1.0,
                "min_retention_rate": 0.9,
            },
        ),
        repo=ROOT,
    )
    cells = {(cell["task_id"], cell["version_role"]): cell for cell in plan["cells"]}
    receipts = []
    for task_id in ("t0", "t1"):
        for role in ("parent", "anchor"):
            receipts.append(
                cell_receipt(
                    plan,
                    cells[(task_id, role)],
                    terminal="completed_pass",
                    binding=frozen_binding(plan, cells[(task_id, role)]),
                )
            )
        receipts.append(
            cell_receipt(
                plan,
                cells[(task_id, "candidate")],
                terminal="completed_pass" if task_id == "t1" else "completed_fail",
                binding=frozen_binding(plan, cells[(task_id, "candidate")]),
            )
        )
    report = score_evolution(plan, {"receipts": receipts})["retention"]
    assert report["verdict"] == "HOLD"
    assert any("retention_below_threshold" in reason for reason in report["reasons"])

    confirmed = copy.deepcopy(receipts)
    target = next(
        row
        for row in confirmed
        if row["task_id"] == "t0" and row["version_role"] == "candidate"
    )
    target["reconfirmed"] = True
    sign_receipt(target)
    blocked = score_evolution(plan, {"receipts": confirmed})["retention"]
    assert blocked["verdict"] == "BLOCK"
    assert any("retention_below_threshold_confirmed" in reason for reason in blocked["reasons"])

    partial_plan = build_evolution_plan(
        retention_config(
            "retention-partial-metric",
            thresholds={
                "max_loss_rate": 1.0,
                "min_retention_rate": 0.0,
            },
            continuous=True,
        ),
        repo=ROOT,
    )
    partial_cells = {
        (cell["task_id"], cell["version_role"]): cell for cell in partial_plan["cells"]
    }
    partial_receipts = []
    for task_id in ("t0", "t1"):
        for role in ("candidate", "parent", "anchor"):
            metrics = (
                {"throughput": 1000.0}
                if task_id == "t0"
                else {}
            )
            partial_receipts.append(
                cell_receipt(
                    partial_plan,
                    partial_cells[(task_id, role)],
                    terminal="completed_pass",
                    binding=frozen_binding(partial_plan, partial_cells[(task_id, role)]),
                    metrics=metrics,
                )
            )
    partial = score_evolution(
        partial_plan, {"receipts": partial_receipts}
    )["retention"]
    assert partial["verdict"] == "HOLD"
    assert any("continuous_metric_incomplete" in reason for reason in partial["reasons"])

    receipt = copy.deepcopy(partial_receipts[0])
    receipt["domain"] = "wrong-domain"
    sign_receipt(receipt)
    domain_report = score_evolution(
        partial_plan, {"receipts": [receipt]}
    )
    assert any(
        "binding_mismatch:domain" in row["reasons"] for row in domain_report["cells"]
    )

    with pytest.raises(PlanValidationError, match="roles must differ"):
        build_evolution_plan(
            {
                **retention_config("retention-self-compare"),
                "versions": {
                    "candidate": {
                        "manifest": {
                            "version_id": "vc",
                            "knowledge_digest": "a" * 64,
                            "index_digest": "b" * 64,
                        }
                    }
                },
                "retention": {
                    "candidate": "candidate",
                    "parent": "candidate",
                    "anchor": "candidate",
                    "tasks": ["t0", "t1"],
                    "domains": {"attn": {}},
                    "thresholds": {"max_loss_rate": 0.0},
                },
            },
            repo=ROOT,
        )

    direct_plan = build_evolution_plan(retention_config("retention-direct"), repo=ROOT)
    direct_plan = copy.deepcopy(direct_plan)
    direct_plan["retention"]["candidate_role"] = direct_plan["retention"][
        "parent_role"
    ]
    with pytest.raises(ValueError, match="roles must differ"):
        evaluate_retention(direct_plan, {"cell_infos": {}})


def test_joint_retention_duplicate_and_identity_conflicts_raise() -> None:
    with pytest.raises(ValueError, match="duplicate retention report"):
        joint_retention_verdict(
            [
                {"benchmark_id": "b", "verdict": "BLOCK"},
                {"benchmark_id": "b", "verdict": "CLEAR"},
            ],
            required_benchmarks=["b"],
        )
    with pytest.raises(ValueError, match="identity mismatch"):
        joint_retention_verdict(
            {"b": {"benchmark_id": "other", "verdict": "CLEAR"}},
            required_benchmarks=["b"],
        )
    clean = joint_retention_verdict(
        {"b": {"verdict": "CLEAR"}}, required_benchmarks=["b"]
    )
    assert clean["verdict"] == "CLEAR"


def test_exposure_conflicting_screening_group_set_is_rejected(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    reserve_exposure(ledger, "screen-1", {"g1": 1})
    with pytest.raises(ExposureConflictError):
        validate_exposure(ledger, "screen-1", {"g2": 1})
    with pytest.raises(ExposureConflictError):
        reserve_exposure(ledger, "screen-1", {"g2": 1})
    document = json.loads(ledger.read_text(encoding="utf-8"))
    assert set(document["groups"]) == {"g1"}


def test_updated_update_cannot_bypass_failed_learning_session() -> None:
    plan = build_evolution_plan(si_config("failed-seed"), repo=ROOT)
    receipts, updates = si_evidence(plan, seed_pass=False)
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    assert report["si"]["valid_pairs"] == 0
    candidate = next(
        row for row in report["cells"] if row["role"] == "near_candidate"
    )
    assert candidate["eligible"] is False
    assert "update_learning_cell_not_passed" in candidate["reasons"]
    assert report["si"]["learning_success_count"] == 0


def test_isolation_evidence_builder_marks_violation_booleans_invalid() -> None:
    evidence = IsolationEvidence(
        session_id="c1",
        plan_sha256="a" * 64,
        purpose="migration",
        authorization={"public_files": {}},
        actual_access={
            "oracle_readable": False,
            "other_session_materials": False,
            "process_confinement": "native_os_sandbox",
            "formal_isolation_evidence": True,
            "unauthorized_read": True,
            "public_file_modified": True,
            "feedback_leak": True,
            "sandbox_violation": True,
        },
        persistent_write={"solver_write": False},
        feedback={"returned_to_learner": False},
    )
    receipt = evidence.receipt()
    assert receipt["status"] == "invalid"
    assert {"unauthorized_read", "public_file_modified", "feedback_leak", "sandbox_violation"} <= set(
        receipt["issues"]
    )


def test_real_fixture_end_to_end_positive_and_tampered_negative(tmp_path: Path) -> None:
    plan = build_evolution_plan(si_config("real-e2e-integrity"), repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    summary = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert summary["complete"] is True
    positive = score_evolution(plan_path, run_dir)
    assert positive["si"]["delta_si"] == pytest.approx(1.0)
    assert positive["denominators"]["eligible_cells"] == 5
    assert positive["provenance"]["development_fixture"] is True
    assert positive["provenance"]["formal_evidence"] is False
    assert positive["formal_conclusion_valid"] is False
    assert positive["si"]["confirmatory_conclusion_valid"] is False

    cells = {cell["role"]: cell for cell in plan["cells"]}
    candidate_id = cells["near_candidate"]["cell_id"]

    bad_isolation = tmp_path / "run-bad-isolation"
    shutil.copytree(run_dir, bad_isolation)
    receipt_path = bad_isolation / "cells" / candidate_id / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["isolation"].pop("actual_access")
    sign_receipt(receipt)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    bad_report = score_evolution(plan_path, bad_isolation)
    assert bad_report["si"]["valid_pairs"] == 0
    assert bad_report["si"]["delta_si"] is None

    bad_digest = tmp_path / "run-bad-digest"
    shutil.copytree(run_dir, bad_digest)
    receipt_path = bad_digest / "cells" / candidate_id / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["terminal_status"] = "completed_fail"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    digest_report = score_evolution(plan_path, bad_digest)
    assert digest_report["si"]["valid_pairs"] == 0
    candidate_row = next(
        row for row in digest_report["cells"] if row["cell_id"] == candidate_id
    )
    assert "receipt_sha256_mismatch" in candidate_row["reasons"]

    bad_update = tmp_path / "run-bad-update"
    shutil.copytree(run_dir, bad_update)
    update_path = next((bad_update / "updates").glob("*.json"))
    update_doc = json.loads(update_path.read_text(encoding="utf-8"))
    update_doc["parent_version_id"] = "wrong-parent-version"
    sign_update(update_doc)
    update_path.write_text(json.dumps(update_doc), encoding="utf-8")
    update_report = score_evolution(plan_path, bad_update)
    assert update_report["si"]["valid_pairs"] == 0
    assert update_report["si"]["learning_success_count"] == 0
    assert any("update_parent_version_mismatch" in warning for warning in update_report["warnings"])

    resume_bad = tmp_path / "run-resume-bad"
    shutil.copytree(run_dir, resume_bad)
    receipt_path = resume_bad / "cells" / candidate_id / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt.pop("receipt_sha256", None)
    receipt["terminal_status"] = "completed_fail"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt digest mismatch"):
        run_evolution_plan(plan_path, resume_bad, repo=ROOT, fixture_agent=True)

    resume_update = tmp_path / "run-resume-update"
    shutil.copytree(run_dir, resume_update)
    update_path = next((resume_update / "updates").glob("*.json"))
    update_doc = json.loads(update_path.read_text(encoding="utf-8"))
    update_doc.pop("receipt_digest", None)
    update_doc["source"] = "agent_native"
    update_path.write_text(json.dumps(update_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="update receipt digest mismatch"):
        run_evolution_plan(plan_path, resume_update, repo=ROOT, fixture_agent=True)


def test_absolute_only_domain_is_not_compared_with_parent() -> None:
    config = {
        "plan_id": "absolute-only",
        "study_kind": "retention",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "tasks": [
            {
                "task_id": "new1",
                "locator": "benchmarks/engineering/field/service-90",
                "domain": "quant",
            }
        ],
        "versions": {
            "candidate": {
                "manifest": {
                    "version_id": "vc",
                    "knowledge_digest": "a" * 64,
                    "index_digest": "b" * 64,
                }
            },
            "parent": {
                "manifest": {
                    "version_id": "vp",
                    "knowledge_digest": "c" * 64,
                    "index_digest": "d" * 64,
                }
            },
        },
        "retention": {
            "candidate": "candidate",
            "parent": "parent",
            "tasks": ["new1"],
            "domains": {
                "quant": {
                    "absolute_only": True,
                    "absolute_standard": {"min_pass_rate": 1.0},
                }
            },
            "thresholds": {"max_loss_rate": 0.0, "min_retention_rate": 1.0},
        },
        "scoring": {"families": {"fam": 1.0}},
    }
    plan = build_evolution_plan(config, repo=ROOT)
    cells = {cell["version_role"]: cell for cell in plan["cells"]}
    receipts = [
        cell_receipt(
            plan,
            cells["candidate"],
            terminal="completed_pass",
            binding=frozen_binding(plan, cells["candidate"]),
        ),
        cell_receipt(
            plan,
            cells["parent"],
            terminal="completed_fail",
            binding=frozen_binding(plan, cells["parent"]),
        ),
    ]
    retention = score_evolution(plan, {"receipts": receipts})["retention"]
    assert retention["absolute_domains"]["quant"]["status"] == "clear"
    assert retention["references"]["parent"]["N"] == 0
    assert retention["verdict"] == "CLEAR"


def test_enforce_confidence_bounds_does_not_skip_continuous_block() -> None:
    config = retention_config(
        "confidence-continuous",
        thresholds={
            "max_loss_rate": 0.5,
            "max_regression_rate": 1.0,
            "min_retention_rate": 0.0,
            "enforce_confidence_bounds": True,
            "confidence": 0.95,
        },
        continuous=True,
    )
    config["tasks"] = [config["tasks"][0]]
    config["retention"]["tasks"] = ["t0"]
    plan = build_evolution_plan(config, repo=ROOT)
    cells = {cell["version_role"]: cell for cell in plan["cells"]}
    receipts = []
    for role, terminal in (
        ("parent", "completed_pass"),
        ("anchor", "completed_pass"),
        ("candidate", "completed_fail"),
    ):
        receipts.append(
            cell_receipt(
                plan,
                cells[role],
                terminal=terminal,
                binding=frozen_binding(plan, cells[role]),
                metrics={
                    "throughput": 500.0 if role == "candidate" else 1000.0
                },
                reconfirmed=role == "candidate",
            )
        )
    retention = score_evolution(plan, {"receipts": receipts})["retention"]
    assert retention["verdict"] == "BLOCK"
    assert any(
        "continuous_regression_confirmed" in reason
        for reason in retention["block_reasons"]
    )


def test_multi_pair_explicit_v1_and_frozen_learning_version() -> None:
    multi = si_config(
        "multi-pair-explicit-v1",
        chains=1,
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "sa"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "sb"},
            "c": {"locator": "benchmarks/engineering/field/service-16", "source_group": "sc"},
        },
        pairs=[
            {"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"},
            {"pair_id": "p2", "base": "a", "near_dev": "c", "family": "fam"},
        ],
        versions={"V1": {"generated": True}},
    )
    plan = build_evolution_plan(multi, repo=ROOT)
    assert all(
        cell["version_role"] == "V1"
        for cell in plan["cells"]
        if cell["role"] in {"near_candidate", "self_candidate"}
    )
    assert len(plan["updates"]) == 2

    frozen = si_config(
        "frozen-learning-version",
        versions={
            "V1": {
                "manifest": {
                    "version_id": "V1",
                    "knowledge_digest": "a" * 64,
                    "index_digest": "b" * 64,
                }
            }
        },
    )
    with pytest.raises(PlanValidationError, match="must be generated"):
        build_evolution_plan(frozen, repo=ROOT)


def test_update_dedupe_ignores_volatile_fields_and_ledger_digest_is_checked(
    tmp_path: Path,
) -> None:
    plan = build_evolution_plan(si_config("update-dedupe"), repo=ROOT)
    receipts, updates = si_evidence(plan)
    first = copy.deepcopy(updates[0])
    first["created_at"] = "2026-12-16T00:00:00+00:00"
    second = copy.deepcopy(updates[0])
    second["created_at"] = "2026-12-16T01:00:00+00:00"
    report = score_evolution(plan, {"receipts": receipts, "updates": [first, second]})
    assert report["si"]["delta_si"] == pytest.approx(1.0)
    tampered = copy.deepcopy(updates[0])
    tampered["receipt_digest"] = "0" * 64
    bad = score_evolution(plan, {"receipts": receipts, "updates": [tampered]})
    assert bad["si"]["valid_pairs"] == 0

    ledger = tmp_path / "ledger.json"
    reserve_exposure(ledger, "screen-1", {"g1": 2})
    document = json.loads(ledger.read_text(encoding="utf-8"))
    document["groups"]["g1"]["cap"] = 99
    ledger.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="ledger digest"):
        validate_exposure(ledger, "screen-2", {"g1": 2})


def test_experience_source_kind_identity_and_index_readback(tmp_path: Path) -> None:
    from mindie_bench.evaluation.evolution_protocol import (
        normalize_experience,
        readback_experience,
        write_knowledge_snapshot,
    )

    controlled = normalize_experience(
        {
            "title": "same",
            "body": "rule",
            "conditions": {"lang": "cann"},
            "source": {"source_kind": "controlled_injection"},
        }
    )
    native = normalize_experience(
        {
            "title": "same",
            "body": "rule",
            "conditions": {"lang": "cann"},
            "source": {"source_kind": "agent_native"},
        }
    )
    assert controlled["identity"] != native["identity"]
    snapshot_dir = tmp_path / "snapshot"
    write_knowledge_snapshot(
        snapshot_dir,
        [
            {"title": "a", "body": "same body", "conditions": {"lang": "cann"}},
            {"title": "b", "body": "same body", "conditions": {"lang": "mindspore"}},
        ],
    )
    entries = json.loads((snapshot_dir / "knowledge.json").read_text(encoding="utf-8"))[
        "entries"
    ]
    for entry in entries:
        assert readback_experience(snapshot_dir, entry["identity"])["status"] == "verified"
