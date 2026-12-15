"""Recomputable SI/RSI/scoring counterexamples from RFC sections 2, 3, 6, 8 and Appendix A."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from mindie_bench.evaluation.evolution_plan import build_evolution_plan
from mindie_bench.evaluation.evolution_protocol import (
    ExperienceStore,
    canonical_digest,
    learning_input_digest,
    normalize_experience,
    record_update_receipt,
)
from mindie_bench.scorer.evolution import compute_rsi, compute_si, score_evolution
from mindie_bench.scorer.evolution_metrics import product_gain
from mindie_bench.scorer.evolution_retention import (
    evaluate_continuous_metric,
    joint_retention_verdict,
)

ROOT = Path(__file__).resolve().parents[1]


def si_config(**overrides):
    config: dict[str, Any] = {
        "plan_id": "si-score",
        "study_kind": "si",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": 10,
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


def update_for_plan(plan, *, chain=None, child_role="V1"):
    matches = [
        update
        for update in plan["updates"]
        if update["child_role"] == child_role
        and (chain is None or update.get("chain_id") == chain)
    ]
    assert len(matches) == 1
    return matches[0]


def update_receipt(plan, update, *, status="updated", source=None, child_digest=None, reason=None):
    child = child_digest or canonical_digest(
        {"plan": plan["plan_sha256"], "update": update["update_id"], "status": status}
    )
    receipt = {
        "plan_sha256": plan["plan_sha256"],
        "plan_id": plan["plan_id"],
        "branch": update["branch"],
        "update_id": update["update_id"],
        "parent_role": update["parent_role"],
        "child_role": update["child_role"],
        "parent_version_id": update["parent_version_id"],
        "parent_manifest_digest": canonical_digest({"parent": update["parent_role"]}),
        "child_version_id": f"{update['parent_version_id']}+{update['update_id']}",
        "child_manifest_digest": child if status == "updated" else None,
        "source": source or plan["learning_source"],
        "status": status,
        "reason": reason,
        "training_session_id": update["depends_on_cell"],
        "changes": [{"component": "knowledge_append"}] if status == "updated" else [],
        "readback": {"status": "verified" if status == "updated" else "not_run"},
        "experience_identity": canonical_digest({"exp": update["update_id"]})
        if status == "updated"
        else None,
        "task_cost": {},
        "learning_cost": {
            "wall_seconds": 1.0,
            "card_seconds": 0.0,
            "tokens": 10,
            "metering_complete": True,
            "observed_lower_bound": False,
        },
        "attempt_count": 1,
    }
    return receipt


def cell_receipt(
    plan,
    cell,
    *,
    terminal="completed_pass",
    binding=None,
    plan_status="executed",
    isolation="valid",
    cost=None,
    metrics=None,
    reconfirmed=False,
    blocked_reason=None,
):
    version = plan["versions"][cell["version_role"]]
    receipt = {
        "plan_sha256": plan["plan_sha256"],
        "cell_id": cell["cell_id"],
        "attempt_id": 1,
        "phase": cell["phase"],
        "role": cell["role"],
        "version_role": cell["version_role"],
        "task_id": cell["task_id"],
        "chain_id": cell.get("chain_id"),
        "branch": cell.get("branch"),
        "pair_id": cell.get("pair_id"),
        "family": cell.get("family"),
        "repetition": cell["repetition"],
        "input_digest": cell["input_digest"],
        "terminal_status": None if plan_status == "blocked" else terminal,
        "plan_status": plan_status,
        "blocked_reason": blocked_reason,
        "isolation_status": isolation,
        "version_binding": binding
        or {
            "matched": True,
            "loaded_manifest_digest": version.get("manifest_digest"),
            "planned_manifest_digest": version.get("manifest_digest"),
        },
        "cost": cost
        or {
            "wall_seconds": 1.0,
            "card_seconds": 0.0,
            "tokens": 10,
            "input_tokens": 4,
            "output_tokens": 6,
            "cost_usd": 0.0,
            "metering_complete": True,
            "observed_lower_bound": False,
        },
        "metrics": metrics or {},
        "reconfirmed": reconfirmed,
    }
    if cell["phase"] == "rsi_eval":
        receipt["blind_stage_closed"] = True
    return receipt


def generated_binding(update, update_r):
    return {
        "matched": True,
        "generated": True,
        "update_id": update["update_id"],
        "version_id": update_r["child_version_id"],
        "loaded_manifest_digest": update_r["child_manifest_digest"],
    }


def frozen_binding(plan, cell):
    version = plan["versions"][cell["version_role"]]
    return {
        "matched": True,
        "loaded_manifest_digest": version.get("manifest_digest"),
        "planned_manifest_digest": version.get("manifest_digest"),
    }


def test_si_learning_blocked_e2e_negative_counterexample(tmp_path: Path):
    plan = build_evolution_plan(si_config(plan_id="si-blocked-10"), repo=ROOT)
    plan_path = tmp_path / "plan.json"
    import json

    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for cell in plan["cells"]:
        by_chain.setdefault(cell["chain_id"], []).append(cell)
    updates: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    for index, chain in enumerate(plan["chains"]):
        cells = {cell["role"]: cell for cell in by_chain[chain]}
        update = next(
            item for item in plan["updates"] if item.get("chain_id") == chain
        )
        failed_learning = index >= 8
        if failed_learning:
            update_r = update_receipt(plan, update, status="blocked", reason="seed_failed")
        else:
            update_r = update_receipt(plan, update, status="updated")
        updates.append(update_r)
        seed = cells["seed_learning"]
        receipts.append(
            cell_receipt(
                plan,
                seed,
                terminal="completed_fail" if failed_learning else "completed_pass",
            )
        )
        b0 = cells["near_baseline"]
        b1 = cells["near_candidate"]
        b0_terminal = "completed_fail" if index == 0 else "completed_pass"
        receipts.append(cell_receipt(plan, b0, terminal=b0_terminal))
        if failed_learning:
            receipts.append(
                cell_receipt(
                    plan,
                    b1,
                    plan_status="blocked",
                    isolation="pending",
                    blocked_reason="update_not_updated:blocked:seed_failed",
                    binding={"matched": False, "reason": "blocked"},
                )
            )
        else:
            binding = generated_binding(update, update_r)
            receipts.append(
                cell_receipt(
                    plan,
                    b1,
                    terminal="completed_pass",
                    binding=binding,
                )
            )
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    si = report["si"]
    assert si["counts"]["W"] == 1 and si["counts"]["P"] == 7
    assert si["counts"]["L"] == 0 and si["counts"]["F"] == 0 and si["counts"]["N"] == 8
    assert si["conditional_gain"] == pytest.approx(0.125)
    assert si["delta_si_pp"] == pytest.approx(12.5)
    assert si["planned_pairs"] == 10 and si["valid_pairs"] == 8
    delivery = si["planned_delivery"]
    assert delivery["baseline"]["planned"] == 10
    assert delivery["baseline"]["verified_passes"] == 9
    assert delivery["candidate"]["verified_passes"] == 8
    assert delivery["baseline"]["macro_planned_delivery_rate"] == pytest.approx(0.9)
    assert delivery["candidate"]["macro_planned_delivery_rate"] == pytest.approx(0.8)
    assert delivery["delta_e2e"] == pytest.approx(-0.1)
    assert si["learning_success_count"] == 8
    assert si["not_comparable"]["learning_blocked"] == 2
    # All blocked/failed cells remain in denominators and cost accounting.
    assert report["denominators"]["planned_cells"] == len(plan["cells"])
    assert report["costs"]["main_experiment"]["observed_cells"] >= 28


def test_appendix_a3_counterexamples_and_diagnostic_isolation(tmp_path: Path):
    plan = build_evolution_plan(
        si_config(
            plan_id="appendix-a3",
            chains=3,
            diagnostics={
                "same_version_rerun": True,
                "direct_auto": True,
                "direct_human": True,
                "human_experience": "物理页和偏移",
            },
        ),
        repo=ROOT,
    )
    updates: list[dict[str, Any]] = []
    update_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for chain in plan["chains"]:
        update = next(item for item in plan["updates"] if item.get("chain_id") == chain)
        update_r = update_receipt(
            plan,
            update,
            status="blocked" if chain == "chain-03" else "updated",
            reason="seed_failed" if chain == "chain-03" else None,
        )
        updates.append(update_r)
        update_map[(chain, "V1")] = (update, update_r)
    chains = plan["chains"]
    main_results = {
        "chain-01": (False, True),
        "chain-02": (True, True),
        "chain-03": (True, None),
    }
    receipts: list[dict[str, Any]] = []
    for chain in chains:
        chain_cells = [cell for cell in plan["cells"] if cell.get("chain_id") == chain]
        by_role = {cell["role"]: cell for cell in chain_cells}
        update, update_r = update_map[(chain, "V1")]
        seed = by_role["seed_learning"]
        b0 = by_role["near_baseline"]
        b1 = by_role["near_candidate"]
        a0 = by_role["self_baseline"]
        a1 = by_role["self_candidate"]
        failed_seed = chain == "chain-03"
        receipts.append(
            cell_receipt(
                plan,
                seed,
                terminal="completed_fail" if failed_seed else "completed_pass",
            )
        )
        receipts.append(cell_receipt(plan, a0, terminal="completed_pass"))
        if failed_seed:
            receipts.append(
                cell_receipt(
                    plan,
                    a1,
                    plan_status="blocked",
                    isolation="pending",
                    blocked_reason="update_not_updated:blocked:seed_failed",
                    binding={"matched": False},
                )
            )
        else:
            receipts.append(
                cell_receipt(
                    plan,
                    a1,
                    terminal="completed_pass",
                    binding=generated_binding(update, update_r),
                )
            )
        b0_pass, b1_pass = main_results[chain]
        receipts.append(
            cell_receipt(
                plan,
                b0,
                terminal="completed_pass" if b0_pass else "completed_fail",
            )
        )
        if b1_pass is None:
            receipts.append(
                cell_receipt(
                    plan,
                    b1,
                    plan_status="blocked",
                    isolation="pending",
                    blocked_reason="update_not_updated:blocked:seed_failed",
                    binding={"matched": False},
                )
            )
        else:
            receipts.append(
                cell_receipt(
                    plan,
                    b1,
                    terminal="completed_pass" if b1_pass else "completed_fail",
                    binding=generated_binding(update, update_r),
                )
            )
    baseline_report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    si = baseline_report["si"]
    assert si["delta_si"] == pytest.approx(0.5)
    assert si["planned_delivery"]["baseline"]["macro_planned_delivery_rate"] == pytest.approx(2 / 3)
    assert si["planned_delivery"]["candidate"]["macro_planned_delivery_rate"] == pytest.approx(2 / 3)
    assert si["planned_delivery"]["delta_e2e"] == 0.0
    main_cost = baseline_report["costs"]["main_experiment"]
    total_cost = baseline_report["costs"]["total"]
    # Adding diagnostic receipts must not change main score, planned delivery or
    # main-experiment cost, while total cost includes actual diagnostic spend.
    diag_receipts = copy.deepcopy(receipts)
    diag_cost = {
        "wall_seconds": 7.0,
        "card_seconds": 0.0,
        "tokens": 100,
        "input_tokens": 50,
        "output_tokens": 50,
        "cost_usd": 0.5,
        "metering_complete": True,
        "observed_lower_bound": False,
    }
    for cell in plan["cells"]:
        if str(cell.get("scoring_scope", "")).startswith("diagnostic"):
            diag_receipts.append(
                cell_receipt(
                    plan,
                    cell,
                    terminal="completed_pass",
                    binding=frozen_binding(plan, cell),
                    cost=diag_cost,
                )
            )
    with_diag = score_evolution(plan, {"receipts": diag_receipts, "updates": updates})
    assert with_diag["si"]["delta_si"] == si["delta_si"]
    assert with_diag["si"]["planned_delivery"] == si["planned_delivery"]
    assert with_diag["costs"]["main_experiment"] == main_cost
    assert with_diag["costs"]["diagnostics"]["wall_seconds"] == pytest.approx(9 * 7.0)
    assert with_diag["costs"]["total"]["wall_seconds"] == pytest.approx(
        total_cost["wall_seconds"] + 9 * 7.0
    )
    # Appendix A.3 case two: same net gain, different regression risk.
    batch_one = [
        {"baseline_pass": False, "candidate_pass": True, "family": "f"}
        for _ in range(2)
    ] + [
        {"baseline_pass": True, "candidate_pass": True, "family": "f"}
        for _ in range(5)
    ] + [
        {"baseline_pass": False, "candidate_pass": False, "family": "f"}
        for _ in range(3)
    ]
    batch_two = [
        {"baseline_pass": False, "candidate_pass": True, "family": "f"}
        for _ in range(4)
    ] + [
        {"baseline_pass": True, "candidate_pass": True, "family": "f"}
        for _ in range(3)
    ] + [
        {"baseline_pass": True, "candidate_pass": False, "family": "f"}
        for _ in range(2)
    ] + [{"baseline_pass": False, "candidate_pass": False, "family": "f"}]
    first = compute_si(batch_one, families={"f": 1.0})
    second = compute_si(batch_two, families={"f": 1.0})
    assert first["micro_gain"] == second["micro_gain"] == pytest.approx(0.2)
    assert first["regression_rate"] == 0.0
    assert second["regression_rate"] == pytest.approx(0.2)


def test_rsi_direction_counterexamples_and_strategy_delay(tmp_path: Path):
    def quartets(v0_pass, v1_pass, v2e_pass, v2c_pass):
        items = []
        for index in range(100):
            items.append(
                {
                    "family": "f",
                    "task_id": "t",
                    "chain_id": "c",
                    "repetition": index + 1,
                    "V0": index < v0_pass,
                    "V1": index < v1_pass,
                    "V2_exp": index < v2e_pass,
                    "V2_control": index < v2c_pass,
                }
            )
        return items

    continuous = compute_rsi(quartets(50, 60, 68, 60), families={"f": 1.0})
    assert continuous["first_round_gain"] == pytest.approx(0.10)
    assert continuous["delta_1"] == pytest.approx(0.08)
    assert continuous["delta_0"] == pytest.approx(0.10)
    assert continuous["delta_rsi"] == pytest.approx(-0.02)
    regress = compute_rsi(quartets(50, 60, 59, 45), families={"f": 1.0})
    assert regress["delta_1"] == pytest.approx(-0.01)
    assert regress["delta_0"] == pytest.approx(-0.05)
    assert regress["delta_rsi"] == pytest.approx(0.04)
    positive = compute_rsi(quartets(40, 55, 75, 50), families={"f": 1.0})
    assert positive["delta_1"] == pytest.approx(0.20)
    assert positive["delta_0"] == pytest.approx(0.10)
    assert positive["delta_rsi"] == pytest.approx(0.10)
    assert positive["headroom"]["experimental_mean"] == pytest.approx(0.20 / 0.45)

    # Learning-strategy delay counterexample through the full frozen-plan scorer.
    judge = tmp_path / "judge.py"
    judge.write_text("print('{}')\n", encoding="utf-8")
    tasks = {}
    for name in ("d1", "d2"):
        root = tmp_path / "tasks" / name
        (root / "public").mkdir(parents=True)
        (root / "public/instruction.md").write_text(f"{name} symptom\n", encoding="utf-8")
        (root / "public/solution.py").write_text("X = 0\n", encoding="utf-8")
        (root / "public/service.py").write_text(f"# {name}\n", encoding="utf-8")
        (root / "judge.py").write_text("x=1\n", encoding="utf-8")
        tasks[name] = {"locator": str(root), "judge_command": [str(judge)], "judge_kind": "command"}
    eval_root = tmp_path / "tasks/eval"
    (eval_root / "public").mkdir(parents=True)
    (eval_root / "public/instruction.md").write_text("eval symptom\n", encoding="utf-8")
    (eval_root / "public/solution.py").write_text("X = 0\n", encoding="utf-8")
    (eval_root / "public/service.py").write_text("# eval\n", encoding="utf-8")
    (eval_root / "judge.py").write_text("x=1\n", encoding="utf-8")
    tasks["ev"] = {"locator": str(eval_root), "judge_kind": "command", "judge_command": [str(judge)]}
    config = {
        "plan_id": "rsi-strategy",
        "study_kind": "rsi",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": ["chain-01"],
        "tasks": tasks,
        "rsi": {
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": [{"task": "ev", "family": "fam"}],
            "eval_repetitions": 20,
        },
        "scoring": {
            "families": {"fam": 1.0},
            "min_rsi_gain": 0.05,
            "claim_mode": "strategy",
        },
    }
    plan = build_evolution_plan(config, repo=ROOT)
    updates = []
    update_by_role = {}
    for update in plan["updates"]:
        update_r = update_receipt(plan, update, status="updated")
        updates.append(update_r)
        update_by_role[update["child_role"]] = (update, update_r)
    receipts = []
    for cell in plan["cells"]:
        if cell["phase"] != "rsi_eval":
            continue
        rep = cell["repetition"]
        role = cell["version_role"]
        thresholds = {"V0": 8, "V1": 8, "V2_exp": 13, "V2_control": 10}
        terminal = "completed_pass" if rep <= thresholds[role] else "completed_fail"
        binding = (
            frozen_binding(plan, cell)
            if role == "V0"
            else generated_binding(*update_by_role[role])
        )
        receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    rsi = report["rsi"]
    assert rsi["first_round_gain"] == 0.0
    assert rsi["delta_1"] == pytest.approx(0.25)
    assert rsi["delta_0"] == pytest.approx(0.10)
    assert rsi["delta_rsi"] == pytest.approx(0.15)
    assert rsi["direction_condition_met"] is False
    assert rsi["strategy_criterion_met"] is True
    assert rsi["standard_conditions_met"] is False
    assert rsi["complete_chains"] == 1 and rsi["complete_quartets"] == 20


def test_rsi_experience_swap_and_experience_complement_counterexample(tmp_path: Path):
    config = {
        "plan_id": "rsi-swap",
        "study_kind": "rsi",
        "purpose": "development",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": ["chain-01"],
        "tasks": {
            "d1": {"locator": "benchmarks/engineering/field/service-28", "source_group": "s-d1"},
            "d2": {"locator": "benchmarks/engineering/field/service-90", "source_group": "s-d2"},
            "ev": {"locator": "benchmarks/engineering/field/service-16", "source_group": "s-ev"},
            "swap": {"locator": "benchmarks/engineering/field/service-17", "source_group": "s-swap"},
        },
        "rsi": {
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": [{"task": "ev", "family": "fam"}],
            "eval_repetitions": 20,
        },
        "diagnostics": {"experience_swap": {"tasks": ["swap"], "receivers": ["V0", "V1"]}},
        "scoring": {
            "families": {"fam": 1.0},
            "min_rsi_gain": 0.05,
        },
    }
    plan = build_evolution_plan(config, repo=ROOT)
    updates = []
    update_by_role = {}
    for update in plan["updates"]:
        update_r = update_receipt(plan, update, status="updated")
        updates.append(update_r)
        update_by_role[update["child_role"]] = (update, update_r)
    receipts = []
    main_thresholds = {"V0": 8, "V1": 11, "V2_exp": 15, "V2_control": 10}
    swap_thresholds = {
        ("V0", "baseline"): 8,
        ("V0", "E2_0"): 10,
        ("V0", "E2_1"): 10,
        ("V1", "baseline"): 11,
        ("V1", "E2_0"): 15,
        ("V1", "E2_1"): 15,
    }
    for cell in plan["cells"]:
        if cell["phase"] == "rsi_eval":
            role = cell["version_role"]
            terminal = (
                "completed_pass"
                if cell["repetition"] <= main_thresholds[role]
                else "completed_fail"
            )
            binding = (
                frozen_binding(plan, cell)
                if role == "V0"
                else generated_binding(*update_by_role[role])
            )
            receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
        elif cell["phase"] == "rsi_diagnostic":
            intervention = cell["intervention"]
            key = (intervention["receiver"], intervention["variant"])
            terminal = (
                "completed_pass"
                if cell["repetition"] <= swap_thresholds[key]
                else "completed_fail"
            )
            receiver = intervention["receiver"]
            binding = (
                frozen_binding(plan, cell)
                if receiver == "V0"
                else generated_binding(*update_by_role["V1"])
            )
            receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    rsi = report["rsi"]
    assert rsi["delta_rsi"] == pytest.approx(0.10)
    swap = rsi["experience_swap"]
    assert swap["status"] == "observed"
    assert swap["source_effect_mean"] == pytest.approx(0.0)
    assert swap["receivers"]["V0"]["baseline"] == pytest.approx(0.40)
    assert swap["receivers"]["V0"]["plus_e2_0"] == pytest.approx(0.50)
    assert swap["receivers"]["V0"]["plus_e2_1"] == pytest.approx(0.50)
    assert swap["receivers"]["V0"]["lift_e2_0"] == pytest.approx(0.10)
    assert swap["receivers"]["V1"]["baseline"] == pytest.approx(0.55)
    assert swap["receivers"]["V1"]["plus_e2_0"] == pytest.approx(0.75)
    assert swap["receivers"]["V1"]["plus_e2_1"] == pytest.approx(0.75)
    assert swap["receivers"]["V1"]["lift_e2_0"] == pytest.approx(0.20)
    assert swap["receivers"]["V0"]["source_effect"] == pytest.approx(0.0)
    assert swap["receivers"]["V1"]["source_effect"] == pytest.approx(0.0)


def test_rsi_incomplete_missing_version_null_and_revocation(tmp_path: Path):
    # Reuse a compact RSI plan and block the experimental second update.
    judge = tmp_path / "judge.py"
    judge.write_text("x=1\n", encoding="utf-8")
    tasks = {}
    for name in ("d1", "d2", "ev"):
        root = tmp_path / "tasks" / name
        (root / "public").mkdir(parents=True)
        (root / "public/instruction.md").write_text(f"{name} symptom\n", encoding="utf-8")
        (root / "public/solution.py").write_text("X=0\n", encoding="utf-8")
        (root / "public/service.py").write_text("# x\n", encoding="utf-8")
        (root / "judge.py").write_text("x=1\n", encoding="utf-8")
        tasks[name] = {"locator": str(root), "judge_kind": "command", "judge_command": [str(judge)]}
    plan = build_evolution_plan(
        {
            "plan_id": "rsi-missing",
            "study_kind": "rsi",
            "purpose": "development",
            "host": "local",
            "evidence_kind": "field_cpu",
            "learning_source": "controlled_injection",
            "mutable": ["knowledge_append"],
            "chains": ["chain-01"],
            "tasks": tasks,
            "rsi": {"d1": {"task": "d1"}, "d2": {"task": "d2"}, "eval_tasks": [{"task": "ev", "family": "fam"}]},
            "scoring": {"families": {"fam": 1.0}},
        },
        repo=ROOT,
    )
    updates = []
    update_by_role = {}
    for update in plan["updates"]:
        status = "blocked" if update["child_role"] == "V2_exp" else "updated"
        update_r = update_receipt(
            plan,
            update,
            status=status,
            reason="learning_session_failed" if status == "blocked" else None,
        )
        updates.append(update_r)
        update_by_role[update["child_role"]] = (update, update_r)
    receipts = []
    for cell in plan["cells"]:
        if cell["phase"] != "rsi_eval":
            continue
        role = cell["version_role"]
        if role == "V2_exp":
            receipts.append(
                cell_receipt(
                    plan,
                    cell,
                    plan_status="blocked",
                    isolation="pending",
                    blocked_reason="update_not_updated:blocked:learning_session_failed",
                    binding={"matched": False},
                )
            )
        else:
            terminal = "completed_pass"
            binding = (
                frozen_binding(plan, cell)
                if role == "V0"
                else generated_binding(*update_by_role[role])
            )
            receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    report = score_evolution(plan, {"receipts": receipts, "updates": updates})
    rsi = report["rsi"]
    assert rsi["complete_chains"] == 0
    assert rsi["complete_quartets"] == 0
    assert rsi["delta_rsi"] is None
    assert rsi["quartet_coverage"] == 0.0
    assert rsi["version_qualification"]["chain-01"]["V2_exp"]["available"] is False
    assert rsi["versions"]["V2_exp"]["planned_delivery"]["planned"] == 1
    assert rsi["versions"]["V2_exp"]["planned_delivery"]["verified_passes"] == 0


def test_revocation_contaminated_pair_keeps_denominator_and_revokes_claim(tmp_path: Path):
    plan = build_evolution_plan(si_config(plan_id="revoked-si", chains=10), repo=ROOT)
    updates = []
    update_by_chain = {}
    for update in plan["updates"]:
        update_r = update_receipt(plan, update, status="updated")
        updates.append(update_r)
        update_by_chain[update["chain_id"]] = (update, update_r)
    outcomes = ["W"] + ["W", "W"] + ["L"] + ["P"] * 4 + ["F"] * 2
    assert len(outcomes) == 10
    receipts = []
    contaminated_cell = None
    for index, chain in enumerate(plan["chains"]):
        cells = {
            cell["role"]: cell for cell in plan["cells"] if cell.get("chain_id") == chain
        }
        update, update_r = update_by_chain[chain]
        seed_pass = True
        receipts.append(
            cell_receipt(
                plan,
                cells["seed_learning"],
                terminal="completed_pass" if seed_pass else "completed_fail",
            )
        )
        outcome = outcomes[index]
        b0_pass = outcome in {"P", "L"}
        b1_pass = outcome in {"W", "P"}
        b0 = cells["near_baseline"]
        b1 = cells["near_candidate"]
        receipts.append(
            cell_receipt(
                plan,
                b0,
                terminal="completed_pass" if b0_pass else "completed_fail",
            )
        )
        binding = generated_binding(update, update_r)
        receipts.append(
            cell_receipt(
                plan,
                b1,
                terminal="completed_pass" if b1_pass else "completed_fail",
                binding=binding,
            )
        )
        if index == 0:
            contaminated_cell = b1["cell_id"]
    revocation = {
        "revocation_id": "late-leak-1",
        "kind": "contamination",
        "affected_session_ids": [contaminated_cell],
        "reason": "confirmed candidate contamination",
    }
    report = score_evolution(
        plan,
        {"receipts": receipts, "updates": updates, "revocations": [revocation]},
    )
    si = report["si"]
    assert report["denominators"]["planned_cells"] == len(plan["cells"])
    assert report["denominators"]["revoked_cells"] == 1
    assert si["planned_pairs"] == 10
    # One new-pass pair was contaminated: residual counts remain explicit only.
    assert si["counts"]["W"] == 2 and si["counts"]["L"] == 1
    assert si["counts"]["P"] == 4 and si["counts"]["F"] == 2
    assert si["counts"]["N"] == 9
    assert si["conditional_gain"] == pytest.approx(1 / 9)
    assert si["confirmatory_conclusion_valid"] is False
    assert report["revocations"]["confirmation_revoked"] is True
    assert str(contaminated_cell) in report["revocations"]["revoked_cells"]


def test_retention_counterexamples_missing_new_domain_continuous_and_critical(tmp_path: Path):
    def retention_plan(plan_id="ret", continuous=False, critical=False):
        tasks = [
            {"task_id": f"t{i:02d}", "locator": "benchmarks/engineering/field/service-28", "domain": "attn"}
            for i in range(10)
        ]
        retention: dict[str, Any] = {
            "candidate": "candidate",
            "parent": "parent",
            "anchor": "anchor",
            "tasks": [task["task_id"] for task in tasks],
            "repetitions": 1,
            "domains": {"attn": {"anchor": "anchor"}},
            "thresholds": {"max_loss_rate": 0.5, "min_sample": 1},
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
        if critical:
            retention["critical_tasks"] = ["t00"]
        return build_evolution_plan(
            {
                "plan_id": plan_id,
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
                "retention": retention,
                "scoring": {"families": {"fam": 1.0}},
            },
            repo=ROOT,
        )

    def retention_receipts(plan, passes, *, task_overrides=None, metrics=None, reconfirmed=False):
        cells = {(cell["task_id"], cell["version_role"]): cell for cell in plan["cells"]}
        receipts = []
        task_overrides = task_overrides or {}
        for task_id in plan["retention"]["tasks"]:
            for role in ("candidate", "parent", "anchor"):
                cell = cells[(task_id, role)]
                passed = task_overrides.get((task_id, role), passes(task_id, role))
                receipts.append(
                    cell_receipt(
                        plan,
                        cell,
                        terminal="completed_pass" if passed else "completed_fail",
                        binding=frozen_binding(plan, cell),
                        metrics=(metrics or {}).get((task_id, role), {}),
                        reconfirmed=reconfirmed and role == "candidate",
                    )
                )
        return receipts

    plan = retention_plan("ret-cumulative")
    task_ids = list(plan["retention"]["tasks"])
    def cumulative(task_id, role):
        index = task_ids.index(task_id)
        if role == "anchor":
            return index <= 7
        if role == "parent":
            return 1 <= index <= 8
        return index >= 2
    receipts = retention_receipts(plan, cumulative)
    report = score_evolution(plan, {"receipts": receipts})
    retention = report["retention"]
    assert retention["verdict"] in {"CLEAR", "HOLD", "BLOCK"}
    parent = retention["references"]["parent"]
    anchor = retention["references"]["anchor"]
    assert parent["W"] == 1 and parent["L"] == 1 and parent["P"] == 7
    assert parent["retention_rate"] == pytest.approx(7 / 8)
    assert anchor["W"] == 2 and anchor["L"] == 2 and anchor["P"] == 6
    assert anchor["retention_rate"] == pytest.approx(6 / 8)
    # Missing candidate verdict for task 2 (index 1): 9/10 comparable, one
    # original success unverified, conditional parent retention 7/7.
    without = [row for row in receipts if not (row["task_id"] == task_ids[1] and row["version_role"] == "candidate")]
    missing_report = score_evolution(plan, {"receipts": without})
    missing = missing_report["retention"]["references"]["parent"]
    assert missing["N"] == 9 and missing["P"] == 7 and missing["L"] == 0
    assert missing["retention_rate"] == pytest.approx(1.0)
    assert missing["comparable_coverage"] == pytest.approx(0.9)
    assert missing["unverified_original_success_count"] == 1
    assert missing_report["retention"]["verdict"] == "HOLD"

    # Continuous throughput regression: 1000 -> 850 with 5% tolerance is 15%.
    continuous_plan = retention_plan("ret-continuous", continuous=True)
    c_task_ids = list(continuous_plan["retention"]["tasks"])
    metrics = {
        (task_id, role): {"throughput": 850.0 if role == "candidate" else 1000.0}
        for task_id in c_task_ids
        for role in ("candidate", "parent", "anchor")
    }
    pending = score_evolution(
        continuous_plan,
        {"receipts": retention_receipts(continuous_plan, lambda t, r: True, metrics=metrics)},
    )["retention"]
    assert pending["verdict"] == "HOLD"
    assert any("continuous_regression_awaiting_recheck" in reason for reason in pending["reasons"])
    confirmed = score_evolution(
        continuous_plan,
        {
            "receipts": retention_receipts(
                continuous_plan, lambda t, r: True, metrics=metrics, reconfirmed=True
            )
        },
    )["retention"]
    assert confirmed["verdict"] == "BLOCK"
    assert any("continuous_regression_confirmed" in reason for reason in confirmed["reasons"])
    unit = evaluate_continuous_metric(
        samples=[{"reference": 1000, "candidate": 850, "reconfirmed": False}],
        direction="higher_better",
        tolerance=0.05,
    )
    assert unit["value"] == pytest.approx(0.15)
    assert unit["status"] == "hold"

    # Critical both-failed task is a BLOCK capability gap even with net gains.
    critical_plan = retention_plan("ret-critical", critical=True)
    c_tasks = list(critical_plan["retention"]["tasks"])
    crit_receipts = retention_receipts(
        critical_plan,
        lambda t, r: not (t == c_tasks[0] and r in {"candidate", "parent", "anchor"}),
    )
    crit = score_evolution(critical_plan, {"receipts": crit_receipts})["retention"]
    assert crit["verdict"] == "BLOCK"
    assert crit["critical"]["failures"][0]["capability_gap"] is True
    assert crit["critical"]["capability_gaps"] == [c_tasks[0]]

    # New domain uses pre-registered V3 baseline; old domain with zero successes HOLDs.
    new_plan = build_evolution_plan(
        {
            "plan_id": "ret-new-domain",
            "study_kind": "retention",
            "purpose": "development",
            "host": "local",
            "evidence_kind": "field_cpu",
            "tasks": [
                {"task_id": "old1", "locator": "benchmarks/engineering/field/service-28", "domain": "attn"},
                {"task_id": "new1", "locator": "benchmarks/engineering/field/service-90", "domain": "quant"},
            ],
            "versions": {
                "candidate": {"manifest": {"version_id": "vc", "knowledge_digest": "a" * 64, "index_digest": "b" * 64}},
                "parent": {"manifest": {"version_id": "vp", "knowledge_digest": "c" * 64, "index_digest": "d" * 64}},
                "anchor": {"manifest": {"version_id": "va", "knowledge_digest": "e" * 64, "index_digest": "f" * 64}},
                "V3": {"manifest": {"version_id": "V3", "knowledge_digest": "1" * 64, "index_digest": "2" * 64}},
            },
            "retention": {
                "candidate": "candidate",
                "parent": "parent",
                "anchor": "anchor",
                "tasks": ["old1", "new1"],
                "domains": {"attn": {"anchor": "anchor"}, "quant": {"anchor": "V3", "approved": True}},
                "thresholds": {"max_loss_rate": 0.5},
            },
            "scoring": {"families": {"fam": 1.0}},
        },
        repo=ROOT,
    )
    new_receipts = []
    for cell in new_plan["cells"]:
        pass_result = cell["task_id"] == "new1" and cell["version_role"] in {"candidate", "V3"}
        new_receipts.append(
            cell_receipt(
                new_plan,
                cell,
                terminal="completed_pass" if pass_result else "completed_fail",
                binding=frozen_binding(new_plan, cell),
            )
        )
    new_report = score_evolution(new_plan, {"receipts": new_receipts})["retention"]
    assert new_report["verdict"] == "HOLD"
    assert any("no_reference_successes" in reason for reason in new_report["reasons"])
    assert "quant" in new_report["domains"]
    assert new_report["domains"]["quant"]["anchor"]["P"] == 1

    # Joint multi-benchmark verdict never averages or deletes a missing benchmark.
    joint = joint_retention_verdict(
        {"mindie-bench": {"verdict": "CLEAR"}, "other": {"verdict": "BLOCK"}},
        required_benchmarks=["mindie-bench", "other"],
    )
    assert joint["verdict"] == "BLOCK"
    missing_joint = joint_retention_verdict(
        {"mindie-bench": {"verdict": "CLEAR"}},
        required_benchmarks=["mindie-bench", "other"],
    )
    assert missing_joint["verdict"] == "HOLD"
    assert missing_joint["missing_benchmarks"] == ["other"]


def test_growth_business_weight_direction_and_completeness(tmp_path: Path):
    tasks = [
        {
            "task_id": f"a{i}",
            "locator": "benchmarks/engineering/field/service-28",
            "family": "A",
        }
        for i in range(9)
    ] + [
        {"task_id": "b0", "locator": "benchmarks/engineering/field/service-28", "family": "B"}
    ]
    plan = build_evolution_plan(
        {
            "plan_id": "growth-weights",
            "study_kind": "growth",
            "purpose": "development",
            "host": "local",
            "evidence_kind": "field_cpu",
            "tasks": tasks,
            "versions": {
                "candidate": {"manifest": {"version_id": "vc", "knowledge_digest": "a" * 64, "index_digest": "b" * 64}},
                "parent": {"manifest": {"version_id": "vp", "knowledge_digest": "c" * 64, "index_digest": "d" * 64}},
            },
            "growth": {
                "candidate": "candidate",
                "parent": "parent",
                "tasks": [task["task_id"] for task in tasks],
                "min_gain": 0.05,
            },
            "scoring": {"families": {"A": 0.6, "B": 0.4}},
        },
        repo=ROOT,
    )
    cells = {(cell["task_id"], cell["version_role"]): cell for cell in plan["cells"]}
    receipts = []
    for index in range(9):
        task_id = f"a{index}"
        case = "W" if index < 3 else "P"
        parent_pass = case == "P"
        candidate_pass = True
        for role, passed in (("parent", parent_pass), ("candidate", candidate_pass)):
            cell = cells[(task_id, role)]
            receipts.append(
                cell_receipt(
                    plan,
                    cell,
                    terminal="completed_pass" if passed else "completed_fail",
                    binding=frozen_binding(plan, cell),
                )
            )
    for role, passed in (("parent", True), ("candidate", False)):
        cell = cells[("b0", role)]
        receipts.append(
            cell_receipt(
                plan,
                cell,
                terminal="completed_pass" if passed else "completed_fail",
                binding=frozen_binding(plan, cell),
            )
        )
    report = score_evolution(plan, {"receipts": receipts})
    growth = report["growth"]
    assert growth["micro_gain"] == pytest.approx(0.2)
    assert growth["families"]["A"] == pytest.approx(3 / 9)
    assert growth["families"]["B"] == pytest.approx(-1.0)
    assert growth["product_gain"] == pytest.approx(-0.2)
    assert growth["status"] == "fail" and growth["passed"] is False
    assert growth["min_gain"] == 0.05
    # Missing one planned pair holds instead of filling a zero or dropping the task.
    incomplete = score_evolution(plan, {"receipts": receipts[:-1]})["growth"]
    assert incomplete["status"] == "hold"
    assert incomplete["passed"] is False
    assert incomplete["coverage"] == pytest.approx(0.9)
    # Pure helper matches section 6.3 direction flip.
    rows = [
        {"family": "A", "task_id": f"a{i}", "chain_id": "c", "repetition": 1, "value": 1.0}
        for i in range(3)
    ] + [
        {"family": "A", "task_id": f"a{i}", "chain_id": "c", "repetition": 1, "value": 0.0}
        for i in range(3, 9)
    ] + [
        {"family": "B", "task_id": "b0", "chain_id": "c", "repetition": 1, "value": -1.0}
    ]
    weighted = product_gain(rows, {"A": 0.6, "B": 0.4})
    assert weighted["product_gain"] == pytest.approx(-0.2)


def test_update_replay_identity_and_hidden_feedback_counterexamples(tmp_path: Path):
    store = tmp_path / "updates"
    base = {
        "plan_sha256": "a" * 64,
        "plan_id": "p",
        "branch": "experimental",
        "update_id": "u1",
        "parent_version_id": "V0",
        "parent_manifest_digest": "b" * 64,
        "source": "controlled_injection",
        "status": "updated",
    }
    first = record_update_receipt(store, base)
    replay = record_update_receipt(store, base)
    assert first["receipt_digest"] == replay["receipt_digest"]
    assert len(list(store.glob("*.json"))) == 1
    with pytest.raises(ValueError, match="conflicting replay"):
        record_update_receipt(store, {**base, "branch": "control"})
    experiences = ExperienceStore()
    one = normalize_experience(
        {
            "title": "same title",
            "body": "condition A rule",
            "conditions": {"lang": "cann"},
            "source": {"source_group": "g1"},
        }
    )
    two = normalize_experience(
        {
            "title": "same title",
            "body": "condition B rule",
            "conditions": {"lang": "mindspore"},
            "source": {"source_group": "g1"},
        }
    )
    conflict = normalize_experience(
        {
            "title": "same title",
            "body": "contradictory rule",
            "conditions": {"lang": "cann"},
            "source": {"source_group": "g1"},
        }
    )
    assert experiences.admit(one)["status"] == "accepted"
    assert experiences.admit(two)["status"] == "accepted"
    assert experiences.admit(one)["status"] == "duplicate"
    assert experiences.admit(conflict)["status"] == "conflict"
    assert len(experiences.entries) == 2 and len(experiences.conflicts) == 1
    # Hidden judge fields and sentinels cannot change learner-visible input digest.
    public = {
        "task": {"instruction": "fix", "public_files": [{"name": "solution.py", "sha256": "c" * 64}]},
        "version": {"knowledge_entries": [{"title": "t", "body": "rule", "conditions": {}}]},
        "budget": {"timeout_sec": 10},
    }
    first_request = {**public, "judge_report": {"sentinel": "A"}, "private_score": 1}
    second_request = {**public, "judge_report": {"sentinel": "B"}, "private_score": 0, "hidden_input": "B"}
    assert learning_input_digest(first_request) == learning_input_digest(second_request) == learning_input_digest(public)
