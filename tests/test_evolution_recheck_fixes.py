"""Positive/negative regressions from the independent P0 recheck."""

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
    generated_binding,
    sign_receipt,
    sign_update,
    update_receipt,
)

from mindie_bench.evaluation.evolution_exposure import (
    reserve_exposure,
    validate_exposure,
)
from mindie_bench.evaluation.evolution_plan import (
    PlanValidationError,
    build_evolution_plan,
    plan_semantic_digest,
    write_plan,
)
from mindie_bench.evaluation.evolution_protocol import (
    STAGE_CLOSURE_SCHEMA,
    IsolationEvidence,
    canonical_digest,
    load_update_receipts,
    record_update_receipt,
)
from mindie_bench.runner.evolution_runtime import runtime_environment_digest
from mindie_bench.runner.evolution_study import (
    EvolutionRunner,
    StageClosureDrift,
    run_evolution_plan,
)
from mindie_bench.scorer.evolution import score_evolution

ROOT = Path(__file__).resolve().parents[1]
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
_FIELD_LOCATORS = [
    "benchmarks/engineering/field/service-28",
    "benchmarks/engineering/field/service-90",
    "benchmarks/engineering/field/service-16",
    "benchmarks/engineering/field/service-17",
    "benchmarks/engineering/field/service-41",
    "benchmarks/engineering/field/service-33",
    "benchmarks/engineering/field/service-44",
    "benchmarks/engineering/field/service-55",
    "benchmarks/engineering/field/service-62",
    "benchmarks/engineering/field/service-39",
]


def si_config(plan_id: str, **overrides: Any) -> dict[str, Any]:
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
            "a": {
                "locator": "benchmarks/engineering/field/service-28",
                "source_group": "sa",
            },
            "b": {
                "locator": "benchmarks/engineering/field/service-90",
                "source_group": "sb",
            },
        },
        "pairs": [
            {"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"}
        ],
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    return config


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
            "d1": {
                "locator": "benchmarks/engineering/field/service-28",
                "source_group": "d1",
            },
            "d2": {
                "locator": "benchmarks/engineering/field/service-90",
                "source_group": "d2",
            },
            "ev": {
                "locator": "benchmarks/engineering/field/service-16",
                "source_group": "ev",
            },
        },
        "rsi": {
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": [{"task": "ev", "family": "fam"}],
            "eval_repetitions": 1,
        },
        "scoring": {"families": {"fam": 1.0}},
    }
    config.update(overrides)
    return config


def explicit_si_config(
    plan_id: str,
    *,
    pairs_n: int = 3,
    confidence: float = 0.2,
    chains: int | list[str] = 1,
    min_si_gain: float = 0.3,
    min_e2e_gain: float = 0.0,
    non_inferiority: float | None = None,
    interval_calibrated: bool | None = True,
    shared_base: bool = False,
    related: bool = False,
    implicit: bool = False,
    pair_families: list[str] | None = None,
) -> dict[str, Any]:
    """Build an SI plan with explicit independent source families.

    Interval calibration is registered explicitly by default (RFC 8.1); pass
    ``interval_calibrated=None`` to leave the declaration out of the plan.
    """
    families = pair_families or [f"f{index + 1}" for index in range(pairs_n)]
    tasks: dict[str, dict[str, Any]] = {}
    pairs: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    if shared_base:
        tasks["a1"] = {
            "locator": _FIELD_LOCATORS[0],
            "source_group": "sa1",
        }
    for index in range(pairs_n):
        pair_id = f"p{index + 1}"
        if shared_base:
            base_task = "a1"
        else:
            base_task = f"a{index + 1}"
            tasks[base_task] = {
                "locator": _FIELD_LOCATORS[2 * index],
                "source_group": f"sa{index + 1}",
            }
        near_task = f"b{index + 1}"
        tasks[near_task] = {
            "locator": _FIELD_LOCATORS[
                index + 1 if shared_base else 2 * index + 1
            ],
            "source_group": f"sb{index + 1}",
        }
        pairs.append(
            {
                "pair_id": pair_id,
                "base": base_task,
                "near_dev": near_task,
                "family": families[index],
            }
        )
    if not implicit:
        if shared_base:
            sources.append(
                {
                    "source_id": "sa1",
                    "task_family": "fa1",
                    "task_ids": ["a1"],
                    "purpose": "learn",
                    "exposure_cap": 1,
                    "lineage_resolved": True,
                }
            )
        for index in range(pairs_n):
            if not shared_base:
                sources.append(
                    {
                        "source_id": f"sa{index + 1}",
                        "task_family": f"fa{index + 1}",
                        "task_ids": [f"a{index + 1}"],
                        "purpose": "learn",
                        "exposure_cap": 1,
                        "lineage_resolved": True,
                    }
                )
            related_ids = ["sb1"] if related and index == 1 else []
            sources.append(
                {
                    "source_id": f"sb{index + 1}",
                    "task_family": f"fb{index + 1}",
                    "task_ids": [f"b{index + 1}"],
                    "purpose": "migration",
                    "exposure_cap": 1,
                    "lineage_resolved": True,
                    "related_asset_ids": related_ids,
                }
            )
    distinct_families = sorted(set(families))
    weights = {family: 1.0 / len(distinct_families) for family in distinct_families}
    scoring: dict[str, Any] = {
        "families": weights,
        "min_si_gain": min_si_gain,
        "min_e2e_gain": min_e2e_gain,
        "confidence": confidence,
    }
    if non_inferiority is not None:
        scoring["non_inferiority"] = non_inferiority
    if interval_calibrated is not None:
        scoring["interval_calibrated"] = interval_calibrated
    config: dict[str, Any] = {
        "plan_id": plan_id,
        "study_kind": "si",
        "purpose": "research",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": chains,
        "eval_repetitions": 1,
        "session_timeout_sec": 30,
        "tasks": tasks,
        "pairs": pairs,
        "scoring": scoring,
    }
    if not implicit:
        config["sources"] = sources
    return config


def explicit_rsi_config(
    plan_id: str,
    *,
    eval_n: int = 3,
    confidence: float = 0.2,
    min_rsi_gain: float = 0.2,
    min_strategy_gain: float = 0.2,
    claim_mode: str = "standard",
    interval_calibrated: bool | None = True,
    non_inferiority: float | None = None,
    related: bool = False,
    implicit: bool = False,
) -> dict[str, Any]:
    """Build an RSI plan with explicit independent evaluation source families.

    Interval calibration is registered explicitly by default (RFC 8.1); pass
    ``interval_calibrated=None`` to leave the declaration out of the plan.
    """
    tasks: dict[str, dict[str, Any]] = {
        "d1": {
            "locator": _FIELD_LOCATORS[0],
            "source_group": "d1",
        },
        "d2": {
            "locator": _FIELD_LOCATORS[1],
            "source_group": "d2",
        },
    }
    sources: list[dict[str, Any]] = [
        {
            "source_id": "d1",
            "task_family": "fd1",
            "task_ids": ["d1"],
            "purpose": "rsi_d1",
            "exposure_cap": 1,
            "lineage_resolved": True,
        },
        {
            "source_id": "d2",
            "task_family": "fd2",
            "task_ids": ["d2"],
            "purpose": "rsi_d2",
            "exposure_cap": 1,
            "lineage_resolved": True,
        },
    ]
    eval_tasks: list[dict[str, Any]] = []
    for index in range(eval_n):
        task_id = f"ev{index + 1}"
        tasks[task_id] = {
            "locator": _FIELD_LOCATORS[index + 2],
            "source_group": f"se{index + 1}",
        }
        eval_tasks.append({"task": task_id, "family": f"f{index + 1}"})
        sources.append(
            {
                "source_id": f"se{index + 1}",
                "task_family": f"fe{index + 1}",
                "task_ids": [task_id],
                "purpose": "rsi_eval",
                "exposure_cap": 1,
                "lineage_resolved": True,
                "related_asset_ids": ["se1"] if related and index == 1 else [],
            }
        )
    scoring: dict[str, Any] = {
        "families": {f"f{index + 1}": 1.0 / eval_n for index in range(eval_n)},
        "min_rsi_gain": min_rsi_gain,
        "min_strategy_gain": min_strategy_gain,
        "claim_mode": claim_mode,
        "confidence": confidence,
    }
    if non_inferiority is not None:
        scoring["non_inferiority"] = non_inferiority
    if interval_calibrated is not None:
        scoring["interval_calibrated"] = interval_calibrated
    config: dict[str, Any] = {
        "plan_id": plan_id,
        "study_kind": "rsi",
        "purpose": "research",
        "host": "local",
        "evidence_kind": "field_cpu",
        "learning_source": "controlled_injection",
        "mutable": ["knowledge_append"],
        "chains": ["chain-01"],
        "session_timeout_sec": 30,
        "tasks": tasks,
        "rsi": {
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": eval_tasks,
            "eval_repetitions": 1,
        },
        "scoring": scoring,
    }
    if not implicit:
        config["sources"] = sources
    return config


def rsi_stage_closure(
    plan: dict[str, Any], updates: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build a complete stage closure matching the plan's generated versions."""
    by_id = {item["update_id"]: item for item in updates}
    versions: dict[str, dict[str, Any]] = {}
    for chain in plan["chains"]:
        chain_versions: dict[str, Any] = {
            "V0": {
                "available": True,
                "manifest_digest": plan["versions"]["V0"]["manifest_digest"],
            }
        }
        for role in ("V1", "V2_exp", "V2_control"):
            spec = next(
                item
                for item in plan["updates"]
                if item.get("chain_id") == chain and item["child_role"] == role
            )
            chain_versions[role] = {
                "available": True,
                "manifest_digest": by_id[spec["update_id"]][
                    "child_manifest_digest"
                ],
            }
        versions[chain] = chain_versions
    return {
        "schema_version": STAGE_CLOSURE_SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "sequence": 999,
        "all_learning_settled": True,
        "versions": versions,
    }


def build_updates(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    updates: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for spec in plan["updates"]:
        receipt = update_receipt(plan, spec, status="updated")
        updates.append(receipt)
        by_id[spec["update_id"]] = receipt
    return updates, by_id


def si_receipts(
    plan: dict[str, Any],
    *,
    seed_pass: bool = True,
    baseline_pass: bool = False,
    candidate_pass: bool = True,
    pair_candidate_pass: dict[str, bool] | None = None,
    cell_terminal: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    updates, by_id = build_updates(plan)
    receipts: list[dict[str, Any]] = []
    for cell in plan["cells"]:
        role = cell["role"]
        if role == "seed_learning":
            terminal = "completed_pass" if seed_pass else "completed_fail"
        elif role in {"near_baseline", "self_baseline"}:
            terminal = "completed_pass" if baseline_pass else "completed_fail"
        else:
            pair_id = cell.get("pair_id")
            passed = (
                pair_candidate_pass.get(pair_id, candidate_pass)
                if pair_candidate_pass is not None
                else candidate_pass
            )
            terminal = "completed_pass" if passed else "completed_fail"
        if cell_terminal is not None and cell["cell_id"] in cell_terminal:
            terminal = cell_terminal[cell["cell_id"]]
        version = plan["versions"][cell["version_role"]]
        binding = None
        if version["generated"]:
            spec = next(
                update
                for update in plan["updates"]
                if update["update_id"] == cell.get("requires_update")
            )
            binding = generated_binding(spec, by_id[spec["update_id"]])
        receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    return receipts, updates


def rsi_receipts(
    plan: dict[str, Any],
    *,
    eval_outcomes: dict[tuple[str, str, str], bool] | None = None,
    include_cells: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    updates, by_id = build_updates(plan)
    by_role: dict[tuple[str | None, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for spec in plan["updates"]:
        by_role[(spec.get("chain_id"), spec["child_role"])] = (
            spec,
            by_id[spec["update_id"]],
        )
    receipts: list[dict[str, Any]] = []
    for cell in plan["cells"]:
        if include_cells is not None and cell["cell_id"] not in include_cells:
            continue
        role = cell["version_role"]
        binding = None
        if role != "V0":
            spec, update_r = by_role[(cell.get("chain_id"), role)]
            binding = generated_binding(spec, update_r)
        if cell["phase"] in {"rsi_d1", "rsi_d2"}:
            terminal = "completed_pass"
        else:
            key = (cell.get("chain_id") or "", cell["task_id"], role)
            passed = (eval_outcomes or {}).get(key, True)
            terminal = "completed_pass" if passed else "completed_fail"
        receipts.append(cell_receipt(plan, cell, terminal=terminal, binding=binding))
    return receipts, updates


_CALIBRATION_ALIASES = ("interval_calibrated", "calibrated", "calibration")
_RSI_ROLES = ("V0", "V1", "V2_exp", "V2_control")
_STRATEGY_OUTCOMES = {"ev1": (0, 0, 1, 0), "ev2": (0, 0, 1, 0), "ev3": (0, 0, 0, 0)}
_STANDARD_OUTCOMES = {"ev1": (0, 1, 1, 0), "ev2": (0, 1, 1, 0), "ev3": (0, 0, 1, 0)}
_SI_OUTCOMES = {"p1": True, "p2": True, "p3": False}
# Scoring declarations that never state an explicit true (RFC 8.1).
_UNCALIBRATED_DECLARATIONS: tuple[dict[str, Any], ...] = (
    {},
    {"interval_calibrated": None},
    {"interval_calibrated": {}},
    {"interval_calibrated": False},
)
_UNCALIBRATED_IDS = ["undeclared", "null", "empty-object", "false"]


def with_calibration(config: dict[str, Any], **aliases: Any) -> dict[str, Any]:
    """Return a deep copy of ``config`` whose scoring block carries only ``aliases``."""
    replaced = copy.deepcopy(config)
    replaced["scoring"] = {
        key: value
        for key, value in replaced["scoring"].items()
        if key not in _CALIBRATION_ALIASES
    }
    replaced["scoring"].update(aliases)
    return replaced


def scoring_calibration(**changes: Any) -> Callable[[dict[str, Any]], None]:
    """Return a frozen-plan edit that replaces every calibration alias with ``changes``."""

    def edit(plan: dict[str, Any]) -> None:
        scoring = plan["scoring"]
        for key in _CALIBRATION_ALIASES:
            scoring.pop(key, None)
        scoring.update(changes)

    return edit


def _top_level_calibration(plan: dict[str, Any]) -> None:
    """Move the declaration to the legacy top-level ``interval_calibrated`` key."""
    plan["scoring"].pop("interval_calibrated")
    plan["interval_calibrated"] = True


def _top_level_calibration_conflict(plan: dict[str, Any]) -> None:
    """Declare ``false`` in the scoring block while the top-level key says ``true``."""
    plan["scoring"]["interval_calibrated"] = False
    plan["interval_calibrated"] = True


PlanEdit = Callable[[dict[str, Any]], None]
# Frozen-plan shapes that direct scoring must treat as uncalibrated.
_LEGACY_CALIBRATION_EDITS: tuple[tuple[str, PlanEdit], ...] = (
    ("missing", scoring_calibration()),  # legacy plan: the key was never registered
    ("null", scoring_calibration(interval_calibrated=None)),
    ("empty-object", scoring_calibration(interval_calibrated={})),
    ("object-without-flag", scoring_calibration(calibration={"calibrated": None})),
    ("string-truthy", scoring_calibration(interval_calibrated="true")),
    ("numeric-truthy", scoring_calibration(interval_calibrated=1)),
    (
        "conflicting-aliases",
        scoring_calibration(interval_calibrated=False, calibrated=True),
    ),
    (
        "conflicting-object",
        scoring_calibration(interval_calibrated=True, calibration={"calibrated": False}),
    ),
)
# Supported aliases and the legacy top-level key that still declare calibration.
_DECLARING_CALIBRATION_EDITS: tuple[tuple[str, PlanEdit], ...] = (
    ("calibrated-alias", scoring_calibration(calibrated=True)),
    ("calibration-object", scoring_calibration(calibration={"calibrated": True})),
    ("top-level-key", _top_level_calibration),
)


def refreeze_plan(plan: dict[str, Any], edit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Deep-copy ``plan``, apply ``edit`` to its frozen shape and rebind its digest."""
    edited = copy.deepcopy(plan)
    edit(edited)
    digest = plan_semantic_digest(edited)
    edited["plan_sha256"] = digest
    edited["plan_digest"] = digest
    return edited


def undeclared_plan(config: dict[str, Any], aliases: dict[str, Any]) -> dict[str, Any]:
    """Freeze ``config`` with ``aliases`` as its only, never-true declaration."""
    plan = build_evolution_plan(with_calibration(config, **aliases), repo=ROOT)
    assert plan["scoring"]["interval_calibrated"] is False
    return plan


def calibrated_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Freeze ``config`` with an explicit ``interval_calibrated: true`` declaration."""
    plan = build_evolution_plan(with_calibration(config, interval_calibrated=True), repo=ROOT)
    assert plan["scoring"]["interval_calibrated"] is True
    return plan


def three_family_si_config(plan_id: str) -> dict[str, Any]:
    """Build an undeclared SI config whose outcomes would support every conclusion."""
    return explicit_si_config(
        plan_id,
        pairs_n=3,
        confidence=0.2,
        min_si_gain=0.3,
        non_inferiority=0.5,
        interval_calibrated=None,
    )


def strategy_rsi_config(plan_id: str) -> dict[str, Any]:
    """Build an undeclared RSI config judged by the learning-strategy criterion."""
    return explicit_rsi_config(
        plan_id,
        confidence=0.2,
        min_rsi_gain=0.3,
        min_strategy_gain=0.3,
        claim_mode="strategy",
        non_inferiority=0.1,
        interval_calibrated=None,
    )


def standard_rsi_config(plan_id: str) -> dict[str, Any]:
    """Build an undeclared RSI config judged by the standard delta-RSI criterion."""
    return explicit_rsi_config(
        plan_id,
        confidence=0.2,
        min_rsi_gain=0.2,
        claim_mode="standard",
        non_inferiority=0.1,
        interval_calibrated=None,
    )


def score_si_outcomes(plan: dict[str, Any], candidate_pass: dict[str, bool]) -> dict[str, Any]:
    """Score ``plan`` with passing seeds and baselines failing on every near task."""
    receipts, updates = si_receipts(plan, pair_candidate_pass=candidate_pass)
    return score_evolution(plan, {"receipts": receipts, "updates": updates})


def score_rsi_patterns(
    plan: dict[str, Any], patterns: dict[str, tuple[int, int, int, int]]
) -> dict[str, Any]:
    """Score ``plan`` with a closed blind stage and per-task four-version outcomes."""
    outcomes = {
        ("chain-01", task_id, role): bool(value)
        for task_id, values in patterns.items()
        for role, value in zip(_RSI_ROLES, values, strict=True)
    }
    receipts, updates = rsi_receipts(plan, eval_outcomes=outcomes)
    return score_evolution(
        plan,
        {"receipts": receipts, "updates": updates},
        stage_closure=rsi_stage_closure(plan, updates),
    )


def assert_si_observations_without_conclusions(
    report: dict[str, Any], *, calibrated: bool, clusters: int, observed: float, bounded: bool
) -> None:
    """Assert SI observations survive while every formal SI conclusion is withheld."""
    si = report["si"]
    assert si["delta_si"] == pytest.approx(observed)
    assert si["planned_delivery"]["delta_e2e"] == pytest.approx(observed)
    assert si["point_threshold_met"] is True
    for name in ("delta_si", "delta_e2e"):
        interval = si["confidence_intervals"][name]
        assert interval["calibrated"] is calibrated
        assert interval["clusters"] == clusters
        assert interval["independence_proven"] is True
        assert interval["observed"] == pytest.approx(observed)
        assert interval["descriptive_only"] is True
        assert interval["inference_eligible"] is False
        assert interval["insufficient_independent_families"] is not bounded
        if bounded:
            assert interval["method"] == "family_cluster_bootstrap"
            assert interval["lower"] is not None
            assert interval["upper"] is not None
            assert interval["interval_scope"] == "descriptive"
        else:
            assert interval["method"] == "observed_only_insufficient_independent_families"
            assert interval["lower"] is None
            assert interval["upper"] is None
    assert si["threshold_condition_met"] is False
    assert si["e2e_threshold_condition_met"] is False
    assert si["non_inferiority_condition_met"] is False
    assert si["conditions_met"] is False
    assert si["effect_conclusion_valid"] is False
    assert si["capability_improvement_supported"] is False
    # Evidence integrity is intact; only the interval scope withholds conclusions.
    assert si["confirmatory_conclusion_valid"] is True
    assert report["formal_conclusion_valid"] is True
    assert report["effect_conclusion_valid"] is False
    assert report["capability_improvement_supported"] is False


def assert_rsi_observations_without_conclusions(
    report: dict[str, Any], *, calibrated: bool, clusters: int, observed: float
) -> None:
    """Assert RSI observations survive while every formal RSI conclusion is withheld."""
    rsi = report["rsi"]
    interval = rsi["delta_rsi_interval"]
    assert rsi["delta_rsi"] == pytest.approx(observed)
    assert interval["calibrated"] is calibrated
    assert interval["clusters"] == clusters
    assert interval["independence_proven"] is True
    assert interval["observed"] == pytest.approx(observed)
    assert (interval["lower"] is None) is (clusters < 2)
    assert (interval["upper"] is None) is (clusters < 2)
    assert interval["descriptive_only"] is True
    assert interval["inference_eligible"] is False
    assert rsi["first_round_gain_interval"]["inference_eligible"] is False
    assert rsi["threshold_condition_met"] is False
    assert rsi["strategy_gain_condition_met"] is False
    assert rsi["non_inferiority_condition_met"] is False
    assert rsi["effect_conclusion_valid"] is False
    assert rsi["capability_improvement_supported"] is False
    # Evidence integrity is intact; only the interval scope withholds conclusions.
    assert rsi["confirmatory_conclusion_valid"] is True
    assert report["formal_conclusion_valid"] is True
    assert report["effect_conclusion_valid"] is False
    assert report["capability_improvement_supported"] is False


def assert_si_conclusions_supported(report: dict[str, Any]) -> None:
    """Assert every formal SI conclusion follows from the inferential intervals."""
    si = report["si"]
    assert si["delta_si"] == pytest.approx(2 / 3)
    assert si["delta_si_interval"]["calibrated"] is True
    assert si["delta_si_interval"]["inference_eligible"] is True
    assert si["delta_e2e_interval"]["inference_eligible"] is True
    assert si["threshold_condition_met"] is True
    assert si["e2e_threshold_condition_met"] is True
    assert si["non_inferiority_condition_met"] is True
    assert si["conditions_met"] is True
    assert si["effect_conclusion_valid"] is True
    assert si["capability_improvement_supported"] is True
    assert report["formal_conclusion_valid"] is True
    assert report["capability_improvement_supported"] is True


def assert_rsi_conclusions_supported(
    report: dict[str, Any], *, observed: float, strategy_claim: bool
) -> None:
    """Assert every formal RSI conclusion follows from the inferential intervals."""
    rsi = report["rsi"]
    assert rsi["delta_rsi"] == pytest.approx(observed)
    assert rsi["delta_rsi_interval"]["calibrated"] is True
    assert rsi["delta_rsi_interval"]["inference_eligible"] is True
    assert rsi["threshold_condition_met"] is True
    assert rsi["non_inferiority_condition_met"] is True
    assert rsi["effect_conclusion_valid"] is True
    assert rsi["capability_improvement_supported"] is True
    assert report["formal_conclusion_valid"] is True
    assert report["capability_improvement_supported"] is True
    if strategy_claim:
        assert rsi["strategy_gain_condition_met"] is True
        assert rsi["strategy_criterion_met"] is True
    else:
        assert rsi["direction_condition_met"] is True
        assert rsi["standard_conditions_met"] is True


def test_formal_conclusion_requires_all_planned_stages_complete() -> None:
    plan = build_evolution_plan(si_config("fix-formal-complete"), repo=ROOT)
    receipts, updates = si_receipts(plan)
    complete = score_evolution(plan, {"receipts": receipts, "updates": updates})
    assert complete["formal_conclusion_valid"] is True
    assert complete["si"]["confirmatory_conclusion_valid"] is True
    assert complete["denominators"]["eligible_cells"] == len(plan["cells"])
    # Evaluation completeness is reported separately from effect conclusions.
    assert complete["si"]["delta_si"] == pytest.approx(1.0)
    assert complete["si"]["threshold_condition_met"] is False
    assert complete["si"]["conditions_met"] is False
    assert complete["si"]["capability_improvement_supported"] is False
    assert complete["capability_improvement_supported"] is False
    single_interval = complete["si"]["delta_si_interval"]
    assert single_interval["lower"] is None
    assert single_interval["upper"] is None
    assert single_interval["observed"] == pytest.approx(1.0)

    seed_only = [row for row in receipts if row["role"] == "seed_learning"]
    incomplete = score_evolution(
        plan, {"receipts": seed_only, "updates": updates}
    )
    assert incomplete["denominators"]["planned_cells"] == len(plan["cells"])
    assert incomplete["denominators"]["eligible_cells"] == 1
    assert incomplete["si"]["valid_pairs"] == 0
    assert incomplete["si"]["delta_si"] is None
    assert incomplete["formal_conclusion_valid"] is False
    assert incomplete["si"]["confirmatory_conclusion_valid"] is False
    assert incomplete["provenance"]["evidence_complete"] is False


def test_formal_isolation_requires_whitelisted_confinement_and_flag_pair() -> None:
    plan = build_evolution_plan(si_config("fix-isolation-formal"), repo=ROOT)
    receipts, updates = si_receipts(plan)
    candidate_id = next(
        cell["cell_id"] for cell in plan["cells"] if cell["role"] == "near_candidate"
    )

    valid = score_evolution(plan, {"receipts": receipts, "updates": updates})
    assert next(
        row for row in valid["cells"] if row["cell_id"] == candidate_id
    )["eligible"] is True

    for confinement in ("unconfined", "none", "false", "python_audit_hook"):
        changed = copy.deepcopy(receipts)
        row = next(item for item in changed if item["cell_id"] == candidate_id)
        row["isolation"]["actual_access"]["process_confinement"] = confinement
        sign_receipt(row)
        info = next(
            item
            for item in score_evolution(
                plan, {"receipts": changed, "updates": updates}
            )["cells"]
            if item["cell_id"] == candidate_id
        )
        assert info["eligible"] is False
        assert info["isolation_status"] == "invalid"
        assert "isolation_formal_confinement_mismatch" in info["reasons"]

    for mutator in (
        lambda row: row["isolation"]["actual_access"].pop(
            "formal_isolation_evidence"
        ),
        lambda row: row["isolation"].pop("formal_isolation_evidence"),
    ):
        changed = copy.deepcopy(receipts)
        row = next(item for item in changed if item["cell_id"] == candidate_id)
        mutator(row)
        sign_receipt(row)
        info = next(
            item
            for item in score_evolution(
                plan, {"receipts": changed, "updates": updates}
            )["cells"]
            if item["cell_id"] == candidate_id
        )
        assert info["eligible"] is False
        assert info["isolation_status"] != "valid"
        assert "isolation_formal_evidence_missing" in info["reasons"]

    valid_builder = IsolationEvidence(
        session_id="s1",
        plan_sha256=DIGEST_A,
        purpose="migration",
        authorization={"files": {"a": DIGEST_A}},
        actual_access={
            "oracle_readable": False,
            "other_session_materials": False,
            "process_confinement": "native_os_sandbox",
            "formal_isolation_evidence": True,
        },
        persistent_write={"solver_write": False},
        feedback={"returned_to_learner": False},
    ).receipt()
    assert valid_builder["status"] == "valid"
    missing_flag = IsolationEvidence(
        session_id="s2",
        plan_sha256=DIGEST_A,
        purpose="migration",
        authorization={"files": {"a": DIGEST_A}},
        actual_access={
            "oracle_readable": False,
            "other_session_materials": False,
            "process_confinement": "native_os_sandbox",
        },
        persistent_write={"solver_write": False},
        feedback={"returned_to_learner": False},
    ).receipt()
    assert missing_flag["status"] != "valid"
    unconfined = IsolationEvidence(
        session_id="s3",
        plan_sha256=DIGEST_A,
        purpose="migration",
        authorization={"files": {"a": DIGEST_A}},
        actual_access={
            "oracle_readable": False,
            "other_session_materials": False,
            "process_confinement": "unconfined",
            "formal_isolation_evidence": True,
        },
        persistent_write={"solver_write": False},
        feedback={"returned_to_learner": False},
    ).receipt()
    assert unconfined["status"] == "invalid"
    persistent_changed = IsolationEvidence(
        session_id="s4",
        plan_sha256=DIGEST_A,
        purpose="migration",
        authorization={"files": {"a": DIGEST_A}},
        actual_access={
            "oracle_readable": False,
            "other_session_materials": False,
            "process_confinement": "native_os_sandbox",
            "formal_isolation_evidence": True,
            "persistent_changed": True,
        },
        persistent_write={"solver_write": False},
        feedback={"returned_to_learner": False},
    ).receipt()
    assert persistent_changed["status"] == "invalid"


def test_cross_pair_shared_v1_binding_is_scoped_to_planned_update() -> None:
    config = si_config(
        "fix-cross-pair",
        tasks={
            "a": {
                "locator": "benchmarks/engineering/field/service-28",
                "source_group": "sa",
            },
            "b": {
                "locator": "benchmarks/engineering/field/service-90",
                "source_group": "sb",
            },
            "c": {
                "locator": "benchmarks/engineering/field/service-16",
                "source_group": "sc",
            },
        },
        pairs=[
            {"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"},
            {"pair_id": "p2", "base": "a", "near_dev": "c", "family": "fam"},
        ],
        versions={"V1": {"generated": True}},
    )
    plan = build_evolution_plan(config, repo=ROOT)
    receipts, updates = si_receipts(plan)
    by_id = {item["update_id"]: item for item in updates}
    p1_update = next(item for item in plan["updates"] if item["pair_id"] == "p1")
    p2_update = next(item for item in plan["updates"] if item["pair_id"] == "p2")

    positive = score_evolution(plan, {"receipts": receipts, "updates": updates})
    assert positive["si"]["valid_pairs"] == 2

    crossed = copy.deepcopy(receipts)
    p1_candidate = next(
        cell
        for cell in plan["cells"]
        if cell["pair_id"] == "p1" and cell["role"] == "near_candidate"
    )
    row = next(item for item in crossed if item["cell_id"] == p1_candidate["cell_id"])
    row["version_binding"] = generated_binding(p2_update, by_id[p2_update["update_id"]])
    sign_receipt(row)
    p1_seed = next(
        cell
        for cell in plan["cells"]
        if cell["pair_id"] == "p1" and cell["role"] == "seed_learning"
    )
    seed_row = next(item for item in crossed if item["cell_id"] == p1_seed["cell_id"])
    seed_row["terminal_status"] = "completed_fail"
    sign_receipt(seed_row)
    report = score_evolution(plan, {"receipts": crossed, "updates": updates})
    info = next(
        item
        for item in report["cells"]
        if item["cell_id"] == p1_candidate["cell_id"]
    )
    assert info["eligible"] is False
    assert "update_binding_cell_mismatch" in info["reasons"]
    assert "update_pair_mismatch" in info["reasons"]
    assert p1_update["update_id"] != p2_update["update_id"]


def test_update_receipt_pair_chain_fields_required_when_planned_and_export_consistent(
    tmp_path: Path,
) -> None:
    plan = build_evolution_plan(si_config("fix-update-identity"), repo=ROOT)
    receipts, updates = si_receipts(plan)
    candidate_id = next(
        cell["cell_id"] for cell in plan["cells"] if cell["role"] == "near_candidate"
    )
    stripped = copy.deepcopy(updates[0])
    stripped.pop("pair_id", None)
    stripped.pop("chain_id", None)
    sign_update(stripped)
    report = score_evolution(plan, {"receipts": receipts, "updates": [stripped]})
    info = next(
        row for row in report["cells"] if row["cell_id"] == candidate_id
    )
    assert info["eligible"] is False
    assert "update_pair_missing" in info["reasons"]
    assert "update_pair_mismatch" in info["reasons"]
    assert "update_chain_missing" in info["reasons"]
    assert "update_chain_mismatch" in info["reasons"]
    assert report["si"]["valid_pairs"] == 0

    mismatched = copy.deepcopy(updates[0])
    mismatched["pair_id"] = "wrong-pair"
    mismatched["chain_id"] = "wrong-chain"
    sign_update(mismatched)
    bad_report = score_evolution(
        plan, {"receipts": receipts, "updates": [mismatched]}
    )
    bad_info = next(
        row for row in bad_report["cells"] if row["cell_id"] == candidate_id
    )
    assert bad_info["eligible"] is False
    assert "update_pair_mismatch" in bad_info["reasons"]
    assert "update_chain_mismatch" in bad_info["reasons"]

    # Self-produced receipts carry the planned optional identity fields, and a
    # JSON export/import round-trip keeps their canonical digest intact.
    exported = copy.deepcopy(updates[0])
    exported["host_extension"] = {"note": "undeclared optional field"}
    sign_update(exported)
    store = tmp_path / "exported-updates"
    written = record_update_receipt(store, exported)
    loaded = load_update_receipts(store)
    assert len(loaded) == 1
    assert loaded[0]["pair_id"] == updates[0]["pair_id"]
    assert loaded[0]["chain_id"] == updates[0]["chain_id"]
    assert loaded[0]["host_extension"] == {"note": "undeclared optional field"}
    assert loaded[0]["receipt_digest"] == written["receipt_digest"]
    roundtrip = score_evolution(plan, {"receipts": receipts, "updates": loaded})
    assert roundtrip["si"]["valid_pairs"] == 1

    # A plan without a declared pair_id does not require or reject the optional
    # field, and undeclared optional fields are preserved without rejection.
    rsi_plan = build_evolution_plan(rsi_config("fix-rsi-optional"), repo=ROOT)
    optional_receipts, rsi_updates = rsi_receipts(rsi_plan)
    rsi_update = copy.deepcopy(rsi_updates[0])
    assert rsi_plan["updates"][0].get("pair_id") is None
    assert "pair_id" not in rsi_update
    rsi_update["host_extension"] = {"optional": True}
    sign_update(rsi_update)
    rsi_report = score_evolution(
        rsi_plan,
        {
            "receipts": optional_receipts,
            "updates": [rsi_update, *copy.deepcopy(rsi_updates[1:])],
        },
    )
    assert rsi_report["rsi"]["complete_quartets"] == 1

    # The real runner emits pair_id/chain_id and its persisted receipts load
    # and score without identity rejection.
    run_plan = build_evolution_plan(
        si_config(
            "fix-self-produced",
            chains=["c1", "c2"],
            scoring={"families": {"fam": 1.0}},
        ),
        repo=ROOT,
    )
    plan_path = write_plan(run_plan, tmp_path / "self-plan.json")
    run_dir = tmp_path / "self-run"
    run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    produced_updates = load_update_receipts(run_dir / "updates")
    assert produced_updates
    assert all(item.get("pair_id") == "p1" for item in produced_updates)
    assert {item.get("chain_id") for item in produced_updates} == {"c1", "c2"}
    produced_report = score_evolution(plan_path, run_dir)
    assert produced_report["si"]["valid_pairs"] == 2


def test_shared_lineage_and_single_family_intervals_are_descriptive_without_conclusions() -> None:
    shared_config = explicit_si_config(
        "fix-shared-lineage",
        pairs_n=2,
        shared_base=True,
        pair_families=["f1", "f2"],
        confidence=0.2,
        min_si_gain=0.3,
        non_inferiority=0.5,
    )
    low_plan = build_evolution_plan(shared_config, repo=ROOT)
    high_plan = build_evolution_plan(
        {
            **shared_config,
            "plan_id": "fix-shared-lineage-high",
            "scoring": {**shared_config["scoring"], "confidence": 0.999},
        },
        repo=ROOT,
    )
    outcomes = {"p1": True, "p2": False}
    low_receipts, low_updates = si_receipts(
        low_plan, pair_candidate_pass=outcomes
    )
    high_receipts, high_updates = si_receipts(
        high_plan, pair_candidate_pass=outcomes
    )
    low_report = score_evolution(
        low_plan, {"receipts": low_receipts, "updates": low_updates}
    )
    high_report = score_evolution(
        high_plan, {"receipts": high_receipts, "updates": high_updates}
    )
    low = low_report["si"]
    high = high_report["si"]
    # Real observations remain visible; they are not turned into an interval.
    assert low["delta_si"] == pytest.approx(0.5)
    assert high["delta_si"] == pytest.approx(0.5)
    for result in (low, high):
        assert result["threshold_condition_met"] is False
        assert result["e2e_threshold_condition_met"] is False
        assert result["non_inferiority_condition_met"] is False
        assert result["conditions_met"] is False
        assert result["capability_improvement_supported"] is False
        interval = result["delta_si_interval"]
        # The block comes from shared lineage, not from an uncalibrated plan.
        assert interval["calibrated"] is True
        assert interval["method"] == "observed_only_insufficient_independent_families"
        assert interval["insufficient_independent_families"] is True
        assert interval["clusters"] == 1
        assert interval["shared_lineage"] is True
        assert interval["cross_family_correlated"] is True
        assert interval["descriptive_only"] is True
        assert interval["inference_eligible"] is False
        assert interval["observed"] == pytest.approx(0.5)
        assert interval["lower"] is None
        assert interval["upper"] is None
    assert low_report["formal_conclusion_valid"] is True
    assert low["effect_conclusion_valid"] is False
    assert low_report["capability_improvement_supported"] is False

    observed_plan = build_evolution_plan(
        si_config(
            "fix-confidence-single",
            scoring={
                "families": {"fam": 1.0},
                "min_si_gain": 0.5,
                "min_e2e_gain": 0.0,
                "non_inferiority": 0.5,
                "confidence": 0.999,
            },
        ),
        repo=ROOT,
    )
    observed_receipts, observed_updates = si_receipts(observed_plan)
    observed_report = score_evolution(
        observed_plan,
        {"receipts": observed_receipts, "updates": observed_updates},
    )
    observed = observed_report["si"]
    assert observed["delta_si"] == pytest.approx(1.0)
    for field in (
        "threshold_condition_met",
        "e2e_threshold_condition_met",
        "non_inferiority_condition_met",
        "conditions_met",
        "capability_improvement_supported",
    ):
        assert observed[field] is False
    interval = observed["confidence_intervals"]["delta_si"]
    assert interval["method"] == "observed_only_insufficient_independent_families"
    assert interval["insufficient_independent_families"] is True
    assert interval["descriptive_only"] is True
    assert interval["inference_eligible"] is False
    assert interval["lower"] is None
    assert interval["upper"] is None
    assert interval["observed"] == pytest.approx(1.0)
    assert interval["observed_value"] == pytest.approx(1.0)


def test_rsi_multi_family_confidence_and_open_stage_conclusion() -> None:
    base_config = rsi_config(
        "fix-rsi-confidence",
        tasks={
            "d1": {
                "locator": "benchmarks/engineering/field/service-28",
                "source_group": "d1",
            },
            "d2": {
                "locator": "benchmarks/engineering/field/service-90",
                "source_group": "d2",
            },
            "ev1": {
                "locator": "benchmarks/engineering/field/service-16",
                "source_group": "ev1",
            },
            "ev2": {
                "locator": "benchmarks/engineering/field/service-17",
                "source_group": "ev2",
            },
        },
        rsi={
            "d1": {"task": "d1"},
            "d2": {"task": "d2"},
            "eval_tasks": [
                {"task": "ev1", "family": "f1"},
                {"task": "ev2", "family": "f2"},
            ],
            "eval_repetitions": 1,
        },
        scoring={
            "families": {"f1": 0.5, "f2": 0.5},
            "min_rsi_gain": 0.3,
            "confidence": 0.2,
        },
    )
    outcomes = {
        ("chain-01", "ev1", "V0"): False,
        ("chain-01", "ev1", "V1"): False,
        ("chain-01", "ev1", "V2_exp"): True,
        ("chain-01", "ev1", "V2_control"): False,
        ("chain-01", "ev2", "V0"): False,
        ("chain-01", "ev2", "V1"): False,
        ("chain-01", "ev2", "V2_exp"): False,
        ("chain-01", "ev2", "V2_control"): False,
    }
    low_plan = build_evolution_plan(base_config, repo=ROOT)
    low_receipts, low_updates = rsi_receipts(low_plan, eval_outcomes=outcomes)
    low = score_evolution(
        low_plan, {"receipts": low_receipts, "updates": low_updates}
    )["rsi"]
    assert low["delta_rsi"] == pytest.approx(0.5)
    assert low["threshold_condition_met"] is False
    low_interval = low["confidence_intervals"]["delta_rsi"]
    assert low_interval["method"] == "family_cluster_bootstrap"
    assert low_interval["clusters"] == 2
    assert low_interval["observed"] == pytest.approx(0.5)
    assert low_interval["lower"] is not None
    assert low_interval["independence_proven"] is False
    assert low_interval["descriptive_only"] is True
    assert low_interval["inference_eligible"] is False
    assert low["blind_stage_closed"] is False
    assert low["confirmatory_conclusion_valid"] is False
    assert low["standard_conditions_met"] is False
    assert low["capability_improvement_supported"] is False

    updates_by_id = {item["update_id"]: item for item in low_updates}
    chain = "chain-01"
    closure_versions = {
        "V0": {
            "available": True,
            "manifest_digest": low_plan["versions"]["V0"]["manifest_digest"],
        }
    }
    for role in ("V1", "V2_exp", "V2_control"):
        spec = next(
            update
            for update in low_plan["updates"]
            if update["chain_id"] == chain and update["child_role"] == role
        )
        closure_versions[role] = {
            "available": True,
            "manifest_digest": updates_by_id[spec["update_id"]][
                "child_manifest_digest"
            ],
        }
    closure = {
        "schema_version": STAGE_CLOSURE_SCHEMA,
        "plan_sha256": low_plan["plan_sha256"],
        "sequence": 999,
        "all_learning_settled": True,
        "versions": {chain: closure_versions},
    }
    closed = score_evolution(
        low_plan,
        {"receipts": low_receipts, "updates": low_updates},
        stage_closure=closure,
    )
    assert closed["rsi"]["blind_stage_closed"] is True
    assert closed["rsi"]["confirmatory_conclusion_valid"] is True
    assert closed["formal_conclusion_valid"] is True
    assert closed["rsi"]["capability_improvement_supported"] is False
    assert closed["capability_improvement_supported"] is False

    high_config = copy.deepcopy(base_config)
    high_config["plan_id"] = "fix-rsi-confidence-high"
    high_config["scoring"]["confidence"] = 0.999
    high_plan = build_evolution_plan(high_config, repo=ROOT)
    high_receipts, high_updates = rsi_receipts(high_plan, eval_outcomes=outcomes)
    high = score_evolution(
        high_plan, {"receipts": high_receipts, "updates": high_updates}
    )["rsi"]
    assert high["threshold_condition_met"] is False
    assert high["confidence_intervals"]["delta_rsi"]["lower"] < low["confidence_intervals"]["delta_rsi"]["lower"]
    assert high["confidence_intervals"]["delta_rsi"]["observed"] == pytest.approx(0.5)

    open_receipts = copy.deepcopy(low_receipts)
    eval_cell = next(
        cell
        for cell in low_plan["cells"]
        if cell["phase"] == "rsi_eval"
        and cell["version_role"] == "V2_exp"
        and cell["task_id"] == "ev1"
    )
    target = next(item for item in open_receipts if item["cell_id"] == eval_cell["cell_id"])
    target["blind_stage_closed"] = False
    sign_receipt(target)
    open_report = score_evolution(
        low_plan,
        {"receipts": open_receipts, "updates": low_updates},
        stage_closure=closure,
    )
    assert open_report["rsi"]["confirmatory_conclusion_valid"] is False
    assert open_report["formal_conclusion_valid"] is False
    open_info = next(
        item for item in open_report["cells"] if item["cell_id"] == eval_cell["cell_id"]
    )
    assert open_info["eligible"] is False
    assert "blind_stage_not_closed" in open_info["reasons"]


def test_cross_chain_rsi_update_binding_is_rejected() -> None:
    plan = build_evolution_plan(
        rsi_config(
            "fix-rsi-cross-chain",
            chains=["c1", "c2"],
        ),
        repo=ROOT,
    )
    updates, by_id = build_updates(plan)
    c1_d1 = next(
        cell
        for cell in plan["cells"]
        if cell["chain_id"] == "c1" and cell["role"] == "learn_d1"
    )
    c2_d1 = next(
        cell
        for cell in plan["cells"]
        if cell["chain_id"] == "c2" and cell["role"] == "learn_d1"
    )
    c1_eval = next(
        cell
        for cell in plan["cells"]
        if cell["chain_id"] == "c1" and cell["role"] == "eval_V1"
    )
    c2_spec = next(
        spec
        for spec in plan["updates"]
        if spec["chain_id"] == "c2" and spec["child_role"] == "V1"
    )
    receipts = [
        cell_receipt(plan, c1_d1, terminal="completed_fail"),
        cell_receipt(plan, c2_d1, terminal="completed_pass"),
        cell_receipt(
            plan,
            c1_eval,
            terminal="completed_pass",
            binding=generated_binding(c2_spec, by_id[c2_spec["update_id"]]),
        ),
    ]
    report = score_evolution(
        plan, {"receipts": receipts, "updates": [by_id[c2_spec["update_id"]]]}
    )
    info = next(
        item for item in report["cells"] if item["cell_id"] == c1_eval["cell_id"]
    )
    assert info["eligible"] is False
    assert "update_chain_mismatch" in info["reasons"]
    assert "update_binding_cell_mismatch" in info["reasons"]

    same_chain_updates, same_chain_by_id = build_updates(plan)
    c1_spec = next(
        spec
        for spec in plan["updates"]
        if spec["chain_id"] == "c1" and spec["child_role"] == "V1"
    )
    positive = score_evolution(
        plan,
        {
            "receipts": [
                cell_receipt(plan, c1_d1, terminal="completed_pass"),
                cell_receipt(
                    plan,
                    c1_eval,
                    terminal="completed_pass",
                    binding=generated_binding(
                        c1_spec, same_chain_by_id[c1_spec["update_id"]]
                    ),
                ),
            ],
            "updates": same_chain_updates,
        },
    )
    positive_info = next(
        item for item in positive["cells"] if item["cell_id"] == c1_eval["cell_id"]
    )
    assert positive_info["eligible"] is True
    assert updates


def test_native_evidence_requires_identity_and_verified_readback() -> None:
    runner = EvolutionRunner.__new__(EvolutionRunner)
    runner.execution = {}  # type: ignore[attr-defined]
    cell = {"cell_id": "cell-1", "produces_update": "upd-1"}
    valid: dict[str, Any] = {
        "source": "agent_native",
        "update_id": "upd-1",
        "training_session_id": "cell-1",
        "evidence": {
            "write_receipt": DIGEST_A,
            "readback": {"status": "verified", "digest": DIGEST_B},
        },
    }
    assert runner._validate_native_evidence(valid, "agent_native", cell) is None  # type: ignore[arg-type]
    for missing in ("update_id", "training_session_id"):
        material = copy.deepcopy(valid)
        material.pop(missing)
        reason = runner._validate_native_evidence(material, "agent_native", cell)  # type: ignore[arg-type]
        assert reason == f"native_update_identity_missing:{missing}"
    wrong = copy.deepcopy(valid)
    wrong["update_id"] = "other-update"
    assert (
        runner._validate_native_evidence(wrong, "agent_native", cell)  # type: ignore[arg-type]
        == "native_update_identity_mismatch"
    )
    nested_only = copy.deepcopy(valid)
    nested_only["evidence"]["readback"] = {"nested": DIGEST_B}
    assert (
        runner._validate_native_evidence(nested_only, "agent_native", cell)  # type: ignore[arg-type]
        == "native_write_evidence_invalid:readback"
    )
    unverified = copy.deepcopy(valid)
    unverified["evidence"]["readback"] = {
        "status": "pending",
        "digest": DIGEST_B,
    }
    assert (
        runner._validate_native_evidence(unverified, "agent_native", cell)  # type: ignore[arg-type]
        == "native_write_evidence_invalid:readback"
    )


def test_disabled_diagnostics_with_tasks_are_inert() -> None:
    plan = build_evolution_plan(
        si_config(
            "fix-disabled-diagnostic-tasks",
            diagnostics={
                "experience_swap": {"enabled": False, "tasks": ["b"]},
                "learning_strategy": {"enabled": False, "tasks": ["b"]},
            },
        ),
        repo=ROOT,
    )
    assert plan["planned_summary"]["diagnostic_cells"] == 0
    assert plan["diagnostics"]["declared"] == []
    with pytest.raises(PlanValidationError, match="require an RSI plan"):
        build_evolution_plan(
            si_config(
                "fix-enabled-diagnostic-tasks",
                diagnostics={"experience_swap": {"enabled": True, "tasks": ["b"]}},
            ),
            repo=ROOT,
        )


def test_exposure_ledger_requires_digest_and_snapshot_covers_persistent_paths(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.json"
    reserve_exposure(ledger, "screen-1", {"g1": 2})
    assert validate_exposure(ledger, "screen-2", {"g1": 2})["ok"] is True
    stripped = json.loads(ledger.read_text(encoding="utf-8"))
    stripped.pop("ledger_digest", None)
    stripped["groups"]["g1"]["screenings"] = []
    ledger.write_text(json.dumps(stripped), encoding="utf-8")
    with pytest.raises(ValueError, match="ledger digest"):
        reserve_exposure(ledger, "screen-3", {"g1": 1})

    root = tmp_path / "run"
    for relative in (
        "updates/u.json",
        "versions/v/manifest.json",
        "exchange/manifest.json",
        "cells/c1/attempt_started.json",
        "cells/c1/request.json",
        "cells/c1/receipt.json",
        "cells/c2/receipt.json",
        "run_manifest.json",
        "stage_closure.json",
        "exposure_ledger.json",
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("before", encoding="utf-8")
    runner = EvolutionRunner.__new__(EvolutionRunner)
    runner.output = root  # type: ignore[attr-defined]
    runner.execution = {}  # type: ignore[attr-defined]
    before = runner._persistent_snapshot("c1")  # type: ignore[attr-defined]
    for volatile in (
        "workspace/solution.py",
        "home/.cache",
        "artifacts/solution.py",
        "solver.stdout",
        "solver.stderr",
        "native_isolation_probe.json",
        "native_isolation.sb",
    ):
        target = root / "cells" / "c1" / volatile
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("volatile", encoding="utf-8")
    assert runner._persistent_snapshot("c1") == before  # type: ignore[attr-defined]
    current = before
    for relative in (
        "cells/c1/receipt.json",
        "cells/c2/receipt.json",
        "run_manifest.json",
        "stage_closure.json",
        "exposure_ledger.json",
    ):
        target = root / relative
        target.write_text(f"changed-{relative}", encoding="utf-8")
        after = runner._persistent_snapshot("c1")  # type: ignore[attr-defined]
        assert after != current
        current = after


def test_resume_binds_ledger_and_validates_run_sequence(tmp_path: Path) -> None:
    config = si_config(
        "fix-resume-ledger-sequence",
        tasks={
            "a": {
                "locator": "benchmarks/engineering/field/service-28",
                "source_group": "svc28",
            },
            "b": {
                "locator": "benchmarks/engineering/field/service-90",
                "source_group": "svc90",
            },
        },
        pairs=[
            {"pair_id": "p1", "base": "a", "near_dev": "b", "family": "fam"}
        ],
    )
    plan = build_evolution_plan(config, repo=ROOT)
    plan_path = write_plan(plan, tmp_path / "plan.json")
    run_dir = tmp_path / "run"
    first = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert first["complete"] is True
    resumed = run_evolution_plan(plan_path, run_dir, repo=ROOT, fixture_agent=True)
    assert resumed["complete"] is True

    other_ledger = tmp_path / "other-ledger.json"
    ledger_copy = tmp_path / "run-ledger-diff"
    shutil.copytree(run_dir, ledger_copy)
    with pytest.raises(ValueError, match="exposure ledger path differs"):
        run_evolution_plan(
            plan_path,
            ledger_copy,
            repo=ROOT,
            fixture_agent=True,
            ledger_path=other_ledger,
        )
    assert not other_ledger.exists()

    sequence_copy = tmp_path / "run-sequence-diff"
    shutil.copytree(run_dir, sequence_copy)
    candidate_id = next(
        cell["cell_id"] for cell in plan["cells"] if cell["role"] == "near_candidate"
    )
    receipt_path = sequence_copy / "cells" / candidate_id / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["run_sequence"] = int(receipt["run_sequence"]) + 100
    receipt["receipt_id"] = canonical_digest(
        {
            key: value
            for key, value in receipt.items()
            if key not in {"receipt_sha256", "receipt_id", "completed_at"}
        }
    )
    receipt["receipt_sha256"] = canonical_digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="run_sequence"):
        run_evolution_plan(
            plan_path, sequence_copy, repo=ROOT, fixture_agent=True
        )


def test_stage_closure_sequence_validation_positive_and_negative() -> None:
    dummy = EvolutionRunner.__new__(EvolutionRunner)
    dummy.plan = {  # type: ignore[attr-defined]
        "chains": ["c1"],
        "versions": {"V0": {"manifest_digest": DIGEST_A}},
    }
    dummy.update_by_id = {"u1": {"update_id": "u1"}}  # type: ignore[attr-defined]
    dummy.updates = {}  # type: ignore[attr-defined]
    dummy.receipts = {  # type: ignore[attr-defined]
        "cell-learn": {"run_sequence": 1},
        "cell-eval": {"run_sequence": 3},
    }
    dummy.cell_by_id = {  # type: ignore[attr-defined]
        "cell-learn": {"phase": "rsi_d1"},
        "cell-eval": {"phase": "rsi_eval"},
    }
    closure = {
        "sequence": 2,
        "versions": {
            "c1": {
                "V0": {"available": True, "manifest_digest": DIGEST_A},
                "V1": {"available": False},
                "V2_exp": {"available": False},
                "V2_control": {"available": False},
            }
        },
        "updates": {"u1": {"status": "blocked"}},
        "all_learning_settled": True,
    }
    dummy._verify_stage_closure(closure)  # type: ignore[attr-defined]  # noqa: SLF001
    for bad in (
        {**closure, "sequence": "not-an-int"},
        {key: value for key, value in closure.items() if key != "sequence"},
        {**closure, "sequence": 0},
        {**closure, "sequence": 4},
    ):
        with pytest.raises(StageClosureDrift):
            dummy._verify_stage_closure(bad)  # type: ignore[attr-defined]  # noqa: SLF001


def test_duplicate_forged_update_receipt_and_solver_command_digest() -> None:
    plan = build_evolution_plan(si_config("fix-duplicate-forged"), repo=ROOT)
    receipts, updates = si_receipts(plan)
    first = copy.deepcopy(updates[0])
    first["created_at"] = "2026-12-16T00:00:00+00:00"
    sign_update(first)
    second = copy.deepcopy(updates[0])
    second["created_at"] = "2026-12-16T01:00:00+00:00"
    sign_update(second)
    valid = score_evolution(plan, {"receipts": receipts, "updates": [first, second]})
    assert valid["si"]["valid_pairs"] == 1

    forged = copy.deepcopy(updates[0])
    forged["receipt_digest"] = "0" * 64
    rejected = score_evolution(
        plan, {"receipts": receipts, "updates": [updates[0], forged]}
    )
    assert rejected["si"]["valid_pairs"] == 0
    assert any("update_receipt_digest_mismatch" in warning for warning in rejected["warnings"])

    plan_ref = {"plan_sha256": DIGEST_A, "host": "local", "evidence_kind": "field_cpu"}
    binding = {
        "task_id": "t",
        "task_digest": DIGEST_B,
        "judge_digest": "c" * 64,
    }
    execution = {
        "fixture_agent": False,
        "native_isolation": True,
        "solver_sha256": "d" * 64,
        "native_interpreter": "python3",
        "judge_python": "python3",
        "provenance_label": "external_solver",
        "solver_command": ["python3", "solver_a.py"],
    }
    base = runtime_environment_digest(plan_ref, binding, execution=execution)
    assert runtime_environment_digest(plan_ref, binding, execution=execution) == base
    changed = {**execution, "solver_command": ["python3", "solver_b.py"]}
    assert runtime_environment_digest(plan_ref, binding, execution=changed) != base


def test_independent_source_families_confidence_strict_and_non_inferiority() -> None:
    def score_si(
        plan_id: str,
        *,
        confidence: float,
        pairs_n: int = 3,
        outcomes: dict[str, bool] | None = None,
        baseline_pass: bool = False,
        candidate_pass: bool = True,
        min_si_gain: float = 0.3,
        min_e2e_gain: float = 0.0,
        non_inferiority: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        plan = build_evolution_plan(
            explicit_si_config(
                plan_id,
                pairs_n=pairs_n,
                confidence=confidence,
                min_si_gain=min_si_gain,
                min_e2e_gain=min_e2e_gain,
                non_inferiority=non_inferiority,
            ),
            repo=ROOT,
        )
        receipts, updates = si_receipts(
            plan,
            baseline_pass=baseline_pass,
            candidate_pass=candidate_pass,
            pair_candidate_pass=outcomes,
        )
        report = score_evolution(plan, {"receipts": receipts, "updates": updates})
        return report, report["si"]

    outcomes = {"p1": True, "p2": True, "p3": False}
    low_report, low = score_si("independent-low", confidence=0.2, outcomes=outcomes)
    high_report, high = score_si(
        "independent-high", confidence=0.999, outcomes=outcomes
    )
    assert low["delta_si"] == pytest.approx(2 / 3)
    assert high["delta_si"] == pytest.approx(2 / 3)
    low_interval = low["delta_si_interval"]
    high_interval = high["delta_si_interval"]
    for interval in (low_interval, high_interval):
        assert interval["method"] == "family_cluster_bootstrap"
        assert interval["clusters"] == 3
        assert interval["independent_family_count"] == 3
        assert interval["insufficient_independent_families"] is False
        assert interval["shared_lineage"] is False
        assert interval["cross_family_correlated"] is False
        assert interval["independence_proven"] is True
        assert interval["calibrated"] is True
        assert interval["descriptive_only"] is False
        assert interval["inference_eligible"] is True
        assert interval["observed"] == pytest.approx(2 / 3)
        assert interval["lower"] is not None
        assert interval["upper"] is not None
    assert low_interval["lower"] == pytest.approx(0.5)
    assert high_interval["lower"] == pytest.approx(0.0)
    assert high_interval["lower"] < low_interval["lower"]
    assert low_interval["lower"] > low["min_si_gain"]
    assert high_interval["lower"] <= high["min_si_gain"]
    assert low["threshold_condition_met"] is True
    assert low["e2e_threshold_condition_met"] is True
    assert low["conditions_met"] is True
    assert low["effect_conclusion_valid"] is True
    assert low["capability_improvement_supported"] is True
    assert low_report["formal_conclusion_valid"] is True
    assert low_report["capability_improvement_supported"] is True
    assert high["threshold_condition_met"] is False
    assert high["e2e_threshold_condition_met"] is False
    assert high["conditions_met"] is False
    assert high["effect_conclusion_valid"] is False
    assert high["capability_improvement_supported"] is False
    assert high_report["formal_conclusion_valid"] is True
    assert high_report["capability_improvement_supported"] is False

    # Main gains require a lower bound strictly above the threshold; an interval
    # equal to the threshold is not an improvement claim.
    strict_report, strict = score_si(
        "strict-threshold-boundary",
        confidence=0.2,
        pairs_n=2,
        min_si_gain=1.0,
        min_e2e_gain=1.0,
        non_inferiority=0.0,
    )
    assert strict["delta_si"] == pytest.approx(1.0)
    assert strict["delta_si_interval"]["lower"] == pytest.approx(1.0)
    assert strict["delta_si_interval"]["upper"] == pytest.approx(1.0)
    assert strict["threshold_condition_met"] is False
    assert strict["e2e_threshold_condition_met"] is False
    assert strict["non_inferiority_condition_met"] is True
    assert strict["conditions_met"] is False
    assert strict["capability_improvement_supported"] is False
    assert strict_report["capability_improvement_supported"] is False

    # Non-inferiority is inclusive at its boundary.
    inferiority_report, inferiority = score_si(
        "noninferiority-equality",
        confidence=0.2,
        pairs_n=2,
        baseline_pass=True,
        candidate_pass=False,
        min_si_gain=0.0,
        min_e2e_gain=0.0,
        non_inferiority=1.0,
    )
    assert inferiority["delta_si"] == pytest.approx(-1.0)
    assert inferiority["delta_e2e_interval"]["lower"] == pytest.approx(-1.0)
    assert inferiority["threshold_condition_met"] is False
    assert inferiority["e2e_threshold_condition_met"] is False
    assert inferiority["non_inferiority_condition_met"] is True
    assert inferiority["conditions_met"] is False
    assert inferiority["capability_improvement_supported"] is False
    assert inferiority_report["capability_improvement_supported"] is False

    # Zero net gain cannot claim improvement even with zero thresholds.
    zero_report, zero = score_si(
        "zero-net-gain",
        confidence=0.2,
        pairs_n=2,
        baseline_pass=True,
        candidate_pass=True,
        min_si_gain=0.0,
        min_e2e_gain=0.0,
        non_inferiority=0.0,
    )
    assert zero["delta_si"] == pytest.approx(0.0)
    assert zero["delta_si_interval"]["lower"] == pytest.approx(0.0)
    assert zero["delta_si_interval"]["upper"] == pytest.approx(0.0)
    assert zero["threshold_condition_met"] is False
    assert zero["e2e_threshold_condition_met"] is False
    assert zero["point_threshold_met"] is False
    assert zero["non_inferiority_condition_met"] is True
    assert zero["conditions_met"] is False
    assert zero["capability_improvement_supported"] is False
    assert zero_report["capability_improvement_supported"] is False


def test_shared_lineage_related_sources_unproven_independence_and_uncalibrated_are_descriptive() -> None:
    outcomes = {"p1": True, "p2": True, "p3": False}

    unproven_plan = build_evolution_plan(
        explicit_si_config(
            "fix-unproven-independence",
            pairs_n=3,
            confidence=0.2,
            implicit=True,
            non_inferiority=0.5,
        ),
        repo=ROOT,
    )
    unproven_receipts, unproven_updates = si_receipts(
        unproven_plan, pair_candidate_pass=outcomes
    )
    unproven = score_evolution(
        unproven_plan,
        {"receipts": unproven_receipts, "updates": unproven_updates},
    )["si"]
    assert unproven["delta_si"] == pytest.approx(2 / 3)
    unproven_interval = unproven["delta_si_interval"]
    assert unproven_interval["clusters"] == 3
    assert unproven_interval["calibrated"] is True
    assert unproven_interval["independence_proven"] is False
    assert unproven_interval["descriptive_only"] is True
    assert unproven_interval["inference_eligible"] is False
    assert unproven_interval["observed"] == pytest.approx(2 / 3)
    assert unproven_interval["lower"] is not None
    assert unproven_interval["upper"] is not None
    assert unproven["threshold_condition_met"] is False
    assert unproven["e2e_threshold_condition_met"] is False
    assert unproven["non_inferiority_condition_met"] is False
    assert unproven["conditions_met"] is False
    assert unproven["capability_improvement_supported"] is False

    related_plan = build_evolution_plan(
        explicit_si_config(
            "fix-related-families",
            pairs_n=3,
            confidence=0.2,
            related=True,
            non_inferiority=0.5,
        ),
        repo=ROOT,
    )
    related_receipts, related_updates = si_receipts(
        related_plan, pair_candidate_pass=outcomes
    )
    related = score_evolution(
        related_plan,
        {"receipts": related_receipts, "updates": related_updates},
    )["si"]
    assert related["delta_si"] == pytest.approx(2 / 3)
    related_interval = related["delta_si_interval"]
    assert related_interval["clusters"] == 2
    assert related_interval["calibrated"] is True
    assert related_interval["shared_lineage"] is True
    assert related_interval["cross_family_correlated"] is True
    assert related_interval["independence_proven"] is True
    assert related_interval["descriptive_only"] is True
    assert related_interval["inference_eligible"] is False
    assert related_interval["observed"] == pytest.approx(2 / 3)
    assert related_interval["lower"] is not None
    assert related_interval["upper"] is not None
    assert related["threshold_condition_met"] is False
    assert related["non_inferiority_condition_met"] is False
    assert related["conditions_met"] is False
    assert related["capability_improvement_supported"] is False

    uncalibrated_plan = build_evolution_plan(
        explicit_si_config(
            "fix-uncalibrated",
            pairs_n=3,
            confidence=0.2,
            interval_calibrated=False,
        ),
        repo=ROOT,
    )
    uncalibrated_receipts, uncalibrated_updates = si_receipts(
        uncalibrated_plan, pair_candidate_pass=outcomes
    )
    uncalibrated = score_evolution(
        uncalibrated_plan,
        {"receipts": uncalibrated_receipts, "updates": uncalibrated_updates},
    )["si"]
    assert uncalibrated["delta_si"] == pytest.approx(2 / 3)
    uncalibrated_interval = uncalibrated["delta_si_interval"]
    assert uncalibrated_interval["clusters"] == 3
    assert uncalibrated_interval["independence_proven"] is True
    assert uncalibrated_interval["calibrated"] is False
    assert uncalibrated_interval["descriptive_only"] is True
    assert uncalibrated_interval["inference_eligible"] is False
    assert uncalibrated_interval["observed"] == pytest.approx(2 / 3)
    assert uncalibrated_interval["lower"] is not None
    assert uncalibrated_interval["upper"] is not None
    assert uncalibrated["threshold_condition_met"] is False
    assert uncalibrated["conditions_met"] is False
    assert uncalibrated["capability_improvement_supported"] is False


def test_interval_aggregation_keeps_task_family_chain_weights() -> None:
    config = explicit_si_config(
        "fix-hierarchy-weights",
        pairs_n=3,
        pair_families=["f1", "f1", "f2"],
        chains=["c1", "c2"],
        confidence=0.2,
        min_si_gain=0.5,
    )
    config["scoring"]["families"] = {"f1": 0.8, "f2": 0.2}
    plan = build_evolution_plan(config, repo=ROOT)
    cell_terminal: dict[str, str] = {}
    for cell in plan["cells"]:
        if (
            cell["role"] in {"near_candidate", "self_candidate"}
            and cell.get("pair_id") in {"p2", "p3"}
            and cell["chain_id"] == "c2"
        ):
            cell_terminal[cell["cell_id"]] = "completed_fail"
    receipts, updates = si_receipts(plan, cell_terminal=cell_terminal)
    si = score_evolution(plan, {"receipts": receipts, "updates": updates})["si"]
    # Tasks equal within chain, chains equal within family, families equal in the
    # research macro score (business weights only affect Product Gain).
    assert si["families"]["f1"] == pytest.approx(0.75)
    assert si["families"]["f2"] == pytest.approx(0.5)
    assert si["delta_si"] == pytest.approx(0.625)
    assert si["micro_gain"] == pytest.approx(4 / 6)
    assert si["planned_delivery"]["delta_e2e"] == pytest.approx(0.625)
    interval = si["delta_si_interval"]
    assert interval["clusters"] == 3
    assert interval["calibrated"] is True
    assert interval["observed"] == pytest.approx(0.625)
    assert interval["lower"] is not None
    assert interval["upper"] is not None
    assert interval["lower"] < interval["upper"]
    assert interval["descriptive_only"] is False
    assert interval["inference_eligible"] is True


def test_rsi_independent_sources_confidence_and_descriptive_shared_lineage() -> None:
    def eval_outcomes(
        patterns: dict[str, tuple[int, int, int, int]],
    ) -> dict[tuple[str, str, str], bool]:
        result: dict[tuple[str, str, str], bool] = {}
        roles = ("V0", "V1", "V2_exp", "V2_control")
        for task_id, values in patterns.items():
            for role, value in zip(roles, values, strict=True):
                result[("chain-01", task_id, role)] = bool(value)
        return result

    strategy_patterns = {
        "ev1": (0, 0, 1, 0),
        "ev2": (0, 0, 1, 0),
        "ev3": (0, 0, 0, 0),
    }
    strategy_outcomes = eval_outcomes(strategy_patterns)

    def score_rsi(
        plan_id: str,
        *,
        config: dict[str, Any],
        outcomes: dict[tuple[str, str, str], bool],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        plan = build_evolution_plan({**config, "plan_id": plan_id}, repo=ROOT)
        receipts, updates = rsi_receipts(plan, eval_outcomes=outcomes)
        closure = rsi_stage_closure(plan, updates)
        report = score_evolution(
            plan,
            {"receipts": receipts, "updates": updates},
            stage_closure=closure,
        )
        return report, report["rsi"]

    low_strategy_config = explicit_rsi_config(
        "rsi-strategy-low",
        confidence=0.2,
        min_rsi_gain=0.3,
        min_strategy_gain=0.3,
        claim_mode="strategy",
    )
    low_report, low = score_rsi(
        "rsi-strategy-low",
        config=low_strategy_config,
        outcomes=strategy_outcomes,
    )
    high_report, high = score_rsi(
        "rsi-strategy-high",
        config={**low_strategy_config, "scoring": {**low_strategy_config["scoring"], "confidence": 0.999}},
        outcomes=strategy_outcomes,
    )
    assert low["delta_rsi"] == pytest.approx(2 / 3)
    assert low["delta_1"] == pytest.approx(2 / 3)
    assert low["first_round_gain"] == pytest.approx(0.0)
    assert low["direction_condition_met"] is False
    assert low["threshold_condition_met"] is True
    assert low["strategy_gain_condition_met"] is True
    assert low["strategy_criterion_met"] is True
    assert low["standard_conditions_met"] is False
    assert low["effect_conclusion_valid"] is True
    assert low["capability_improvement_supported"] is True
    assert low_report["capability_improvement_supported"] is True
    low_interval = low["delta_rsi_interval"]
    assert low_interval["method"] == "family_cluster_bootstrap"
    assert low_interval["clusters"] == 3
    assert low_interval["observed"] == pytest.approx(2 / 3)
    assert low_interval["lower"] == pytest.approx(0.5)
    assert low_interval["descriptive_only"] is False
    assert low_interval["inference_eligible"] is True
    assert high["delta_rsi"] == pytest.approx(2 / 3)
    assert high["threshold_condition_met"] is False
    assert high["strategy_gain_condition_met"] is False
    assert high["strategy_criterion_met"] is False
    assert high["effect_conclusion_valid"] is False
    assert high["capability_improvement_supported"] is False
    assert high_report["formal_conclusion_valid"] is True
    assert high_report["capability_improvement_supported"] is False
    high_interval = high["delta_rsi_interval"]
    assert high_interval["observed"] == pytest.approx(2 / 3)
    assert high_interval["lower"] == pytest.approx(0.0)
    assert high_interval["lower"] < low_interval["lower"]

    standard_patterns = {
        "ev1": (0, 1, 1, 0),
        "ev2": (0, 1, 1, 0),
        "ev3": (0, 0, 1, 0),
    }
    standard_outcomes = eval_outcomes(standard_patterns)
    low_standard_config = explicit_rsi_config(
        "rsi-standard-low",
        confidence=0.2,
        min_rsi_gain=0.2,
        claim_mode="standard",
    )
    low_standard_report, low_standard = score_rsi(
        "rsi-standard-low",
        config=low_standard_config,
        outcomes=standard_outcomes,
    )
    high_standard_report, high_standard = score_rsi(
        "rsi-standard-high",
        config={
            **low_standard_config,
            "scoring": {**low_standard_config["scoring"], "confidence": 0.999},
        },
        outcomes=standard_outcomes,
    )
    assert low_standard["delta_rsi"] == pytest.approx(1 / 3)
    assert low_standard["direction_condition_met"] is True
    assert low_standard["threshold_condition_met"] is True
    assert low_standard["standard_conditions_met"] is True
    assert low_standard["effect_conclusion_valid"] is True
    assert low_standard["capability_improvement_supported"] is True
    assert low_standard_report["capability_improvement_supported"] is True
    assert low_standard["delta_rsi_interval"]["observed"] == pytest.approx(1 / 3)
    assert low_standard["delta_rsi_interval"]["lower"] == pytest.approx(1 / 3)
    assert high_standard["threshold_condition_met"] is False
    assert high_standard["standard_conditions_met"] is False
    assert high_standard["capability_improvement_supported"] is False
    assert high_standard_report["formal_conclusion_valid"] is True
    assert high_standard_report["capability_improvement_supported"] is False
    assert high_standard["delta_rsi_interval"]["observed"] == pytest.approx(1 / 3)
    assert high_standard["delta_rsi_interval"]["lower"] == pytest.approx(0.0)

    related_plan = build_evolution_plan(
        explicit_rsi_config(
            "rsi-related-descriptive",
            eval_n=3,
            confidence=0.2,
            min_rsi_gain=0.2,
            claim_mode="strategy",
            related=True,
        ),
        repo=ROOT,
    )
    related_receipts, related_updates = rsi_receipts(
        related_plan, eval_outcomes=strategy_outcomes
    )
    related_closure = rsi_stage_closure(related_plan, related_updates)
    related_report = score_evolution(
        related_plan,
        {"receipts": related_receipts, "updates": related_updates},
        stage_closure=related_closure,
    )
    related = related_report["rsi"]
    assert related["delta_rsi"] == pytest.approx(2 / 3)
    related_interval = related["delta_rsi_interval"]
    assert related_interval["clusters"] == 2
    assert related_interval["calibrated"] is True
    assert related_interval["shared_lineage"] is True
    assert related_interval["cross_family_correlated"] is True
    assert related_interval["descriptive_only"] is True
    assert related_interval["inference_eligible"] is False
    assert related_interval["lower"] is not None
    assert related_interval["upper"] is not None
    assert related["threshold_condition_met"] is False
    assert related["strategy_gain_condition_met"] is False
    assert related["strategy_criterion_met"] is False
    assert related["effect_conclusion_valid"] is False
    assert related["capability_improvement_supported"] is False
    assert related["confirmatory_conclusion_valid"] is True
    assert related_report["formal_conclusion_valid"] is True
    assert related_report["capability_improvement_supported"] is False


@pytest.mark.parametrize(
    "aliases",
    [
        *_UNCALIBRATED_DECLARATIONS,
        {"calibrated": None},
        {"calibration": None},
        {"calibration": {"calibrated": None}},
        {"calibration": {"dev_set": "families-v1"}},
        {"interval_calibrated": None, "calibrated": False},
    ],
)
def test_plan_construction_defaults_interval_calibration_to_false(aliases: dict[str, Any]) -> None:
    for config in (si_config("cal-default-si"), rsi_config("cal-default-rsi")):
        plan = build_evolution_plan(with_calibration(config, **aliases), repo=ROOT)
        # RFC 8.1: a missing, null or empty-object declaration is uncalibrated.
        assert plan["scoring"]["interval_calibrated"] is False


def test_plan_construction_only_explicit_true_declares_calibration() -> None:
    base = si_config("cal-explicit", scoring={"families": {"fam": 1.0}})

    def frozen(aliases: dict[str, Any]) -> Any:
        plan = build_evolution_plan(with_calibration(base, **aliases), repo=ROOT)
        return plan["scoring"]["interval_calibrated"]

    # Supported aliases remain accepted while they agree.
    for aliases in (
        {"interval_calibrated": True},
        {"calibrated": True},
        {"calibration": True},
        {"calibration": {"calibrated": True, "dev_set": "families-v1"}},
        {"interval_calibrated": True, "calibrated": True},
        {"interval_calibrated": None, "calibrated": True},
        {"calibration": {}, "calibrated": True},
    ):
        assert frozen(aliases) is True
    assert frozen({"interval_calibrated": False, "calibrated": False}) is False

    # Disagreeing aliases are rejected before any dispatch.
    for conflict_aliases in (
        {"interval_calibrated": False, "calibrated": True},
        {"interval_calibrated": True, "calibration": {"calibrated": False}},
        {"calibrated": False, "interval_calibrated": None, "calibration": {"calibrated": True}},
    ):
        with pytest.raises(PlanValidationError, match="calibration declarations conflict"):
            frozen(conflict_aliases)

    # Strings, numbers and other truthy values never declare calibration.
    for value in (
        "true",
        "True",
        "yes",
        "1",
        "false",
        1,
        1.0,
        0,
        [True],
        {"calibrated": "true"},
        {"calibrated": 1},
    ):
        with pytest.raises(PlanValidationError, match="must be a boolean or calibration object"):
            frozen({"interval_calibrated": value})


def test_calibrated_si_supports_formal_conclusions() -> None:
    # Positive control for every withheld-conclusion case below.
    plan = calibrated_plan(three_family_si_config("cal-si-true"))
    assert_si_conclusions_supported(score_si_outcomes(plan, _SI_OUTCOMES))


@pytest.mark.parametrize("aliases", _UNCALIBRATED_DECLARATIONS, ids=_UNCALIBRATED_IDS)
def test_undeclared_si_keeps_observations_without_conclusions(aliases: dict[str, Any]) -> None:
    plan = undeclared_plan(three_family_si_config("cal-si-undeclared"), aliases)
    assert_si_observations_without_conclusions(
        score_si_outcomes(plan, _SI_OUTCOMES),
        calibrated=False,
        clusters=3,
        observed=2 / 3,
        bounded=True,
    )


def test_single_family_si_keeps_observations_without_conclusions() -> None:
    # Even an explicit true cannot bound a single independent source family.
    single = build_evolution_plan(
        explicit_si_config(
            "cal-single-family-si",
            pairs_n=1,
            confidence=0.2,
            min_si_gain=0.3,
            non_inferiority=0.5,
        ),
        repo=ROOT,
    )
    assert single["scoring"]["interval_calibrated"] is True
    assert_si_observations_without_conclusions(
        score_si_outcomes(single, {"p1": True}),
        calibrated=True,
        clusters=1,
        observed=1.0,
        bounded=False,
    )


@pytest.mark.parametrize("case", _LEGACY_CALIBRATION_EDITS, ids=lambda case: case[0])
def test_direct_si_scoring_treats_legacy_shapes_as_uncalibrated(
    case: tuple[str, PlanEdit],
) -> None:
    # Old plans and malformed declarations keep observations without conclusions.
    report = score_si_outcomes(
        refreeze_plan(calibrated_plan(three_family_si_config("cal-si-legacy")), case[1]),
        _SI_OUTCOMES,
    )
    assert_si_observations_without_conclusions(
        report, calibrated=False, clusters=3, observed=2 / 3, bounded=True
    )


def test_direct_si_scoring_honours_declaring_aliases() -> None:
    calibrated = calibrated_plan(three_family_si_config("cal-si-legacy"))
    # Supported aliases and the legacy top-level key still declare calibration.
    for _, edit in _DECLARING_CALIBRATION_EDITS:
        assert_si_conclusions_supported(
            score_si_outcomes(refreeze_plan(calibrated, edit), _SI_OUTCOMES)
        )
    # A top-level claim cannot override an explicit uncalibrated scoring block.
    report = score_si_outcomes(
        refreeze_plan(calibrated, _top_level_calibration_conflict), _SI_OUTCOMES
    )
    assert_si_observations_without_conclusions(
        report, calibrated=False, clusters=3, observed=2 / 3, bounded=True
    )


def test_calibrated_rsi_supports_formal_conclusions() -> None:
    # Positive controls for every withheld-conclusion case below.
    strategy = calibrated_plan(strategy_rsi_config("cal-rsi-strategy-true"))
    assert_rsi_conclusions_supported(
        score_rsi_patterns(strategy, _STRATEGY_OUTCOMES), observed=2 / 3, strategy_claim=True
    )
    standard = calibrated_plan(standard_rsi_config("cal-rsi-standard-true"))
    assert_rsi_conclusions_supported(
        score_rsi_patterns(standard, _STANDARD_OUTCOMES), observed=1 / 3, strategy_claim=False
    )


@pytest.mark.parametrize("aliases", _UNCALIBRATED_DECLARATIONS, ids=_UNCALIBRATED_IDS)
def test_undeclared_rsi_strategy_claim_withholds_conclusions(aliases: dict[str, Any]) -> None:
    plan = undeclared_plan(strategy_rsi_config("cal-rsi-strategy-undeclared"), aliases)
    report = score_rsi_patterns(plan, _STRATEGY_OUTCOMES)
    # No strategy improvement, formal effect or non-inferiority conclusion.
    assert report["rsi"]["strategy_criterion_met"] is False
    assert report["rsi"]["standard_conditions_met"] is False
    assert_rsi_observations_without_conclusions(
        report, calibrated=False, clusters=3, observed=2 / 3
    )


def test_single_family_rsi_strategy_claim_withholds_conclusions() -> None:
    # Even an explicit true cannot bound a single independent source family.
    single = build_evolution_plan(
        explicit_rsi_config(
            "cal-rsi-strategy-single-family",
            eval_n=1,
            confidence=0.2,
            min_rsi_gain=0.3,
            min_strategy_gain=0.3,
            claim_mode="strategy",
            non_inferiority=0.1,
        ),
        repo=ROOT,
    )
    assert single["scoring"]["interval_calibrated"] is True
    report = score_rsi_patterns(single, _STRATEGY_OUTCOMES)
    assert report["rsi"]["strategy_criterion_met"] is False
    assert_rsi_observations_without_conclusions(report, calibrated=True, clusters=1, observed=1.0)


@pytest.mark.parametrize("aliases", _UNCALIBRATED_DECLARATIONS, ids=_UNCALIBRATED_IDS)
def test_undeclared_rsi_standard_claim_withholds_conclusions(aliases: dict[str, Any]) -> None:
    plan = undeclared_plan(standard_rsi_config("cal-rsi-standard-undeclared"), aliases)
    report = score_rsi_patterns(plan, _STANDARD_OUTCOMES)
    # The point-estimate direction stays visible; no formal effect follows.
    assert report["rsi"]["direction_condition_met"] is True
    assert report["rsi"]["standard_conditions_met"] is False
    assert_rsi_observations_without_conclusions(
        report, calibrated=False, clusters=3, observed=1 / 3
    )


@pytest.mark.parametrize("case", _LEGACY_CALIBRATION_EDITS, ids=lambda case: case[0])
def test_direct_rsi_scoring_treats_legacy_shapes_as_uncalibrated(
    case: tuple[str, PlanEdit],
) -> None:
    report = score_rsi_patterns(
        refreeze_plan(calibrated_plan(strategy_rsi_config("cal-rsi-legacy")), case[1]),
        _STRATEGY_OUTCOMES,
    )
    assert report["rsi"]["strategy_criterion_met"] is False
    assert_rsi_observations_without_conclusions(
        report, calibrated=False, clusters=3, observed=2 / 3
    )


def test_direct_rsi_scoring_honours_declaring_aliases() -> None:
    calibrated = calibrated_plan(strategy_rsi_config("cal-rsi-legacy"))
    # Supported aliases and the legacy top-level key still declare calibration.
    for _, edit in _DECLARING_CALIBRATION_EDITS:
        assert_rsi_conclusions_supported(
            score_rsi_patterns(refreeze_plan(calibrated, edit), _STRATEGY_OUTCOMES),
            observed=2 / 3,
            strategy_claim=True,
        )
    # A top-level claim cannot override an explicit uncalibrated scoring block.
    report = score_rsi_patterns(
        refreeze_plan(calibrated, _top_level_calibration_conflict), _STRATEGY_OUTCOMES
    )
    assert report["rsi"]["delta_rsi_interval"]["calibrated"] is False
    assert report["rsi"]["strategy_criterion_met"] is False
