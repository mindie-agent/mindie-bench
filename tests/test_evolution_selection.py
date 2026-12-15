"""Admission, controller replay, branch authorization and deployment drift checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from mindie_bench.evaluation.evolution_source_audit import audit_cross_benchmark_sources

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "tests/fixtures/evolution/evolution_selection.py"


def _load_protocol_demo() -> ModuleType:
    """Load the test-only selection/deployment protocol demonstration."""
    spec = importlib.util.spec_from_file_location(
        "evolution_selection_protocol_demo", DEMO_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load selection protocol demo: {DEMO_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DEMO = _load_protocol_demo()
VersionSelectionController = _DEMO.VersionSelectionController
authorize_branch_dispatch = _DEMO.authorize_branch_dispatch
check_phase_dispatch = _DEMO.check_phase_dispatch
check_release_review = _DEMO.check_release_review
conditional_deploy = _DEMO.conditional_deploy
deployment_state_digest = _DEMO.deployment_state_digest
evaluate_admission = _DEMO.evaluate_admission
prepare_release_review = _DEMO.prepare_release_review
recommend_release = _DEMO.recommend_release


def selection_receipt(
    *,
    admitted: bool = True,
    manifest: str = "b" * 64,
    version: str = "V1",
) -> dict[str, Any]:
    return {
        "schema_version": "mindie-bench/selection-receipt/1",
        "round_id": "round-1",
        "admitted": admitted,
        "learning_revision": 1 if admitted else 0,
        "candidate_manifest_digest": manifest,
        "candidate_version_id": version,
    }


def test_unified_admission_growth_pass_retention_hold_denies_release_holdout() -> None:
    growth_pass = {"status": "pass", "passed": True}
    retention_hold = {"benchmark_id": "mindie-bench", "verdict": "HOLD", "required": True}
    denied = evaluate_admission(
        isolation_status="valid",
        growth=growth_pass,
        retention_reports={"mindie-bench": retention_hold},
        learning_revision=4,
    )
    assert denied["status"] == "hold"
    assert denied["admitted"] is False
    assert denied["learning_revision"] == 4
    assert denied["previous_learning_revision"] == 4
    assert denied["learning_revision_incremented"] is False
    assert denied["release_holdout_allowed"] is False
    assert check_phase_dispatch(denied, phase="release_holdout")["allowed"] is False
    admitted = evaluate_admission(
        isolation_status="valid",
        growth=growth_pass,
        retention_reports={"mindie-bench": {"verdict": "CLEAR", "required": True}},
        learning_revision=4,
    )
    assert admitted["admitted"] is True
    assert admitted["learning_revision"] == 5
    assert admitted["learning_revision_incremented"] is True
    assert check_phase_dispatch(admitted, phase="release_holdout")["allowed"] is True
    blocked = evaluate_admission(
        isolation_status="valid",
        growth=growth_pass,
        retention_reports={"other": {"verdict": "BLOCK"}, "mindie-bench": {"verdict": "CLEAR"}},
        required_benchmarks=["mindie-bench", "other"],
    )
    assert blocked["status"] == "blocked" and not blocked["admitted"]
    pending = evaluate_admission(
        isolation_status="pending",
        growth=growth_pass,
        retention_reports={"mindie-bench": {"verdict": "CLEAR"}},
    )
    assert pending["status"] == "hold" and not pending["admitted"]
    revoked = evaluate_admission(
        isolation_status="valid",
        growth=growth_pass,
        retention_reports={"mindie-bench": {"verdict": "CLEAR"}},
        revoked_evidence=True,
    )
    assert revoked["status"] == "blocked" and not revoked["admitted"]
    # Growth never offsets retention loss.
    growth_ok_retention_block = evaluate_admission(
        isolation_status="valid",
        growth=growth_pass,
        retention_reports={"mindie-bench": {"verdict": "BLOCK"}},
    )
    assert growth_ok_retention_block["status"] == "blocked"


def test_selection_controller_atomic_replay_conflict_and_revocation(tmp_path: Path) -> None:
    controller = VersionSelectionController(tmp_path / "selection.json")
    request = {
        "round_id": "round-1",
        "parent_manifest_digest": "a" * 64,
        "update_receipt_digest": "c" * 64,
        "evidence_digests": {"growth": "d" * 64, "retention": "e" * 64},
        "isolation_status": "valid",
        "growth": {"status": "pass", "passed": True},
        "retention_reports": {"mindie-bench": {"verdict": "CLEAR"}},
        "required_benchmarks": ["mindie-bench"],
        "candidate_manifest_digest": "b" * 64,
        "candidate_version_id": "V1",
    }
    first = controller.select(**request)
    assert first["admitted"] is True and first["learning_revision"] == 1
    replay = controller.select(**request)
    assert replay["admitted"] is True and replay["learning_revision"] == 1
    policy = (tmp_path / "selection.json").read_text(encoding="utf-8")
    assert '"learning_revision": 1' in policy
    with pytest.raises(ValueError, match="conflicting selection replay"):
        controller.select(**{**request, "update_receipt_digest": "f" * 64})
    # Growth pass + retention HOLD only writes audit state and keeps revision.
    hold_controller = VersionSelectionController(tmp_path / "hold.json")
    held = hold_controller.select(
        **{
            **request,
            "round_id": "round-hold",
            "parent_manifest_digest": "a" * 64,
            "retention_reports": {"mindie-bench": {"verdict": "HOLD"}},
        }
    )
    assert held["admitted"] is False and held["learning_revision"] == 0
    assert '"learning_revision": 0' in (tmp_path / "hold.json").read_text(encoding="utf-8")
    # A stale parent cannot advance after a version was selected.
    current = controller.select(
        **{
            **request,
            "round_id": "round-2",
            "parent_manifest_digest": "a" * 64,
            "candidate_manifest_digest": "9" * 64,
        }
    )
    assert current["admitted"] is False
    assert "stale_parent_manifest" in current["reasons"]
    # Late revocation invalidates the current selection and replay.
    revoked = controller.add_revocation({"affected_versions": ["V1"]})
    assert revoked["current_valid"] is False
    invalidated = controller.select(**request)
    assert invalidated["valid"] is False
    assert invalidated["status"] == "invalidated"


def test_branch_permissions_and_revocation() -> None:
    assert authorize_branch_dispatch(
        branch_type="product", parent_version="V0", selected_version="V1"
    )["allowed"] is False
    assert authorize_branch_dispatch(
        branch_type="product", parent_version="V1", selected_version="V1"
    )["allowed"] is True
    # Product selected V1; research control branch may still start from V0.
    control = authorize_branch_dispatch(
        branch_type="research",
        parent_version="V0",
        selected_version="V1",
        research_control=True,
    )
    assert control["allowed"] is True and control["reason"] == "pre_registered_research_branch"
    assert authorize_branch_dispatch(
        branch_type="research",
        parent_version="V1",
        selected_version="V1",
        revoked_versions=["V1"],
    )["allowed"] is False
    assert authorize_branch_dispatch(
        branch_type="product",
        parent_version="V0",
        selected_version="V0",
        revoked_versions=["V0"],
    )["allowed"] is False


def test_deployment_drift_v3_v4_v3_invalidates_recommendation_and_holdout() -> None:
    selection = selection_receipt(admitted=True)
    review = prepare_release_review(
        review_id="review-1",
        selection_receipt=selection,
        deployment_target="prod-a2",
        online_versions=[{"version": "V3"}],
        deployment_revision=1,
        holdout_plan_digest="f" * 64,
        holdout_sources=["heldout-001", "heldout-002"],
        used_sources=["dev-001"],
    )
    assert check_release_review(
        review,
        online_versions=[{"version": "V3"}],
        deployment_revision=1,
    )["valid"] is True
    recommendation = recommend_release(
        review,
        online_versions=[{"version": "V3"}],
        deployment_revision=1,
        selection_receipt=selection,
    )
    assert recommendation["recommendation"] == "deploy"
    # V3 -> V4 -> V3 returns to the same version name, but deployment_revision changed.
    assert deployment_state_digest([{"version": "V3"}], 1, "prod-a2") != deployment_state_digest(
        [{"version": "V3"}], 3, "prod-a2"
    )
    drifted = check_release_review(
        review,
        online_versions=[{"version": "V3"}],
        deployment_revision=3,
    )
    assert drifted["valid"] is False
    assert drifted["status"] == "invalidated"
    assert drifted["requires_new_holdout"] is True
    stale_recommendation = recommend_release(
        review,
        online_versions=[{"version": "V3"}],
        deployment_revision=3,
        selection_receipt=selection,
    )
    assert stale_recommendation["recommendation"] == "invalidated"
    with pytest.raises(ValueError, match="holdout reuses"):
        prepare_release_review(
            review_id="review-2",
            selection_receipt=selection,
            deployment_target="prod-a2",
            online_versions=[{"version": "V3"}],
            deployment_revision=3,
            holdout_plan_digest="f" * 64,
            holdout_sources=["heldout-001"],
            used_sources=["heldout-001"],
        )
    with pytest.raises(ValueError, match="conditional update refused"):
        conditional_deploy(
            expected_online_digest="0" * 64,
            expected_deployment_revision=1,
            current_online_versions=[{"version": "V3"}],
            current_deployment_revision=3,
            current_deployment_target="prod-a2",
            new_version="V4",
        )
    expected_digest = deployment_state_digest([{"version": "V3"}], 3, "prod-a2")
    deployed = conditional_deploy(
        expected_online_digest=expected_digest,
        expected_deployment_revision=3,
        current_online_versions=[{"version": "V3"}],
        current_deployment_revision=3,
        current_deployment_target="prod-a2",
        new_version="V4",
    )
    assert deployed["deployed"] is True and deployed["deployment_revision"] == 4
    with pytest.raises(ValueError, match="admitted selection"):
        prepare_release_review(
            review_id="no-selection",
            selection_receipt=selection_receipt(admitted=False),
            deployment_target="prod-a2",
            online_versions=[{"version": "V3"}],
            deployment_revision=1,
            holdout_plan_digest="f" * 64,
            holdout_sources=["heldout-003"],
        )


def test_cross_benchmark_source_conflicts_and_media_derivatives() -> None:
    clean = audit_cross_benchmark_sources(
        [
            {"benchmark_id": "b1", "task_id": "learn-1", "purpose": "learn", "patch_digest": "p1"},
            {"benchmark_id": "b2", "task_id": "hold-1", "purpose": "holdout", "patch_digest": "p2"},
        ]
    )
    assert clean["status"] == "clean" and clean["benchmarks"] == ["b1", "b2"]
    with pytest.raises(ValueError, match="cross-benchmark source conflict"):
        audit_cross_benchmark_sources(
            [
                {"benchmark_id": "bench-a", "task_id": "train-1", "purpose": "learn", "patch_digest": "same-patch"},
                {"benchmark_id": "bench-b", "task_id": "release-9", "purpose": "publish", "patch_digest": "same-patch"},
            ]
        )
    with pytest.raises(ValueError, match="cross-benchmark source conflict"):
        audit_cross_benchmark_sources(
            [
                {"benchmark_id": "bench-a", "task_id": "train-1", "purpose": "train", "media_source_id": "clip-9"},
                {"benchmark_id": "bench-b", "task_id": "release-9", "purpose": "holdout", "source_id": "derived-1", "derived_from": "clip-9"},
            ]
        )


def test_cross_benchmark_source_audit_rejects_malformed_records() -> None:
    with pytest.raises(ValueError, match="must be objects"):
        audit_cross_benchmark_sources(["not-a-mapping"])  # type: ignore[list-item]
    for row in (
        {"task_id": "learn-1", "purpose": "learn"},
        {"benchmark_id": "bench-a", "purpose": "learn"},
        {"benchmark_id": "bench-a", "task_id": "learn-1", "purpose": "unknown"},
    ):
        with pytest.raises(ValueError, match="needs benchmark_id, task_id and purpose"):
            audit_cross_benchmark_sources([row])
