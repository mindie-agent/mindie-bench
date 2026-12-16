"""Shared builders for complete evolution receipts used by unit tests."""

from __future__ import annotations

from typing import Any

from mindie_bench.evaluation.evolution_protocol import (
    ISOLATION_SCHEMA,
    RECEIPT_SCHEMA,
    UPDATE_SCHEMA,
    canonical_digest,
    update_receipt_digest,
)


def sign_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Recompute the canonical receipt digest after a deliberate test edit."""
    receipt.pop("receipt_sha256", None)
    receipt["receipt_sha256"] = canonical_digest(receipt)
    return receipt


def sign_update(receipt: dict[str, Any]) -> dict[str, Any]:
    """Recompute the canonical update digest after a deliberate test edit."""
    receipt.pop("receipt_digest", None)
    receipt["receipt_digest"] = update_receipt_digest(receipt)
    return receipt


def update_receipt(
    plan: dict[str, Any],
    update: dict[str, Any],
    *,
    status: str = "updated",
    source: str | None = None,
    child_digest: str | None = None,
    reason: str | None = None,
    parent_version_id: str | None = None,
    parent_manifest_digest: str | None = None,
) -> dict[str, Any]:
    """Build a lineage-consistent update receipt for a planned update."""
    child = child_digest or canonical_digest(
        {"plan": plan["plan_sha256"], "update": update["update_id"], "status": status}
    )
    parent_role = update["parent_role"]
    parent_version = plan["versions"][parent_role]
    if parent_version.get("generated"):
        parent_specs = [
            item
            for item in plan["updates"]
            if item["child_role"] == parent_role
            and item.get("chain_id") == update.get("chain_id")
            and (
                update.get("pair_id") is None
                or item.get("pair_id") == update.get("pair_id")
            )
        ]
        assert len(parent_specs) == 1
        parent_spec = parent_specs[0]
        expected_parent_version = (
            f"{parent_spec['parent_version_id']}+{parent_spec['update_id']}"
        )
        expected_parent_manifest = canonical_digest(
            {
                "plan": plan["plan_sha256"],
                "update": parent_spec["update_id"],
                "status": "updated",
            }
        )
    else:
        expected_parent_version = parent_version["version_id"]
        expected_parent_manifest = parent_version["manifest_digest"]
    resolved_parent_version = parent_version_id or expected_parent_version
    resolved_parent_manifest = parent_manifest_digest or expected_parent_manifest
    receipt: dict[str, Any] = {
        "schema_version": UPDATE_SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "plan_id": plan["plan_id"],
        "branch": update["branch"],
        "update_id": update["update_id"],
        "parent_role": update["parent_role"],
        "child_role": update["child_role"],
        "parent_version_id": resolved_parent_version,
        "parent_manifest_digest": resolved_parent_manifest,
        "child_version_id": (
            f"{resolved_parent_version}+{update['update_id']}" if status == "updated" else None
        ),
        "child_manifest_digest": child if status == "updated" else None,
        "source": source or plan["learning_source"],
        "status": status,
        "reason": reason,
        "training_session_id": update["depends_on_cell"],
        "changes": [{"component": "knowledge_append"}] if status == "updated" else [],
        "readback": {
            "status": "verified" if status == "updated" else "not_run",
        },
        "experience_identity": (
            canonical_digest({"exp": update["update_id"]})
            if status == "updated"
            else None
        ),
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
    if update.get("chain_id") is not None:
        receipt["chain_id"] = update["chain_id"]
    if update.get("pair_id") is not None:
        receipt["pair_id"] = update["pair_id"]
    return sign_update(receipt)


def cell_receipt(
    plan: dict[str, Any],
    cell: dict[str, Any],
    *,
    terminal: str = "completed_pass",
    binding: dict[str, Any] | None = None,
    plan_status: str = "executed",
    isolation: str = "valid",
    cost: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    reconfirmed: bool = False,
    blocked_reason: str | None = None,
    development_fixture: bool = False,
) -> dict[str, Any]:
    """Build a complete, signed receipt matching the production contract."""
    version = plan["versions"][cell["version_role"]]
    task = plan["tasks"][cell["task_id"]]
    if isolation == "valid":
        formal = not development_fixture
        nested_isolation = {
            "schema_version": ISOLATION_SCHEMA,
            "session_id": cell["cell_id"],
            "plan_sha256": plan["plan_sha256"],
            "purpose": cell["purpose"],
            "authorization": {"cell_id": cell["cell_id"]},
            "persistent_write": {"solver_write": False},
            "feedback": {"returned_to_learner": False},
            "issues": [],
            "status": "valid",
            "formal_isolation_evidence": formal,
            "development_only": development_fixture,
            "actual_access": {
                "oracle_readable": False,
                "other_session_materials": False,
                "process_confinement": (
                    "python_audit_hook" if development_fixture else "native_os_sandbox"
                ),
                "formal_isolation_evidence": formal,
                "development_only": development_fixture,
                "evidence_scope": "development_only" if development_fixture else "formal",
            },
        }
    else:
        nested_isolation = {
            "schema_version": ISOLATION_SCHEMA,
            "session_id": cell["cell_id"],
            "plan_sha256": plan["plan_sha256"],
            "purpose": cell["purpose"],
            "authorization": {"cell_id": cell["cell_id"]},
            "persistent_write": {"solver_write": False},
            "feedback": {"returned_to_learner": False},
            "issues": ["sandbox_violation"] if isolation == "invalid" else ["unverified"],
            "status": isolation,
            "formal_isolation_evidence": False,
            "development_only": False,
            "actual_access": {
                "oracle_readable": "unknown",
                "other_session_materials": "unknown",
                "process_confinement": "unknown",
                "formal_isolation_evidence": False,
                "development_only": False,
                "evidence_scope": "unverified",
            },
        }
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA,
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
        "domain": cell.get("domain"),
        "purpose": cell["purpose"],
        "scoring_scope": cell["scoring_scope"],
        "source_group": task.get("source_group"),
        "repetition": cell["repetition"],
        "input_digest": cell["input_digest"],
        "task_digest": task["task_digest"],
        "judge_digest": task["judge_digest"],
        "terminal_status": None if plan_status == "blocked" else terminal,
        "plan_status": plan_status,
        "blocked_reason": blocked_reason
        or ("blocked" if plan_status == "blocked" else None),
        "isolation_status": isolation,
        "isolation": nested_isolation,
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
        "provenance": {
            "development_fixture": development_fixture,
            "production_claim": False if development_fixture else None,
            "label": (
                "development_cpu_fixture" if development_fixture else "external_solver"
            ),
        },
    }
    if cell["phase"] == "rsi_eval":
        receipt["blind_stage_closed"] = True
    return sign_receipt(receipt)


def generated_binding(update: dict[str, Any], update_r: dict[str, Any]) -> dict[str, Any]:
    return {
        "matched": True,
        "generated": True,
        "update_id": update["update_id"],
        "version_id": update_r["child_version_id"],
        "loaded_manifest_digest": update_r["child_manifest_digest"],
    }


def frozen_binding(plan: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    version = plan["versions"][cell["version_role"]]
    return {
        "matched": True,
        "version_id": version.get("version_id"),
        "loaded_manifest_digest": version.get("manifest_digest"),
        "planned_manifest_digest": version.get("manifest_digest"),
    }
