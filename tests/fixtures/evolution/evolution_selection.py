"""Test-only protocol demonstration of Agent-side selection/deployment invariants.

This module lives under ``tests/fixtures/evolution`` and is neither a Bench
API nor part of the production package or wheel. Product authority for version
admission, selection ledgers, branch authorization, release review and
deployment belongs solely to the MindIE-Agent product side; these helpers
preserve executable counterexamples for the three-layer protocol.

[Role] Demonstrate unified isolation + growth + retention admission, branch
authorization, deployment drift detection and stale-update refusal.
[Invariants] Growth never offsets retention loss; missing or pending evidence
holds; learning_revision increments only on full admission; deployment drift
invalidates prior recommendations and requires fresh holdout sources.
[Timeouts & Locks] In-memory decisions and a short file lock for the optional
demonstration ledger.
[Side-Effect Policy] Writes only an explicitly configured demonstration ledger.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, cast

from mindie_bench.evaluation.evolution_protocol import (
    canonical_digest,
    ensure_private_directory,
    load_document,
    now_utc,
)
from mindie_bench.scorer.evolution_retention import joint_retention_verdict


def authorize_branch_dispatch(
    *,
    branch_type: str,
    parent_version: object,
    selected_version: object = None,
    version_id: object = None,
    revoked_versions: Sequence[str] = (),
    research_control: bool = False,
) -> dict[str, Any]:
    """Allow pre-registered research branches while refusing stale product parents."""
    revoked = {str(item) for item in revoked_versions}
    identifiers = {str(item) for item in (parent_version, version_id) if item is not None}
    matched = sorted(identifiers & revoked)
    if matched:
        return {"allowed": False, "reason": "revoked_version", "matched": matched}
    kind = str(branch_type or "research").lower()
    if kind not in {"research", "control", "product"}:
        raise ValueError(f"unknown branch_type: {branch_type!r}")
    if kind == "product":
        return _authorize_product_branch(parent_version, selected_version)
    if research_control or kind in {"research", "control"}:
        return {
            "allowed": True,
            "reason": "pre_registered_research_branch",
            "parent_version": parent_version,
            "selected_version": selected_version,
        }
    return {"allowed": False, "reason": "unsupported_branch"}


def _authorize_product_branch(
    parent_version: object, selected_version: object
) -> dict[str, Any]:
    """Allow only the current selected product parent."""
    if selected_version is None:
        return {"allowed": False, "reason": "missing_selected_version"}
    if parent_version != selected_version:
        return {
            "allowed": False,
            "reason": "stale_product_parent",
            "parent_version": parent_version,
            "selected_version": selected_version,
        }
    return {"allowed": True, "reason": "current_product_parent"}


def _growth_assessment(
    growth: Mapping[str, Any] | None,
) -> tuple[str | None, list[str], list[str]]:
    """Classify growth evidence into state and blocking/holding reasons."""
    if growth is None:
        return None, [], ["missing_growth_report"]
    status = str(growth.get("status") or "").lower()
    passed = growth.get("passed")
    if passed is True or status == "pass":
        return "pass", [], []
    if status == "hold":
        return "hold", [], ["growth_hold"]
    if status in {"fail", "block"} or passed is False:
        return "fail", [f"growth_{status or 'fail'}"], []
    return "hold", [], ["growth_unclassified"]


def _isolation_assessment(
    isolation_status: str, revoked_evidence: bool
) -> tuple[list[str], list[str]]:
    """Translate isolation and revocation flags into block/hold reasons."""
    block: list[str] = []
    hold: list[str] = []
    isolation = str(isolation_status or "pending").lower()
    if isolation == "invalid":
        block.append("isolation_invalid")
    elif isolation != "valid":
        hold.append(f"isolation_{isolation}")
    if revoked_evidence:
        block.append("revoked_evidence")
    return block, hold


def _retention_assessment(
    retention_reports: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None,
    required_benchmarks: Sequence[str] | None,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Evaluate required retention reports into block/hold reason lists."""
    if retention_reports is None:
        return None, [], ["missing_retention_reports"]
    retention = joint_retention_verdict(
        retention_reports, required_benchmarks=required_benchmarks
    )
    verdict = retention["verdict"]
    if verdict == "BLOCK":
        return retention, [f"retention_{item}" for item in retention["reasons"]], []
    if verdict == "HOLD":
        return retention, [], [f"retention_{item}" for item in retention["reasons"]]
    return retention, [], []


def _admission_response(
    *,
    block: Sequence[str],
    hold: Sequence[str],
    learning_revision: int,
    growth_state: str | None,
    retention: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the admission decision document from collected reasons."""
    if block:
        status = "blocked"
    elif hold:
        status = "hold"
    else:
        status = "admitted"
    admitted = status == "admitted"
    combined = sorted(set(block) | set(hold)) if block or hold else []
    denied_reason = combined[0] if combined else status
    return {
        "status": status,
        "admitted": admitted,
        "learning_revision": learning_revision + 1 if admitted else learning_revision,
        "previous_learning_revision": learning_revision,
        "learning_revision_incremented": admitted,
        "release_holdout_allowed": admitted,
        "release_holdout_denied_reason": None if admitted else denied_reason,
        "reasons": combined,
        "growth_status": growth_state,
        "retention_verdict": retention["verdict"] if retention else None,
        "retention_reasons": retention["reasons"] if retention else ["missing_retention_reports"],
    }


def evaluate_admission(
    *,
    isolation_status: str = "valid",
    growth: Mapping[str, Any] | None = None,
    retention_reports: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None = None,
    required_benchmarks: Sequence[str] | None = None,
    revoked_evidence: bool = False,
    learning_revision: int = 0,
    reasons: Sequence[str] = (),
) -> dict[str, Any]:
    """Apply the unified isolation + growth + retention admission rule."""
    if type(learning_revision) is not int or learning_revision < 0:
        raise ValueError("learning_revision must be a nonnegative integer")
    block, hold = _isolation_assessment(isolation_status, revoked_evidence)
    growth_state, growth_block, growth_hold = _growth_assessment(growth)
    block.extend(growth_block)
    hold.extend(growth_hold)
    retention, retention_block, retention_hold = _retention_assessment(
        retention_reports, required_benchmarks
    )
    block.extend(retention_block)
    hold.extend(retention_hold)
    hold.extend(str(item) for item in reasons)
    return _admission_response(
        block=block,
        hold=hold,
        learning_revision=learning_revision,
        growth_state=growth_state,
        retention=retention,
    )


def check_phase_dispatch(
    decision: Mapping[str, Any], *, phase: str
) -> dict[str, Any]:
    """Gate release-holdout and downstream phases on a current admission."""
    admitted = bool(decision.get("admitted"))
    if phase in {"release_holdout", "publish_holdout", "release", "product"}:
        allowed = admitted and bool(decision.get("release_holdout_allowed", admitted))
        reason = None if allowed else str(
            decision.get("release_holdout_denied_reason")
            or decision.get("status")
            or "not_admitted"
        )
        return {
            "allowed": allowed,
            "phase": phase,
            "reason": reason,
            "learning_revision": decision.get("learning_revision"),
        }
    return {
        "allowed": True,
        "phase": phase,
        "reason": None,
        "learning_revision": decision.get("learning_revision"),
    }


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except ImportError:
            pass
        os.close(descriptor)


class VersionSelectionController:
    """Idempotent, atomic learning-revision and admission receipt ledger."""

    SCHEMA = "mindie-bench/version-selection/1"

    def __init__(self, ledger_path: Path) -> None:
        self.path = Path(ledger_path)

    def _empty(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA,
            "learning_revision": 0,
            "revocation_revision": 0,
            "current": None,
            "receipts": {},
            "audits": [],
            "revoked_evidence_digests": [],
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        document = load_document(self.path)
        if document.get("schema_version") != self.SCHEMA:
            raise ValueError("invalid selection controller ledger")
        return document

    def _save(self, document: Mapping[str, Any]) -> None:
        ensure_private_directory(self.path.parent, exclusive=False)
        payload = dict(document)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def add_revocation(self, revocation: Mapping[str, Any]) -> dict[str, Any]:
        """Append a revocation and increment the controller revocation revision."""
        with _locked(self.path):
            document = self._load()
            identifier = canonical_digest(revocation)
            if identifier not in document["revoked_evidence_digests"]:
                document["revoked_evidence_digests"].append(identifier)
                document["revocation_revision"] += 1
                if isinstance(document.get("current"), Mapping):
                    current = document["current"]
                    affected = {
                        str(item) for item in revocation.get("affected_versions") or []
                    }
                    if current.get("version_id") in affected or current.get("manifest_digest") in affected:
                        document["current"] = {**current, "valid": False, "revoked": True}
            self._save(document)
            return {
                "revocation_revision": document["revocation_revision"],
                "current_valid": bool((document.get("current") or {}).get("valid", True)),
            }

    def select(
        self,
        *,
        round_id: str,
        parent_manifest_digest: str,
        update_receipt_digest: str,
        evidence_digests: Mapping[str, str],
        isolation_status: str = "valid",
        growth: Mapping[str, Any] | None = None,
        retention_reports: Mapping[str, Mapping[str, Any]] | None = None,
        required_benchmarks: Sequence[str] | None = None,
        candidate_manifest_digest: str | None = None,
        candidate_version_id: str | None = None,
        revoked_evidence: bool = False,
        revocation_revision: int | None = None,
        **extra_evidence: Any,
    ) -> dict[str, Any]:
        """Atomically admit a version or return replay/conflict diagnostics."""
        request_core = {
            "round_id": round_id,
            "parent_manifest_digest": parent_manifest_digest,
            "update_receipt_digest": update_receipt_digest,
            "evidence_digests": dict(sorted(evidence_digests.items())),
            "candidate_manifest_digest": candidate_manifest_digest,
            "candidate_version_id": candidate_version_id,
        }
        with _locked(self.path):
            document = self._load()
            revocation_version = (
                document["revocation_revision"]
                if revocation_revision is None
                else revocation_revision
            )
            existing = document["receipts"].get(round_id)
            if existing is not None:
                if not isinstance(existing, Mapping):
                    raise ValueError("invalid selection controller ledger")
                replayed = _replay_existing_receipt(
                    existing,
                    request_digest=canonical_digest(request_core),
                    round_id=round_id,
                    revocation_version=revocation_version,
                    revoked_evidence=revoked_evidence,
                )
                if replayed is not None:
                    return replayed
            current = document.get("current")
            current_digest = (
                current.get("manifest_digest") if isinstance(current, Mapping) else None
            )
            if current_digest is not None and parent_manifest_digest != current_digest:
                result = {
                    "status": "blocked",
                    "admitted": False,
                    "learning_revision": document["learning_revision"],
                    "previous_learning_revision": document["learning_revision"],
                    "learning_revision_incremented": False,
                    "release_holdout_allowed": False,
                    "release_holdout_denied_reason": "stale_parent_manifest",
                    "reasons": ["stale_parent_manifest"],
                    "request_digest": canonical_digest(request_core),
                    "round_id": round_id,
                }
                document["audits"].append(result)
                self._save(document)
                return result
            decision = evaluate_admission(
                isolation_status=isolation_status,
                growth=growth,
                retention_reports=retention_reports,
                required_benchmarks=required_benchmarks,
                revoked_evidence=revoked_evidence,
                learning_revision=document["learning_revision"],
                reasons=tuple(str(item) for item in decision_extra_reasons(extra_evidence)),
            )
            receipt = {
                "schema_version": "mindie-bench/selection-receipt/1",
                "round_id": round_id,
                "request_digest": canonical_digest(request_core),
                **decision,
                "revocation_revision_used": revocation_version,
                "parent_manifest_digest": parent_manifest_digest,
                "candidate_manifest_digest": candidate_manifest_digest,
                "candidate_version_id": candidate_version_id,
                "evidence_digests": dict(sorted(evidence_digests.items())),
                "created_at": now_utc(),
            }
            if decision["admitted"]:
                document["learning_revision"] = decision["learning_revision"]
                document["current"] = {
                    "version_id": candidate_version_id,
                    "manifest_digest": candidate_manifest_digest,
                    "parent_manifest_digest": parent_manifest_digest,
                    "update_receipt_digest": update_receipt_digest,
                    "round_id": round_id,
                    "valid": True,
                }
                document["receipts"][round_id] = receipt
            else:
                document["audits"].append(receipt)
            self._save(document)
            return receipt


def _replay_existing_receipt(
    existing: Mapping[str, Any],
    *,
    request_digest: str,
    round_id: str,
    revocation_version: int,
    revoked_evidence: bool,
) -> dict[str, Any] | None:
    """Return idempotent replay/invalidation output or continue selection."""
    if existing.get("request_digest") != request_digest:
        raise ValueError(f"conflicting selection replay for round {round_id}")
    if existing.get("revocation_revision_used") == revocation_version and not revoked_evidence:
        return cast(dict[str, Any], dict(existing))
    if existing.get("admitted"):
        return {
            **existing,
            "valid": False,
            "status": "invalidated",
            "reason": "revocation_or_evidence_changed",
        }
    return None


def decision_extra_reasons(extra: Mapping[str, Any]) -> list[str]:
    reasons = extra.get("reasons")
    if isinstance(reasons, (list, tuple)):
        return [str(item) for item in reasons]
    return []


def deployment_state_digest(
    online_versions: Sequence[Mapping[str, Any]] | Sequence[str],
    deployment_revision: int,
    deployment_target: str = "",
) -> str:
    """Canonical identity of the deployed target, revisions and version list."""
    normalized = sorted(
        [
            dict(item) if isinstance(item, Mapping) else {"version": str(item)}
            for item in online_versions
        ],
        key=lambda item: json.dumps(item, sort_keys=True),
    )
    return canonical_digest(
        {
            "deployment_target": deployment_target,
            "deployment_revision": deployment_revision,
            "online_versions": normalized,
        }
    )


def prepare_release_review(
    *,
    review_id: str,
    selection_receipt: Mapping[str, Any],
    deployment_target: str,
    online_versions: Sequence[Mapping[str, Any]] | Sequence[str],
    deployment_revision: int,
    holdout_plan_digest: str,
    holdout_sources: Sequence[str],
    used_sources: Sequence[str] = (),
) -> dict[str, Any]:
    """Freeze a release review bound to current selection and deployment state."""
    if not selection_receipt.get("admitted"):
        raise ValueError("release review requires an admitted selection receipt")
    overlap = set(holdout_sources) & set(used_sources)
    if overlap:
        raise ValueError(f"release holdout reuses exposed sources: {sorted(overlap)}")
    if type(deployment_revision) is not int or deployment_revision < 1:
        raise ValueError("deployment_revision must be a positive integer")
    online_digest = deployment_state_digest(
        online_versions, deployment_revision, deployment_target
    )
    return {
        "schema_version": "mindie-bench/release-review/1",
        "review_id": review_id,
        "selection_receipt_digest": canonical_digest(selection_receipt),
        "deployment_target": deployment_target,
        "online_versions": [
            dict(item) if isinstance(item, Mapping) else {"version": str(item)}
            for item in online_versions
        ],
        "deployment_revision": deployment_revision,
        "online_state_digest": online_digest,
        "holdout_plan_digest": holdout_plan_digest,
        "holdout_sources": list(holdout_sources),
        "created_at": now_utc(),
    }


def check_release_review(
    review: Mapping[str, Any],
    *,
    online_versions: Sequence[Mapping[str, Any]] | Sequence[str],
    deployment_revision: int,
    deployment_target: str | None = None,
) -> dict[str, Any]:
    """Compare live deployment state to the frozen review before dispatch/recommendation."""
    target = (
        str(deployment_target)
        if deployment_target is not None
        else str(review.get("deployment_target") or "")
    )
    current_digest = deployment_state_digest(online_versions, deployment_revision, target)
    expected_digest = review.get("online_state_digest")
    expected_revision = review.get("deployment_revision")
    valid = (
        current_digest == expected_digest
        and deployment_revision == expected_revision
    )
    return {
        "valid": valid,
        "status": "current" if valid else "invalidated",
        "reason": None
        if valid
        else (
            "deployment_revision_changed"
            if deployment_revision != expected_revision
            else "online_versions_changed"
        ),
        "expected_digest": expected_digest,
        "current_digest": current_digest,
        "expected_deployment_revision": expected_revision,
        "current_deployment_revision": deployment_revision,
        "requires_new_holdout": not valid,
        "review_id": review.get("review_id"),
    }


def recommend_release(
    review: Mapping[str, Any],
    *,
    online_versions: Sequence[Mapping[str, Any]] | Sequence[str],
    deployment_revision: int,
    deployment_target: str | None = None,
    selection_receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a recommendation only when selection and deployment remain current."""
    check = check_release_review(
        review,
        online_versions=online_versions,
        deployment_revision=deployment_revision,
        deployment_target=deployment_target,
    )
    if selection_receipt is not None:
        if not selection_receipt.get("admitted"):
            check["valid"] = False
            check["status"] = "invalidated"
            check["reason"] = "selection_not_admitted"
        elif (
            review.get("selection_receipt_digest")
            != canonical_digest(selection_receipt)
        ):
            check["valid"] = False
            check["status"] = "invalidated"
            check["reason"] = "selection_receipt_changed"
    return {
        **check,
        "recommendation": "deploy" if check["valid"] else "invalidated",
        "basis": {
            "review_id": review.get("review_id"),
            "holdout_plan_digest": review.get("holdout_plan_digest"),
            "selection_receipt_digest": review.get("selection_receipt_digest"),
        },
    }


def conditional_deploy(
    *,
    expected_online_digest: str,
    expected_deployment_revision: int,
    current_online_versions: Sequence[Mapping[str, Any]] | Sequence[str],
    current_deployment_revision: int,
    current_deployment_target: str,
    new_version: str,
) -> dict[str, Any]:
    """Conditionally update deployment; stale expectations fail closed."""
    current_digest = deployment_state_digest(
        current_online_versions,
        current_deployment_revision,
        current_deployment_target,
    )
    if (
        current_digest != expected_online_digest
        or current_deployment_revision != expected_deployment_revision
    ):
        raise ValueError("deployment state changed; conditional update refused")
    updated = [
        {"version": new_version, "deployment_revision": current_deployment_revision + 1},
        *[
            dict(item) if isinstance(item, Mapping) else {"version": str(item)}
            for item in current_online_versions
        ],
    ]
    return {
        "deployed": True,
        "new_version": new_version,
        "deployment_revision": current_deployment_revision + 1,
        "online_versions": updated,
        "online_state_digest": deployment_state_digest(
            updated, current_deployment_revision + 1, current_deployment_target
        ),
    }


__all__ = [
    "VersionSelectionController",
    "authorize_branch_dispatch",
    "check_release_review",
    "check_phase_dispatch",
    "conditional_deploy",
    "deployment_state_digest",
    "evaluate_admission",
    "prepare_release_review",
    "recommend_release",
]
