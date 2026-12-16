"""Load, bind and qualify evolution evidence before scoring.

[Role] Read run artifacts (receipts, update receipts, stage closure and
revocations), enforce plan/version/input binding and propagate revocations.
[Invariants] Raw outcomes and costs are preserved; isolation status stays
separate from the business terminal state; duplicate identical evidence is
settled once while conflicting duplicates are rejected.
[Timeouts & Locks] Local bounded reads and pure transforms.
[Side-Effect Policy] Read-only apart from caller-requested report writing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_bench.evaluation.evolution_protocol import (
    ISOLATION_INVALID_MARKERS,
    ISOLATION_SCHEMA,
    ISOLATION_VIOLATION_KEYS,
    RECEIPT_SCHEMA,
    STAGE_CLOSURE_SCHEMA,
    UPDATE_SCHEMA,
    authorized_component,
    canonical_digest,
    is_digest,
    load_document,
    load_update_receipts,
    update_receipt_digest,
)
from mindie_bench.io import read_json

BUSINESS_TERMINALS = frozenset({"completed_pass", "completed_fail"})
ALL_TERMINALS = frozenset(
    {"completed_pass", "completed_fail", "infra_failed", "unknown"}
)
UPDATE_STATUSES = frozenset({"updated", "no_change", "failed", "blocked"})
_INVALID_ACCESS_KEYS = ISOLATION_VIOLATION_KEYS
_ISOLATION_INVALID_MARKERS = ISOLATION_INVALID_MARKERS
_ISOLATION_UNVERIFIED_CONFINEMENT = frozenset({"", "unknown", "host_controlled"})
_ISOLATION_FORMAL_CONFINEMENT = frozenset({"native_os_sandbox"})
_ISOLATION_DEVELOPMENT_CONFINEMENT = frozenset({"python_audit_hook"})


def _receipt_key(receipt: Mapping[str, Any]) -> str:
    return canonical_digest(dict(receipt))


def _truthy_indicator(value: object) -> bool:
    return value is True or (isinstance(value, str) and value.lower() == "true")


def _is_metadata_mapping(value: object, *, require_nonempty: bool = True) -> bool:
    return isinstance(value, Mapping) and (not require_nonempty or bool(value))


def load_run_artifacts(
    run_input: object,
    *,
    updates: object = None,
    stage_closure: object = None,
    revocations: object = None,
) -> dict[str, Any]:
    """Load receipts and auxiliary evidence from a run directory/file/object."""
    receipts: list[dict[str, Any]] = []
    updates_rows: list[dict[str, Any]] = []
    closure: dict[str, Any] | None = None
    revocation_rows: list[dict[str, Any]] = []
    run_manifest: dict[str, Any] | None = None

    def absorb_document(document: object) -> None:
        nonlocal closure
        if isinstance(document, list):
            receipts.extend(
                dict(item) for item in document if isinstance(item, Mapping)
            )
            return
        if not isinstance(document, Mapping):
            raise ValueError("evidence document must be an object or list")
        if any(key in document for key in ("receipts", "cells", "results", "evidence")):
            rows = next(
                document[key]
                for key in ("receipts", "cells", "results", "evidence")
                if key in document
            )
            if isinstance(rows, list):
                receipts.extend(
                    dict(item) for item in rows if isinstance(item, Mapping)
                )
            elif isinstance(rows, Mapping):
                receipts.extend(
                    dict(item)
                    for item in rows.values()
                    if isinstance(item, Mapping)
                )
            updates_value = document.get("updates", document.get("update_receipts"))
            if isinstance(updates_value, list):
                updates_rows.extend(
                    dict(item)
                    for item in updates_value
                    if isinstance(item, Mapping)
                )
            elif isinstance(updates_value, Mapping):
                updates_rows.extend(
                    dict(item)
                    for item in updates_value.values()
                    if isinstance(item, Mapping)
                )
            closure_value = document.get(
                "stage_closure", document.get("blind_lock", document.get("stage_lock"))
            )
            if isinstance(closure_value, Mapping) and closure is None:
                closure = dict(closure_value)
            if isinstance(document.get("revocations"), list):
                revocation_rows.extend(document["revocations"])
            elif isinstance(document.get("revocations"), Mapping):
                revocation_rows.append(dict(document["revocations"]))
            return
        if "plan_sha256" in document and "cell_id" in document:
            receipts.append(dict(document))
            return
        if "updates" in document or "update_receipts" in document:
            rows = document.get("updates", document.get("update_receipts"))
            if isinstance(rows, list):
                updates_rows.extend(
                    dict(item) for item in rows if isinstance(item, Mapping)
                )
            elif isinstance(rows, Mapping):
                updates_rows.extend(
                    dict(item)
                    for item in rows.values()
                    if isinstance(item, Mapping)
                )
        closure_value = document.get(
            "stage_closure", document.get("blind_lock", document.get("stage_lock"))
        )
        if isinstance(closure_value, Mapping):
            closure = dict(closure_value)
        if "revocations" in document:
            value = document["revocations"]
            if isinstance(value, list):
                revocation_rows.extend(
                    dict(item) for item in value if isinstance(item, Mapping)
                )
            elif isinstance(value, Mapping):
                revocation_rows.append(dict(value))

    if isinstance(run_input, (str, Path)):
        path = Path(run_input)
        if path.is_dir():
            manifest_path = path / "run_manifest.json"
            if manifest_path.is_file():
                run_manifest = read_json(manifest_path)
            cells_root = path / "cells"
            if cells_root.is_dir():
                for receipt_path in sorted(cells_root.glob("*/receipt.json")):
                    if receipt_path.is_symlink():
                        raise ValueError("receipt symlink is not accepted")
                    absorb_document(read_json(receipt_path))
            receipts_file = path / "receipts.json"
            if receipts_file.is_file():
                absorb_document(read_json(receipts_file))
            updates_dir = path / "updates"
            if updates_dir.is_dir():
                updates_rows.extend(load_update_receipts(updates_dir))
            closure_path = path / "stage_closure.json"
            if closure_path.is_file():
                closure = read_json(closure_path)
            revocations_path = path / "revocations.json"
            if revocations_path.is_file():
                value = read_json(revocations_path)
                if isinstance(value.get("revocations"), list):
                    revocation_rows.extend(value["revocations"])
                else:
                    revocation_rows.append(value)
        else:
            document = load_document(path)
            absorb_document(document)
    elif isinstance(run_input, Mapping):
        absorb_document(run_input)
    elif isinstance(run_input, list):
        if run_input and all(isinstance(item, (str, Path)) for item in run_input):
            for item in run_input:
                loaded = load_run_artifacts(
                    item,
                    updates=None,
                    stage_closure=None,
                    revocations=None,
                )
                receipts.extend(loaded["receipts"])
                updates_rows.extend(loaded["updates"])
                if loaded["stage_closure"] is not None and closure is None:
                    closure = loaded["stage_closure"]
                revocation_rows.extend(loaded["revocations"])
                if loaded["run_manifest"] is not None and run_manifest is None:
                    run_manifest = loaded["run_manifest"]
        else:
            absorb_document(run_input)
    elif run_input is None:
        pass
    else:
        raise ValueError("unsupported run evidence input")

    def absorb_extra(value: object, kind: str) -> None:
        nonlocal closure
        if value is None:
            return
        if isinstance(value, (str, Path)):
            path = Path(value)
            if path.is_dir():
                if kind == "updates":
                    updates_rows.extend(load_update_receipts(path))
                elif kind == "stage_closure":
                    closure = read_json(path / "stage_closure.json")
                elif kind == "revocations":
                    absorb_extra(path / "revocations.json", kind)
                return
            value = load_document(path)
        if kind == "updates":
            if isinstance(value, Mapping) and "updates" in value:
                value = value["updates"]
            if isinstance(value, Mapping):
                updates_rows.append(dict(value))
            elif isinstance(value, list):
                updates_rows.extend(dict(item) for item in value if isinstance(item, Mapping))
        elif kind == "stage_closure":
            if isinstance(value, Mapping):
                closure = dict(value)
        elif kind == "revocations":
            if isinstance(value, Mapping) and "revocations" in value:
                value = value["revocations"]
            if isinstance(value, Mapping):
                revocation_rows.append(dict(value))
            elif isinstance(value, list):
                revocation_rows.extend(dict(item) for item in value if isinstance(item, Mapping))

    absorb_extra(updates, "updates")
    absorb_extra(stage_closure, "stage_closure")
    absorb_extra(revocations, "revocations")
    return {
        "receipts": receipts,
        "updates": updates_rows,
        "stage_closure": closure,
        "revocations": revocation_rows,
        "run_manifest": run_manifest,
    }


def _dedupe_receipts(raw: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for item in raw:
        raw_cell_id = item.get("cell_id")
        if raw_cell_id is None and isinstance(item.get("cell"), Mapping):
            raw_cell_id = item["cell"].get("cell_id")
        if type(raw_cell_id) is not str or not raw_cell_id:
            raise ValueError("receipt is missing cell_id")
        normalized = dict(item)
        normalized.setdefault("cell_id", raw_cell_id)
        key = _receipt_key(normalized)
        existing = result.get(raw_cell_id)
        if existing is None:
            result[raw_cell_id] = normalized
            continue
        if _receipt_key(existing) != key:
            raise ValueError(f"conflicting duplicate receipt for cell {raw_cell_id}")
    return result


def _update_common_errors(
    plan: Mapping[str, Any],
    item: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if item.get("schema_version") != UPDATE_SCHEMA:
        errors.append("update_schema_mismatch")
    if not is_digest(item.get("plan_sha256")) or item.get("plan_sha256") != plan["plan_sha256"]:
        errors.append("update_plan_mismatch")
    if item.get("plan_id") != plan["plan_id"]:
        errors.append("update_plan_id_mismatch")
    if item.get("branch") != spec["branch"]:
        errors.append("update_branch_mismatch")
    if item.get("parent_role") != spec["parent_role"]:
        errors.append("update_parent_role_mismatch")
    if item.get("child_role") != spec["child_role"]:
        errors.append("update_child_role_mismatch")
    if item.get("source") != plan["learning_source"] or spec.get("source") not in {
        None,
        plan["learning_source"],
    }:
        errors.append("update_source_mismatch")
    if item.get("status") not in UPDATE_STATUSES:
        errors.append("update_invalid_status")
    expected_session = spec["depends_on_cell"]
    if item.get("training_session_id") != expected_session:
        errors.append("update_training_session_mismatch")
    if spec.get("learning_session_id") not in {None, expected_session}:
        errors.append("update_learning_session_mismatch")
    for field, code in (("chain_id", "chain"), ("pair_id", "pair")):
        expected = spec.get(field)
        if expected is None:
            # Undeclared optional identity fields are not required and must not
            # cause a valid receipt to be rejected.
            continue
        value = item.get(field)
        if not isinstance(value, str) or not value:
            errors.append(f"update_{code}_missing")
            errors.append(f"update_{code}_mismatch")
        elif value != expected:
            errors.append(f"update_{code}_mismatch")
    if not isinstance(item.get("parent_version_id"), str) or not item["parent_version_id"]:
        errors.append("update_missing_parent_version")
    if not is_digest(item.get("parent_manifest_digest")):
        errors.append("update_missing_parent_manifest")
    receipt_digest = item.get("receipt_digest")
    if not is_digest(receipt_digest):
        errors.append("update_receipt_digest_missing")
    elif receipt_digest != update_receipt_digest(item):
        errors.append("update_receipt_digest_mismatch")
    status = item.get("status")
    if status == "updated":
        if not isinstance(item.get("child_version_id"), str) or not item["child_version_id"]:
            errors.append("update_missing_child_version")
        if not is_digest(item.get("child_manifest_digest")):
            errors.append("update_missing_child_manifest")
        changes = item.get("changes")
        if not isinstance(changes, list) or not changes:
            errors.append("update_changes_missing")
        else:
            scope = list(spec.get("authorized_scope") or plan.get("mutable_components") or [])
            for change in changes:
                if not isinstance(change, Mapping):
                    errors.append("update_change_invalid")
                    continue
                component = change.get("component")
                if not isinstance(component, str) or not component:
                    errors.append("update_change_invalid")
                elif not authorized_component(component, scope):
                    errors.append(f"update_unauthorized_component:{component}")
        readback = item.get("readback")
        if not isinstance(readback, Mapping) or readback.get("status") != "verified":
            errors.append("update_readback_not_verified")
        if not is_digest(item.get("experience_identity")):
            errors.append("update_missing_experience_identity")
    else:
        if item.get("child_manifest_digest") is not None:
            errors.append("update_unexpected_child_manifest")
        if not isinstance(item.get("changes"), list):
            errors.append("update_changes_invalid")
        if not isinstance(item.get("readback"), Mapping):
            errors.append("update_readback_invalid")
    for key in ("task_cost", "learning_cost"):
        if not isinstance(item.get(key), Mapping):
            errors.append(f"update_{key}_missing")
    return errors


def _parent_update_spec(
    plan: Mapping[str, Any], spec: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    matches = [
        update
        for update in plan["updates"]
        if update["child_role"] == spec["parent_role"]
        and update.get("chain_id") == spec.get("chain_id")
        and (
            spec.get("pair_id") is None
            or update.get("pair_id") == spec.get("pair_id")
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _planned_update_for_cell(
    plan: Mapping[str, Any], cell: Mapping[str, Any], version_role: str
) -> Mapping[str, Any] | None:
    required = cell.get("requires_update")
    if required is not None:
        for update in plan["updates"]:
            if update["update_id"] == required and update["child_role"] == version_role:
                return update
        return None
    matches = [
        update
        for update in plan["updates"]
        if update["child_role"] == version_role
        and update.get("chain_id") == cell.get("chain_id")
        and (
            cell.get("pair_id") is None
            or update.get("pair_id") == cell.get("pair_id")
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _update_lineage_errors(
    plan: Mapping[str, Any],
    item: Mapping[str, Any],
    spec: Mapping[str, Any],
    parsed: Mapping[str, Mapping[str, Any]],
    errors_by_id: Mapping[str, list[str]],
) -> list[str]:
    if item.get("status") != "updated":
        return []
    parent_version = plan["versions"].get(spec["parent_role"])
    if not isinstance(parent_version, Mapping):
        return ["update_unknown_parent_role"]
    if parent_version.get("generated"):
        parent_spec = _parent_update_spec(plan, spec)
        if parent_spec is None:
            return ["update_parent_lineage_unavailable"]
        parent_id = parent_spec["update_id"]
        parent_item = parsed.get(parent_id)
        if (
            parent_item is None
            or errors_by_id.get(parent_id)
            or parent_item.get("status") != "updated"
        ):
            return ["update_parent_lineage_unqualified"]
        expected_version = parent_item.get("child_version_id")
        expected_manifest = parent_item.get("child_manifest_digest")
    else:
        expected_version = parent_version.get("version_id")
        expected_manifest = parent_version.get("manifest_digest")
    errors: list[str] = []
    if item.get("parent_version_id") != expected_version:
        errors.append("update_parent_version_mismatch")
    if item.get("parent_manifest_digest") != expected_manifest:
        errors.append("update_parent_manifest_mismatch")
    return errors


def _normalize_updates(
    plan: Mapping[str, Any], raw: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], list[str]]:
    updates: dict[str, dict[str, Any]] = {}
    invalid_updates: dict[str, list[str]] = {}
    warnings: list[str] = []
    specs = {update["update_id"]: update for update in plan["updates"]}
    parsed: dict[str, dict[str, Any]] = {}
    errors_by_id: dict[str, list[str]] = {}
    for item in raw:
        update_id = item.get("update_id")
        if type(update_id) is not str or not update_id:
            raise ValueError("update receipt is missing update_id")
        normalized = dict(item)
        spec = specs.get(update_id)
        if spec is None:
            invalid_updates.setdefault(update_id, []).append("update_unregistered")
            warnings.append(f"update_rejected:{update_id}:update_unregistered")
            continue
        if update_id in parsed:
            existing = parsed[update_id]
            existing_digest = existing.get("receipt_digest")
            incoming_digest = normalized.get("receipt_digest")
            if update_receipt_digest(existing) != update_receipt_digest(normalized):
                raise ValueError(f"conflicting update receipts for {update_id}")
            digest_errors: list[str] = []
            for digest_value, item in (
                (existing_digest, existing),
                (incoming_digest, normalized),
            ):
                if digest_value is None:
                    digest_errors.append("update_receipt_digest_missing")
                elif not is_digest(digest_value) or digest_value != update_receipt_digest(item):
                    digest_errors.append("update_receipt_digest_mismatch")
            if digest_errors:
                errors_by_id.setdefault(update_id, []).extend(digest_errors)
            continue
        parsed[update_id] = normalized
        errors_by_id[update_id] = _update_common_errors(plan, normalized, spec)
    for update_spec in plan["updates"]:
        update_id = update_spec["update_id"]
        if update_id not in parsed:
            continue
        lineage_errors = _update_lineage_errors(
            plan, parsed[update_id], update_spec, parsed, errors_by_id
        )
        errors_by_id[update_id].extend(lineage_errors)
    for update_id, normalized in parsed.items():
        errors = sorted(set(errors_by_id.get(update_id, [])))
        if errors:
            invalid_updates[update_id] = errors
            warnings.append(f"update_rejected:{update_id}:{','.join(errors)}")
        else:
            updates[update_id] = normalized
    return updates, invalid_updates, warnings


def _normalized_terminal(receipt: Mapping[str, Any]) -> tuple[str | None, str]:
    terminal = receipt.get("terminal_status")
    plan_status = receipt.get("plan_status")
    if terminal in ALL_TERMINALS:
        return str(terminal), str(plan_status or "executed")
    raw_status = receipt.get("status")
    if raw_status in ALL_TERMINALS:
        return str(raw_status), str(plan_status or "executed")
    if raw_status == "blocked" or plan_status == "blocked":
        return None, "blocked"
    return None, str(plan_status or "planned")


def _isolation_violations(
    actual: Mapping[str, Any],
    persistent_write: object,
    feedback: object,
) -> list[str]:
    reasons: list[str] = []
    for key in _INVALID_ACCESS_KEYS:
        if _truthy_indicator(actual.get(key)):
            reasons.append(f"isolation_{key}")
    if actual.get("public_fixture_intact") is False:
        reasons.append("isolation_public_file_modified")
    if isinstance(persistent_write, Mapping) and _truthy_indicator(
        persistent_write.get("solver_write")
    ):
        reasons.append("isolation_unauthorized_write")
    if isinstance(feedback, Mapping) and _truthy_indicator(
        feedback.get("returned_to_learner")
    ):
        reasons.append("isolation_feedback_leak")
    return sorted(set(reasons))


def _isolation_flag_assessment(
    actual: Mapping[str, Any],
    nested: Mapping[str, Any],
    process: str,
) -> tuple[list[str], list[str], bool, bool]:
    invalid: list[str] = []
    pending: list[str] = []
    if process in _ISOLATION_UNVERIFIED_CONFINEMENT:
        pending.append("isolation_confinement_unverified")
    actual_formal = actual.get("formal_isolation_evidence")
    nested_formal = nested.get("formal_isolation_evidence")
    if (
        isinstance(actual_formal, bool)
        and isinstance(nested_formal, bool)
        and actual_formal != nested_formal
    ):
        invalid.append("isolation_formal_flag_mismatch")
    elif not isinstance(actual_formal, bool) or not isinstance(nested_formal, bool):
        pending.append("isolation_formal_evidence_missing")
    formal = actual_formal is True and nested_formal is True
    actual_development = actual.get("development_only")
    nested_development = nested.get("development_only")
    if (
        isinstance(actual_development, bool)
        and isinstance(nested_development, bool)
        and actual_development != nested_development
    ):
        invalid.append("isolation_development_flag_mismatch")
    if (actual_development is True or nested_development is True) and not (
        actual_development is True and nested_development is True
    ):
        pending.append("isolation_development_flag_incomplete")
    development_only = actual_development is True and nested_development is True
    if formal:
        if development_only:
            invalid.append("isolation_formal_development_conflict")
        if (
            process not in _ISOLATION_UNVERIFIED_CONFINEMENT
            and process not in _ISOLATION_FORMAL_CONFINEMENT
        ):
            invalid.append("isolation_formal_confinement_mismatch")
    elif development_only and (
        process not in _ISOLATION_UNVERIFIED_CONFINEMENT
        and process not in _ISOLATION_DEVELOPMENT_CONFINEMENT
    ):
        invalid.append("isolation_formal_confinement_mismatch")
    return invalid, pending, formal, development_only


def _isolation_assessment(
    receipt: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    cell: Mapping[str, Any],
) -> tuple[str, list[str], bool]:
    top_raw = receipt.get("isolation_status")
    top = str(top_raw).lower() if top_raw is not None else None
    nested = receipt.get("isolation")
    if not isinstance(nested, Mapping):
        if top == "invalid":
            return "invalid", ["isolation_invalid"], False
        return "pending", ["isolation_evidence_missing"], False
    nested_raw = nested.get("status")
    nested_status = str(nested_raw).lower() if nested_raw is not None else None
    if top == "invalid" or nested_status == "invalid":
        return "invalid", ["isolation_invalid"], False
    if top is not None and nested_status is not None and top != nested_status:
        return "invalid", ["isolation_status_mismatch"], False
    if top is None:
        return "pending", ["isolation_status_missing"], False
    if nested_status != "valid" or top != "valid":
        return "pending", ["isolation_pending"], False

    invalid: list[str] = []
    pending: list[str] = []
    if nested.get("schema_version") != ISOLATION_SCHEMA:
        if nested.get("schema_version") is None:
            pending.append("isolation_schema_missing")
        else:
            invalid.append("isolation_schema_mismatch")
    if nested.get("plan_sha256") != plan.get("plan_sha256"):
        if nested.get("plan_sha256") is None:
            pending.append("isolation_plan_missing")
        else:
            invalid.append("isolation_plan_mismatch")
    if nested.get("session_id") != cell.get("cell_id"):
        if nested.get("session_id") is None:
            pending.append("isolation_session_missing")
        else:
            invalid.append("isolation_session_mismatch")
    if nested.get("purpose") != cell.get("purpose"):
        if nested.get("purpose") is None:
            pending.append("isolation_purpose_missing")
        else:
            invalid.append("isolation_purpose_mismatch")
    issues = nested.get("issues")
    if not isinstance(issues, list):
        pending.append("isolation_issues_missing")
    else:
        issue_texts = {str(item) for item in issues}
        if issue_texts & _ISOLATION_INVALID_MARKERS:
            invalid.append("isolation_issues_invalid")
        elif issue_texts:
            pending.append("isolation_issues_unresolved")
    actual = nested.get("actual_access")
    if not isinstance(actual, Mapping):
        pending.append("isolation_actual_access_missing")
        actual = {}
    for key, code in (
        ("oracle_readable", "isolation_oracle_readable"),
        ("other_session_materials", "isolation_other_session_materials"),
    ):
        value = actual.get(key)
        if _truthy_indicator(value):
            invalid.append(code)
        elif value is not False:
            pending.append(f"isolation_access_unknown:{key}")
    process_raw = actual.get("process_confinement")
    process = str(process_raw or "").lower()
    violations = _isolation_violations(
        actual, nested.get("persistent_write"), nested.get("feedback")
    )
    invalid.extend(violations)
    for key in ("authorization", "persistent_write", "feedback"):
        if not _is_metadata_mapping(nested.get(key)):
            pending.append(f"isolation_{key}_missing")
    flag_invalid, flag_pending, formal, development_only = (
        _isolation_flag_assessment(actual, nested, process)
    )
    invalid.extend(flag_invalid)
    pending.extend(flag_pending)
    if invalid:
        return "invalid", sorted(set(invalid)), False
    if formal is True:
        if pending:
            return "pending", sorted(set(pending)), False
        return "valid", [], True
    if formal is False and development_only is True:
        provenance = receipt.get("provenance")
        fixture = isinstance(provenance, Mapping) and (
            provenance.get("development_fixture") is True
        )
        if not fixture:
            return "pending", ["isolation_not_formal"], False
        if plan.get("purpose") != "development":
            return "pending", ["isolation_development_only"], False
        if pending:
            return "pending", sorted(set(pending)), False
        return "valid", [], False
    return "pending", sorted(set([*pending, "isolation_formal_evidence_missing"])), False


def _reconfirmed(receipt: Mapping[str, Any]) -> bool:
    for key in ("reconfirmed", "independent_recheck", "recheck_confirmed", "confirmed_regression"):
        if receipt.get(key) is True:
            return True
    recheck = receipt.get("recheck")
    if isinstance(recheck, Mapping):
        if recheck.get("confirmed") is True or recheck.get("status") == "confirmed":
            return True
    if isinstance(recheck, str) and recheck in {"confirmed", "reconfirmed", "valid"}:
        return True
    return False


def _revocation_values(record: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    values: list[str] = []
    for name in names:
        value = record.get(name)
        if value is None:
            continue
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(str(item) for item in value)
    return list(dict.fromkeys(values))


def apply_revocations(
    plan: Mapping[str, Any],
    receipts: Mapping[str, Mapping[str, Any]],
    updates: Mapping[str, Mapping[str, Any]],
    raw_revocations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Propagate explicit session, version and source revocations downstream."""
    revoked_cells: dict[str, list[str]] = {}
    revoked_updates: dict[str, list[str]] = {}
    affected_chain_roles: set[tuple[str, str]] = set()
    affected_global_roles: set[str] = set()
    applied: list[dict[str, Any]] = []
    unmatched: list[str] = []
    update_by_cell: dict[str, list[str]] = {}
    for update in plan["updates"]:
        update_by_cell.setdefault(update["depends_on_cell"], []).append(update["update_id"])
    role_lineage: dict[str, set[str]] = {}
    for update in plan["updates"]:
        role_lineage.setdefault(update["parent_role"], set()).add(update["child_role"])
    aliases = plan.get("version_aliases") or {}
    for role in plan["versions"]:
        role_lineage.setdefault(role, set())
    reverse_aliases: dict[str, set[str]] = {}
    for alias, canonical in aliases.items():
        reverse_aliases.setdefault(canonical, set()).add(alias)

    def descendants(roles: set[str]) -> set[str]:
        result = set(roles)
        stack = list(roles)
        while stack:
            role = stack.pop()
            for child in role_lineage.get(role, set()):
                if child not in result:
                    result.add(child)
                    stack.append(child)
        for role in list(result):
            result.update(reverse_aliases.get(role, set()))
        return result

    def mark_cell(cell_id: str, reason: str) -> None:
        revoked_cells.setdefault(cell_id, []).append(reason)

    def mark_update(update_id: str, reason: str) -> None:
        revoked_updates.setdefault(update_id, []).append(reason)
        update = next((item for item in plan["updates"] if item["update_id"] == update_id), None)
        if update:
            chain = update.get("chain_id")
            if chain is None:
                affected_global_roles.add(update["child_role"])
            else:
                affected_chain_roles.add((chain, update["child_role"]))

    for index, record in enumerate(raw_revocations):
        if not isinstance(record, Mapping):
            continue
        record = dict(record)
        scope_sha = record.get("plan_sha256")
        scope_id = record.get("plan_id")
        if scope_sha is not None and scope_sha != plan["plan_sha256"]:
            continue
        if scope_id is not None and scope_id != plan["plan_id"]:
            continue
        revocation_id = str(record.get("revocation_id") or record.get("id") or f"rev-{index + 1}")
        reason = str(record.get("reason") or record.get("kind") or "revoked")
        session_ids = _revocation_values(
            record,
            (
                "affected_session_ids",
                "session_ids",
                "affected_receipt_ids",
                "receipt_ids",
                "affected_evidence_ids",
                "evidence_ids",
                "affected_cells",
                "cell_ids",
            ),
        )
        versions = _revocation_values(
            record, ("affected_versions", "versions", "version_ids", "affected_version_ids")
        )
        chains = set(_revocation_values(record, ("affected_chains", "chains", "chain_ids")))
        branches = set(
            _revocation_values(record, ("affected_branches", "branches", "branch_ids"))
        )
        tasks = set(_revocation_values(record, ("affected_tasks", "tasks", "task_ids")))
        update_ids = set(
            _revocation_values(record, ("affected_updates", "update_ids", "updates"))
        )
        affected_any = False
        direct_cell_matches: set[str] = set()
        receipt_id_index = {
            cell_id: {
                str(receipt.get("receipt_id")),
                str(receipt.get("submission_digest")),
                str(receipt.get("evidence_digest")),
            }
            for cell_id, receipt in receipts.items()
        }
        for value in session_ids:
            matched = False
            if value in plan["cells"]:
                matched = True
                direct_cell_matches.add(str(value))
            if value in receipts:
                matched = True
                direct_cell_matches.add(value)
            for cell_id, identifiers in receipt_id_index.items():
                if value in identifiers:
                    matched = True
                    direct_cell_matches.add(cell_id)
            if matched:
                affected_any = True
                applied.append(
                    {"revocation_id": revocation_id, "match": "session", "target": value, "reason": reason}
                )
            else:
                unmatched.append(f"{revocation_id}:{value}")
        for cell_id in direct_cell_matches:
            mark_cell(cell_id, f"revoked:{revocation_id}:{reason}")
            for update_id in update_by_cell.get(cell_id, []):
                mark_update(update_id, f"revoked_learning_cell:{cell_id}:{revocation_id}")
        for update_id in update_ids:
            if update_id in {item["update_id"] for item in plan["updates"]}:
                mark_update(update_id, f"revoked_update:{revocation_id}:{reason}")
                affected_any = True
        version_roles: set[str] = set()
        for value in versions:
            matched_role = False
            if value in plan["versions"]:
                version_roles.add(value)
                matched_role = True
            for role, record_spec in plan["versions"].items():
                if record_spec.get("version_id") == value:
                    version_roles.add(role)
                    matched_role = True
                if record_spec.get("manifest_digest") == value:
                    version_roles.add(role)
                    matched_role = True
            for update in plan["updates"]:
                if (
                    update.get("child_version_id") == value
                    or update.get("child_manifest_digest") == value
                ):
                    version_roles.add(update["child_role"])
                    mark_update(update["update_id"], f"revoked_version:{revocation_id}:{value}")
                    matched_role = True
                if update["update_id"] == value:
                    mark_update(update["update_id"], f"revoked_version:{revocation_id}:{value}")
                    matched_role = True
            if matched_role:
                affected_any = True
                applied.append(
                    {"revocation_id": revocation_id, "match": "version", "target": value, "reason": reason}
                )
            else:
                unmatched.append(f"{revocation_id}:{value}")
        expanded = descendants(version_roles)
        for role in expanded:
            affected_global_roles.add(role)
        for cell_id, cell in (
            (cell["cell_id"], cell) for cell in plan["cells"]
        ):
            matched_reason = None
            if chains and cell.get("chain_id") in chains:
                matched_reason = f"revoked_chain:{revocation_id}:{reason}"
            if branches and cell.get("branch") in branches:
                matched_reason = f"revoked_branch:{revocation_id}:{reason}"
            if tasks and cell.get("task_id") in tasks:
                matched_reason = f"revoked_task:{revocation_id}:{reason}"
            if matched_reason:
                affected_any = True
                mark_cell(cell_id, matched_reason)
                for update_id in update_by_cell.get(cell_id, []):
                    mark_update(update_id, matched_reason)
        if not affected_any:
            unmatched.append(f"{revocation_id}:no-match")
    expanded_global = descendants(affected_global_roles)
    for chain, role in list(affected_chain_roles):
        for descendant in descendants({role}):
            affected_chain_roles.add((chain, descendant))
    for cell_id, cell in ((cell["cell_id"], cell) for cell in plan["cells"]):
        receipt = receipts.get(cell_id) or {}
        binding = receipt.get("version_binding") if isinstance(receipt, Mapping) else None
        identifiers = {
            str(cell.get("version_role")),
            str(receipt.get("version_id")),
            str(binding.get("version_id")) if isinstance(binding, Mapping) else "",
            str(binding.get("loaded_manifest_digest")) if isinstance(binding, Mapping) else "",
            str(binding.get("update_id")) if isinstance(binding, Mapping) else "",
        }
        matched = bool(
            identifiers & expanded_global
            or any(
                (cell.get("chain_id"), role) in affected_chain_roles
                for role in identifiers
            )
            or ("*", str(cell.get("version_role"))) in affected_chain_roles
        )
        if isinstance(binding, Mapping) and binding.get("update_id") in revoked_updates:
            matched = True
        if matched:
            mark_cell(cell_id, "revoked_version")
    for cell_id in revoked_cells:
        if cell_id in receipts:
            receipt = receipts[cell_id]
            binding = receipt.get("version_binding")
            if isinstance(binding, Mapping) and binding.get("update_id") in revoked_updates:
                revoked_cells[cell_id].append("revoked_update_binding")
    confirmation_revoked = bool(revoked_cells or revoked_updates)
    return {
        "applied": applied,
        "unmatched": unmatched,
        "revoked_cells": {cell_id: sorted(set(reasons)) for cell_id, reasons in sorted(revoked_cells.items())},
        "revoked_updates": {update_id: sorted(set(reasons)) for update_id, reasons in sorted(revoked_updates.items())},
        "affected_versions": sorted(affected_global_roles),
        "confirmation_revoked": confirmation_revoked,
    }


def _stage_closure_check(
    plan: Mapping[str, Any],
    cell: Mapping[str, Any],
    receipt: Mapping[str, Any],
    stage_closure: Mapping[str, Any] | None,
) -> list[str]:
    if cell["phase"] != "rsi_eval":
        return []
    reasons: list[str] = []
    if stage_closure is None:
        if receipt.get("blind_stage_closed") is not True:
            reasons.append("blind_stage_not_closed")
        return reasons
    if (
        stage_closure.get("schema_version") != STAGE_CLOSURE_SCHEMA
        or stage_closure.get("plan_sha256") != plan["plan_sha256"]
    ):
        return ["stage_closure_mismatch"]
    if stage_closure.get("all_learning_settled") is not True:
        reasons.append("stage_closure_incomplete")
    if receipt.get("blind_stage_closed") is not True:
        reasons.append("blind_stage_not_closed")
    chain = cell.get("chain_id")
    role = cell["version_role"]
    locked = (
        (stage_closure.get("versions") or {}).get(chain, {}).get(role)
    )
    if not isinstance(locked, Mapping):
        reasons.append("version_not_in_closure")
    elif not locked.get("available"):
        reasons.append(f"version_not_available:{locked.get('reason')}")
    else:
        binding_raw = receipt.get("version_binding")
        binding: Mapping[str, Any] = (
            dict(binding_raw) if isinstance(binding_raw, Mapping) else {}
        )
        loaded = binding.get("loaded_manifest_digest") or binding.get("manifest_digest")
        if loaded is not None and loaded != locked.get("manifest_digest"):
            reasons.append("blind_version_mismatch")
    closure_sequence = stage_closure.get("sequence")
    receipt_sequence = receipt.get("run_sequence")
    if (
        type(closure_sequence) is int
        and type(receipt_sequence) is int
        and receipt_sequence <= closure_sequence
    ):
        reasons.append("eval_before_stage_closure")
    return reasons


def _receipt_binding_errors(
    raw: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    cell: Mapping[str, Any],
    task: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if raw.get("schema_version") != RECEIPT_SCHEMA:
        errors.append(
            "receipt_schema_missing"
            if raw.get("schema_version") is None
            else "receipt_schema_mismatch"
        )
    if not is_digest(raw.get("plan_sha256")):
        errors.append(
            "missing_receipt_field:plan_sha256"
            if "plan_sha256" not in raw
            else "plan_mismatch"
        )
    elif raw["plan_sha256"] != plan["plan_sha256"]:
        errors.append("plan_mismatch")
    receipt_sha = raw.get("receipt_sha256")
    if receipt_sha is None:
        errors.append("receipt_sha256_missing")
    elif not is_digest(receipt_sha) or receipt_sha != canonical_digest(
        {key: value for key, value in raw.items() if key != "receipt_sha256"}
    ):
        errors.append("receipt_sha256_mismatch")
    provenance = raw.get("provenance")
    if not isinstance(provenance, Mapping):
        errors.append("receipt_provenance_missing")
    elif type(provenance.get("development_fixture")) is not bool:
        errors.append("receipt_provenance_invalid")
    attempt = raw.get("attempt_id")
    if "attempt_id" not in raw:
        errors.append("missing_receipt_field:attempt_id")
    elif type(attempt) is not int or attempt < 1:
        errors.append("receipt_invalid_attempt_id")
    for field, expected in (
        ("phase", cell["phase"]),
        ("role", cell["role"]),
        ("task_id", cell["task_id"]),
        ("version_role", cell["version_role"]),
        ("chain_id", cell.get("chain_id")),
        ("branch", cell.get("branch")),
        ("pair_id", cell.get("pair_id")),
        ("family", cell.get("family")),
        ("domain", cell.get("domain")),
        ("purpose", cell["purpose"]),
        ("scoring_scope", cell["scoring_scope"]),
    ):
        if field not in raw:
            errors.append(f"missing_receipt_field:{field}")
        elif raw[field] != expected:
            errors.append(f"binding_mismatch:{field}")
    if "repetition" not in raw:
        errors.append("missing_receipt_field:repetition")
    elif type(raw["repetition"]) is not int or raw["repetition"] != cell["repetition"]:
        errors.append("binding_mismatch:repetition")
    for field, expected in (
        ("task_digest", task["task_digest"]),
        ("judge_digest", task["judge_digest"]),
    ):
        if field not in raw or not is_digest(raw.get(field)):
            errors.append(f"missing_receipt_field:{field}")
        elif raw[field] != expected:
            errors.append(f"binding_mismatch:{field}")
    if "input_digest" not in raw or not is_digest(raw.get("input_digest")):
        errors.append("missing_receipt_field:input_digest")
    elif raw["input_digest"] != cell["input_digest"]:
        errors.append("input_binding_mismatch")
    plan_status = raw.get("plan_status")
    if "plan_status" not in raw:
        errors.append("missing_receipt_field:plan_status")
    elif plan_status not in {"executed", "blocked"}:
        errors.append("receipt_invalid_plan_status")
    terminal = raw.get("terminal_status")
    if "terminal_status" not in raw:
        errors.append("missing_receipt_field:terminal_status")
    elif plan_status == "blocked":
        if terminal is not None:
            errors.append("receipt_blocked_terminal_mismatch")
        blocked_reason = raw.get("blocked_reason")
        if not isinstance(blocked_reason, str) or not blocked_reason:
            errors.append("receipt_blocked_reason_missing")
    elif plan_status == "executed" and terminal not in ALL_TERMINALS:
        errors.append(
            "no_valid_business_outcome"
            if terminal is None
            else "receipt_invalid_terminal_status"
        )
    input_binding = raw.get("input_binding")
    if input_binding is not None:
        if not isinstance(input_binding, Mapping):
            errors.append("input_binding_invalid")
        else:
            if input_binding.get("matched") is False:
                errors.append("input_binding_rejected")
            planned_input = input_binding.get("planned")
            if planned_input is not None and planned_input != cell["input_digest"]:
                errors.append("input_binding_mismatch")
    cost = raw.get("cost")
    if not isinstance(cost, Mapping):
        errors.append("receipt_cost_missing")
    elif plan_status == "executed":
        wall = cost.get("wall_seconds")
        if (
            isinstance(wall, bool)
            or not isinstance(wall, (int, float))
            or not math.isfinite(float(wall))
            or float(wall) < 0
        ):
            errors.append("receipt_cost_invalid")
        if not isinstance(cost.get("metering_complete"), bool):
            errors.append("receipt_metering_missing")
    return list(dict.fromkeys(errors))


def evaluate_evidence(
    plan: Mapping[str, Any],
    raw_receipts: Sequence[Mapping[str, Any]],
    raw_updates: Sequence[Mapping[str, Any]],
    *,
    stage_closure: Mapping[str, Any] | None,
    raw_revocations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Qualify every planned cell and preserve explicit denial reasons."""
    receipts = _dedupe_receipts(raw_receipts)
    updates, invalid_updates, update_warnings = _normalize_updates(plan, raw_updates)
    revocations = apply_revocations(plan, receipts, updates, raw_revocations)
    warnings = list(update_warnings)
    cell_infos: dict[str, dict[str, Any]] = {}
    cell_by_id = {cell["cell_id"]: cell for cell in plan["cells"]}
    update_specs = {update["update_id"]: update for update in plan["updates"]}
    for cell_id, raw_receipt in receipts.items():
        if cell_id not in cell_by_id:
            raise ValueError(f"receipt references an unregistered cell: {cell_id}")
    for cell_id, cell in cell_by_id.items():
        raw = receipts.get(cell_id)
        reasons: list[str] = []
        info: dict[str, Any] = {
            "cell_id": cell_id,
            "plan_cell": cell,
            "receipt": raw,
            "present": raw is not None,
            "reasons": reasons,
            "warnings": [],
            "revoked": cell_id in revocations["revoked_cells"],
        }
        if raw is None:
            reasons.append(f"missing:{cell.get('role')}")
            info.update(
                {
                    "eligible": False,
                    "business_valid": False,
                    "business_pass": None,  # nosec B105 - nullable outcome field, not a secret
                    "terminal_status": None,
                    "plan_status": "planned",
                    "isolation_status": "pending",
                    "isolation_formal": False,
                    "version_binding_ok": False,
                }
            )
            cell_infos[cell_id] = info
            continue
        task = plan["tasks"][cell["task_id"]]
        reasons.extend(_receipt_binding_errors(raw, plan=plan, cell=cell, task=task))
        terminal, plan_status = _normalized_terminal(raw)
        isolation, isolation_reasons, isolation_formal = _isolation_assessment(
            raw, plan=plan, cell=cell
        )
        reasons.extend(isolation_reasons)
        version_role = cell["version_role"]
        version_spec = plan["versions"].get(version_role)
        version_ok = version_spec is not None
        if version_spec is None:
            reasons.append(f"unknown_version_role:{version_role}")
        else:
            binding = raw.get("version_binding")
            if not isinstance(binding, Mapping) or not binding:
                version_ok = False
                reasons.append("version_binding_missing")
                binding = {}
            else:
                binding = dict(binding)
            if (
                binding.get("binding_rejected") is True
                or binding.get("matched") is not True
            ):
                version_ok = False
                reasons.append("version_binding_rejected")
            if version_spec["generated"]:
                update_id = binding.get("update_id")
                if not isinstance(update_id, str) or not update_id:
                    version_ok = False
                    reasons.append("binding_missing_update_id")
                elif update_id not in update_specs:
                    version_ok = False
                    reasons.append("unknown_update_receipt")
                elif update_id in invalid_updates:
                    version_ok = False
                    reasons.append("update_receipt_rejected")
                    reasons.extend(invalid_updates[update_id])
                else:
                    update = updates.get(update_id)
                    if update is None:
                        version_ok = False
                        reasons.append("missing_update_receipt")
                    else:
                        update_spec = update_specs[update_id]
                        planned_spec = _planned_update_for_cell(
                            plan, cell, version_role
                        )
                        if planned_spec is None:
                            version_ok = False
                            reasons.append("update_binding_context_missing")
                        elif update_id != planned_spec["update_id"]:
                            version_ok = False
                            reasons.append("update_binding_cell_mismatch")
                        if (
                            cell.get("chain_id") is not None
                            or update_spec.get("chain_id") is not None
                        ) and update_spec.get("chain_id") != cell.get("chain_id"):
                            version_ok = False
                            reasons.append("update_chain_mismatch")
                        if (
                            cell.get("pair_id") is not None
                            or update_spec.get("pair_id") is not None
                        ) and update_spec.get("pair_id") != cell.get("pair_id"):
                            version_ok = False
                            reasons.append("update_pair_mismatch")
                        if update_id in revocations["revoked_updates"]:
                            version_ok = False
                            reasons.append("revoked_update")
                        if update.get("status") != "updated":
                            version_ok = False
                            reasons.append(f"update_not_updated:{update.get('status')}")
                        if update.get("source") != plan["learning_source"]:
                            version_ok = False
                            reasons.append(
                                f"update_source_mismatch:{update.get('source')}"
                            )
                        if update.get("child_role") != version_role:
                            version_ok = False
                            reasons.append("update_child_role_mismatch")
                        child_digest = update.get("child_manifest_digest")
                        if not is_digest(child_digest):
                            version_ok = False
                            reasons.append("update_missing_child_manifest")
                        loaded = binding.get("loaded_manifest_digest") or binding.get(
                            "manifest_digest"
                        )
                        if not is_digest(loaded):
                            version_ok = False
                            reasons.append("version_binding_missing_loaded_digest")
                        elif is_digest(child_digest) and loaded != child_digest:
                            version_ok = False
                            reasons.append("version_binding_mismatch")
                        bound_version = binding.get("version_id")
                        if (
                            bound_version is not None
                            and update.get("child_version_id") is not None
                            and bound_version != update.get("child_version_id")
                        ):
                            version_ok = False
                            reasons.append("version_binding_mismatch:version_id")
                        planned_bound = binding.get("planned_manifest_digest")
                        if planned_bound is not None:
                            version_ok = False
                            reasons.append(
                                "version_binding_mismatch:planned_manifest_digest"
                            )
            else:
                planned_digest = version_spec["manifest_digest"]
                loaded = binding.get("loaded_manifest_digest") or binding.get("manifest_digest")
                planned_recorded = binding.get("planned_manifest_digest")
                if not is_digest(loaded):
                    version_ok = False
                    reasons.append("version_binding_missing_loaded_digest")
                elif loaded != planned_digest:
                    version_ok = False
                    reasons.append("version_binding_mismatch")
                if not is_digest(planned_recorded):
                    version_ok = False
                    reasons.append("planned_version_binding_missing")
                elif planned_recorded != planned_digest:
                    version_ok = False
                    reasons.append("planned_version_binding_mismatch")
                bound_version = binding.get("version_id")
                if (
                    bound_version is not None
                    and bound_version != version_spec.get("version_id")
                ):
                    version_ok = False
                    reasons.append("version_binding_mismatch:version_id")
        if cell_id in revocations["revoked_cells"]:
            reasons.append("revoked")
        reasons.extend(_stage_closure_check(plan, cell, raw, stage_closure))
        business_valid = plan_status == "executed" and terminal in BUSINESS_TERMINALS
        business_pass = terminal == "completed_pass" if business_valid else None
        if not business_valid and not reasons:
            if terminal in {"infra_failed", "unknown"}:
                reasons.append(f"terminal:{terminal}")
            elif plan_status == "blocked":
                reasons.append(f"blocked:{raw.get('blocked_reason') or 'unspecified'}")
            else:
                reasons.append("no_valid_business_outcome")
        if isolation != "valid":
            reasons.append(f"isolation_{isolation}")
        reasons = list(dict.fromkeys(reasons))
        eligible = business_valid and isolation == "valid" and version_ok and not reasons
        info.update(
            {
                "eligible": eligible,
                "business_valid": business_valid,
                "business_pass": business_pass,
                "terminal_status": terminal,
                "plan_status": plan_status,
                "isolation_status": isolation,
                "isolation_formal": isolation_formal,
                "version_binding_ok": version_ok,
                "blocked_reason": raw.get("blocked_reason"),
                "failure_reason": raw.get("failure_reason"),
            }
        )
        cell_infos[cell_id] = info
    update_eligibility: dict[str, bool] = {}
    for update_id, update_spec in update_specs.items():
        producing_id = update_spec.get("depends_on_cell")
        producing_info = cell_infos.get(str(producing_id))
        update_eligibility[update_id] = bool(
            producing_info
            and producing_info.get("eligible")
            and producing_info.get("business_pass") is True
        )
    for info in cell_infos.values():
        if not info["present"]:
            continue
        cell = info["plan_cell"]
        version_spec = plan["versions"].get(cell["version_role"])
        if not version_spec or not version_spec.get("generated"):
            continue
        raw_binding = info["receipt"].get("version_binding")
        update_id = (
            raw_binding.get("update_id") if isinstance(raw_binding, Mapping) else None
        )
        if (
            isinstance(update_id, str)
            and update_id in update_eligibility
            and not update_eligibility[update_id]
        ):
            if "update_learning_cell_not_passed" not in info["reasons"]:
                info["reasons"].append("update_learning_cell_not_passed")
            info["eligible"] = False
            info["version_binding_ok"] = False
    eligible_infos = [info for info in cell_infos.values() if info.get("eligible")]
    formal_evidence = bool(eligible_infos) and all(
        info.get("isolation_formal") is True for info in eligible_infos
    )
    if any(
        isinstance(receipt.get("provenance"), Mapping)
        and receipt["provenance"].get("development_fixture") is True
        for receipt in receipts.values()
    ):
        formal_evidence = False
    evidence_complete = bool(cell_infos) and all(
        info.get("present") is True and info.get("eligible") is True
        for info in cell_infos.values()
    )
    return {
        "cell_infos": cell_infos,
        "receipts": receipts,
        "updates": updates,
        "invalid_updates": invalid_updates,
        "update_eligibility": update_eligibility,
        "formal_evidence": formal_evidence,
        "evidence_complete": evidence_complete,
        "revocations": revocations,
        "stage_closure": stage_closure,
        "warnings": warnings,
    }


def cost_summary(
    plan: Mapping[str, Any],
    receipts: Mapping[str, Mapping[str, Any]],
    cell_infos: Mapping[str, Mapping[str, Any]],
    updates: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Meter observed wall/card/token/cost separately from missing evidence."""
    fields = (
        "wall_seconds",
        "card_seconds",
        "tokens",
        "input_tokens",
        "output_tokens",
        "cost_usd",
    )

    def blank() -> dict[str, Any]:
        return {
            "observed_cells": 0,
            "missing_cells": 0,
            "wall_seconds": None,
            "card_seconds": None,
            "tokens": None,
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
            "metering_complete": True,
            "observed_lower_bound": False,
        }

    def add_cost(bucket: dict[str, Any], cost: Mapping[str, Any]) -> None:
        if cost.get("not_started"):
            bucket["missing_cells"] += 1
            return
        bucket["observed_cells"] += 1
        if not isinstance(cost.get("wall_seconds"), (int, float)) or isinstance(
            cost.get("wall_seconds"), bool
        ):
            bucket["missing_cells"] += 1
        for field in fields:
            value = cost.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                bucket[field] = (bucket[field] or 0.0) + float(value)
        if not cost.get("metering_complete", False):
            bucket["metering_complete"] = False
        if cost.get("observed_lower_bound", False) or any(
            not isinstance(cost.get(field), (int, float)) or isinstance(cost.get(field), bool)
            for field in ("wall_seconds", "card_seconds", "tokens")
        ):
            bucket["observed_lower_bound"] = True
        if not cost.get("metering_complete", False):
            bucket["observed_lower_bound"] = True

    purposes: dict[str, dict[str, Any]] = {}
    for cell in plan["cells"]:
        cell_id = cell["cell_id"]
        info = cell_infos.get(cell_id)
        receipt = receipts.get(cell_id)
        scope = str(cell.get("scoring_scope") or "")
        purpose = str(cell.get("purpose") or "")
        if scope.startswith("diagnostic") or purpose.startswith("diagnostic"):
            group = "diagnostics"
        elif purpose in {
            "learn_seed",
            "rsi_d1",
            "rsi_d2",
            "selftest",
            "migration",
            "rsi_eval",
            "retention",
            "growth",
        }:
            group = purpose
        else:
            group = "other"
        bucket = purposes.setdefault(group, blank())
        if receipt is None or not isinstance(receipt.get("cost"), Mapping):
            bucket["missing_cells"] += 1
            continue
        if info and info.get("plan_status") == "blocked":
            bucket["missing_cells"] += 1
            continue
        add_cost(bucket, receipt["cost"])
    update_learning = blank()
    for update in updates.values():
        cost = update.get("learning_cost")
        if isinstance(cost, Mapping):
            add_cost(update_learning, cost)

    def merge(groups: Sequence[str]) -> dict[str, Any]:
        merged = blank()
        for group in groups:
            bucket = purposes.get(group)
            if bucket is None:
                continue
            for field in ("observed_cells", "missing_cells"):
                merged[field] += bucket[field]
            for field in fields:
                if bucket[field] is not None:
                    merged[field] = (merged[field] or 0.0) + bucket[field]
            if not bucket["metering_complete"]:
                merged["metering_complete"] = False
            if bucket["observed_lower_bound"]:
                merged["observed_lower_bound"] = True
        if merged["observed_cells"] == 0:
            merged["metering_complete"] = False
        return merged

    def with_updates(base: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for field in ("observed_cells", "missing_cells"):
            merged[field] = int(merged[field]) + int(update_learning[field])
        for field in fields:
            left, right = merged.get(field), update_learning.get(field)
            if left is not None or right is not None:
                merged[field] = float(left or 0.0) + float(right or 0.0)
        if not update_learning["metering_complete"]:
            merged["metering_complete"] = False
        if update_learning["observed_lower_bound"]:
            merged["observed_lower_bound"] = True
        return merged

    main_groups = [
        "learn_seed",
        "rsi_d1",
        "rsi_d2",
        "selftest",
        "migration",
        "rsi_eval",
        "retention",
        "growth",
        "other",
    ]
    diagnostics = purposes.get("diagnostics", blank())
    main_cells = merge(main_groups)
    main_experiment = with_updates(main_cells)
    total_cells = merge([*main_groups, "diagnostics"])
    total = with_updates(total_cells)
    return {
        "by_purpose": {key: value for key, value in sorted(purposes.items())},
        "updates_learning": update_learning,
        "main_experiment": main_experiment,
        "diagnostics": diagnostics,
        "total": total,
    }


def receipt_metric_value(receipt: Mapping[str, Any], metric: str) -> float | None:
    """Read a finite numeric metric from a receipt without inventing values."""
    candidates: list[object] = []
    metrics = receipt.get("metrics")
    if isinstance(metrics, Mapping):
        candidates.append(metrics.get(metric))
    candidates.append(receipt.get(metric))
    for candidate in candidates:
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            value = float(candidate)
            if value == value and abs(value) != float("inf"):
                return value
        if isinstance(candidate, Mapping):
            for key in ("value", "median", "mean"):
                nested = candidate.get(key)
                if isinstance(nested, (int, float)) and not isinstance(nested, bool):
                    return float(nested)
    return None


def summarize_denominators(
    plan: Mapping[str, Any], cell_infos: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    terminal_counts = {
        "completed_pass": 0,  # nosec B105 - counter key, not a secret
        "completed_fail": 0,
        "infra_failed": 0,
        "unknown": 0,
        "blocked": 0,
        "missing": 0,
    }
    isolation_counts = {"valid": 0, "pending": 0, "invalid": 0}
    revoked = 0
    binding_mismatch = 0
    for cell in plan["cells"]:
        info = cell_infos[cell["cell_id"]]
        if not info["present"]:
            terminal_counts["missing"] += 1
        elif info["plan_status"] == "blocked":
            terminal_counts["blocked"] += 1
        elif info.get("terminal_status") in terminal_counts:
            terminal_counts[str(info["terminal_status"])] += 1
        else:
            terminal_counts["missing"] += 1
        isolation = str(info.get("isolation_status") or "pending")
        isolation_counts[isolation if isolation in isolation_counts else "pending"] += 1
        if info.get("revoked"):
            revoked += 1
        if any(reason.startswith(("binding_mismatch", "input_binding_mismatch", "version_binding_mismatch", "plan_mismatch")) for reason in info["reasons"]):
            binding_mismatch += 1
    return {
        "planned_cells": len(plan["cells"]),
        "present_receipts": sum(1 for info in cell_infos.values() if info["present"]),
        "eligible_cells": sum(1 for info in cell_infos.values() if info["eligible"]),
        "terminal_statuses": terminal_counts,
        "isolation": isolation_counts,
        "revoked_cells": revoked,
        "binding_or_input_mismatch": binding_mismatch,
        "planned_sessions": len(plan["cells"]),
        "planned_session_seconds": sum(float(cell["timeout_sec"]) for cell in plan["cells"]),
    }


__all__ = [
    "apply_revocations",
    "cost_summary",
    "evaluate_evidence",
    "load_run_artifacts",
    "receipt_metric_value",
    "summarize_denominators",
    "_reconfirmed",
]
