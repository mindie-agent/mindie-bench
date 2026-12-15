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

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_bench.evaluation.evolution_protocol import (
    STAGE_CLOSURE_SCHEMA,
    canonical_digest,
    is_digest,
    load_document,
    load_update_receipts,
)
from mindie_bench.io import read_json

BUSINESS_TERMINALS = frozenset({"completed_pass", "completed_fail"})
ALL_TERMINALS = frozenset(
    {"completed_pass", "completed_fail", "infra_failed", "unknown"}
)


def _ensure_mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _receipt_key(receipt: Mapping[str, Any]) -> str:
    return canonical_digest(
        {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    )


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


def _normalize_updates(
    plan: Mapping[str, Any], raw: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    updates: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    specs = {update["update_id"]: update for update in plan["updates"]}
    for item in raw:
        update_id = item.get("update_id")
        if type(update_id) is not str or not update_id:
            raise ValueError("update receipt is missing update_id")
        normalized = dict(item)
        plan_sha = normalized.get("plan_sha256")
        if plan_sha is not None and plan_sha != plan["plan_sha256"]:
            warnings.append(f"update_plan_mismatch:{update_id}")
            continue
        spec = specs.get(update_id)
        if spec is not None:
            normalized.setdefault("parent_role", spec["parent_role"])
            normalized.setdefault("child_role", spec["child_role"])
            normalized.setdefault("plan_id", plan["plan_id"])
        if update_id in updates:
            if _receipt_key(updates[update_id]) != _receipt_key(normalized):
                raise ValueError(f"conflicting update receipts for {update_id}")
            continue
        updates[update_id] = normalized
    return updates, warnings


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


def _isolation_status(receipt: Mapping[str, Any]) -> str:
    top = receipt.get("isolation_status")
    nested = receipt.get("isolation")
    nested_status = nested.get("status") if isinstance(nested, Mapping) else None
    values = [str(value).lower() for value in (top, nested_status) if value is not None]
    if "invalid" in values:
        return "invalid"
    if "valid" in values and all(value == "valid" for value in values):
        if isinstance(nested, Mapping):
            actual = nested.get("actual_access")
            if isinstance(actual, Mapping):
                for key in ("oracle_readable", "other_session_materials"):
                    if str(actual.get(key, "unknown")).lower() not in {"true", "false"}:
                        return "pending"
                if str(actual.get("process_confinement", "unknown")).lower() in {
                    "",
                    "unknown",
                    "host_controlled",
                }:
                    return "pending"
                formal = actual.get("formal_isolation_evidence", nested.get("formal_isolation_evidence"))
                development_only = actual.get("development_only", nested.get("development_only"))
                provenance = receipt.get("provenance")
                fixture = isinstance(provenance, Mapping) and provenance.get("development_fixture") is True
                if formal is False and not (development_only is True and fixture):
                    return "pending"
        return "valid"
    if values:
        return values[0]
    return "pending"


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
    updates, update_warnings = _normalize_updates(plan, raw_updates)
    revocations = apply_revocations(plan, receipts, updates, raw_revocations)
    warnings = list(update_warnings)
    cell_infos: dict[str, dict[str, Any]] = {}
    cell_by_id = {cell["cell_id"]: cell for cell in plan["cells"]}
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
                    "business_pass": None,
                    "terminal_status": None,
                    "plan_status": "planned",
                    "isolation_status": "pending",
                    "version_binding_ok": False,
                }
            )
            cell_infos[cell_id] = info
            continue
        terminal, plan_status = _normalized_terminal(raw)
        isolation = _isolation_status(raw)
        if raw.get("plan_sha256") is None:
            info["warnings"].append("receipt_missing_plan_sha256")
        elif raw.get("plan_sha256") != plan["plan_sha256"]:
            reasons.append("plan_mismatch")
        for field, expected in (
            ("task_id", cell["task_id"]),
            ("version_role", cell["version_role"]),
            ("chain_id", cell.get("chain_id")),
            ("pair_id", cell.get("pair_id")),
            ("chapter", None),
        ):
            if field == "chapter":
                continue
            actual = raw.get(field, expected)
            if actual != expected:
                reasons.append(f"binding_mismatch:{field}")
        if "repetition" in raw and raw["repetition"] != cell["repetition"]:
            reasons.append("binding_mismatch:repetition")
        if raw.get("input_digest") is None:
            info["warnings"].append("input_binding_unrecorded")
        elif raw.get("input_digest") != cell["input_digest"]:
            reasons.append("input_binding_mismatch")
        task = plan["tasks"][cell["task_id"]]
        for field, expected in (
            ("task_digest", task["task_digest"]),
            ("judge_digest", task["judge_digest"]),
        ):
            if raw.get(field) is not None and raw[field] != expected:
                reasons.append(f"binding_mismatch:{field}")
        version_role = cell["version_role"]
        version_spec = plan["versions"].get(version_role)
        version_ok = version_spec is not None
        if version_spec is None:
            reasons.append(f"unknown_version_role:{version_role}")
        else:
            binding = raw.get("version_binding")
            binding = dict(binding) if isinstance(binding, Mapping) else {}
            if binding.get("binding_rejected") is True or binding.get("matched") is False:
                version_ok = False
                reasons.append("version_binding_rejected")
            if version_spec["generated"]:
                update_id = binding.get("update_id")
                if not isinstance(update_id, str):
                    candidates = [
                        update
                        for update in plan["updates"]
                        if update["child_role"] == version_role
                        and update.get("chain_id") == cell.get("chain_id")
                        and (
                            cell.get("pair_id") is None
                            or update.get("pair_id") == cell.get("pair_id")
                        )
                    ]
                    if len(candidates) == 1:
                        update_id = candidates[0]["update_id"]
                update = updates.get(update_id) if isinstance(update_id, str) else None
                if update is None:
                    version_ok = False
                    reasons.append("missing_update_receipt")
                else:
                    if update_id in revocations["revoked_updates"]:
                        version_ok = False
                        reasons.append("revoked_update")
                    if update.get("status") != "updated":
                        version_ok = False
                        reasons.append(f"update_not_updated:{update.get('status')}")
                    if update.get("source") != plan["learning_source"]:
                        version_ok = False
                        reasons.append(f"update_source_mismatch:{update.get('source')}")
                    if update.get("child_role") != version_role:
                        version_ok = False
                        reasons.append("update_child_role_mismatch")
                    child_digest = update.get("child_manifest_digest")
                    if not is_digest(child_digest):
                        version_ok = False
                        reasons.append("update_missing_child_manifest")
                    loaded = binding.get("loaded_manifest_digest") or binding.get("manifest_digest")
                    if loaded is not None and is_digest(child_digest) and loaded != child_digest:
                        version_ok = False
                        reasons.append("version_binding_mismatch")
                    if (
                        isinstance(binding.get("update_id"), str)
                        and update_id is not None
                        and binding.get("update_id") != update_id
                    ):
                        version_ok = False
                        reasons.append("binding_mismatch:update_id")
            else:
                planned_digest = version_spec["manifest_digest"]
                loaded = binding.get("loaded_manifest_digest") or binding.get("manifest_digest")
                planned_recorded = binding.get("planned_manifest_digest")
                if loaded is not None and loaded != planned_digest:
                    version_ok = False
                    reasons.append("version_binding_mismatch")
                if planned_recorded is not None and planned_recorded != planned_digest:
                    version_ok = False
                    reasons.append("planned_version_binding_mismatch")
                if not binding:
                    info["warnings"].append("version_binding_unrecorded")
        if cell_id in revocations["revoked_cells"]:
            reasons.append("revoked")
        reasons.extend(_stage_closure_check(plan, cell, raw, stage_closure))
        business_valid = terminal in BUSINESS_TERMINALS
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
        eligible = business_valid and isolation == "valid" and version_ok and not reasons
        info.update(
            {
                "eligible": eligible,
                "business_valid": business_valid,
                "business_pass": business_pass,
                "terminal_status": terminal,
                "plan_status": plan_status,
                "isolation_status": isolation,
                "version_binding_ok": version_ok,
                "blocked_reason": raw.get("blocked_reason"),
                "failure_reason": raw.get("failure_reason"),
            }
        )
        cell_infos[cell_id] = info
    return {
        "cell_infos": cell_infos,
        "receipts": receipts,
        "updates": updates,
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
        "completed_pass": 0,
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
