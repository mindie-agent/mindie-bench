"""Offline, recomputable scoring for the three-layer evolution protocol.

[Role] Recompute SI, E2E, RSI, retention, growth, diagnostics, coverage and
costs from frozen plans and raw execution receipts.
[Invariants] Only isolated, bound, non-revoked completed outcomes enter paired
scores; plan denominators retain blocked/invalid/missing cells; diagnostics
never alter main scores; private paths and seeds are stripped from Markdown.
[Timeouts & Locks] Pure offline reads and deterministic arithmetic.
[Side-Effect Policy] Writes only the caller-selected report file/directory.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_bench.evaluation.evolution_plan import load_plan, verify_plan_digest
from mindie_bench.evaluation.evolution_protocol import (
    STUDY_REPORT_SCHEMA,
    now_utc,
)
from mindie_bench.io import write_json
from mindie_bench.scorer.evolution_evidence import (
    cost_summary,
    evaluate_evidence,
    load_run_artifacts,
    summarize_denominators,
)
from mindie_bench.scorer.evolution_metrics import (
    compute_rsi_metrics as _compute_rsi_metrics,
)
from mindie_bench.scorer.evolution_metrics import (
    compute_si_metrics as _compute_si_metrics,
)
from mindie_bench.scorer.evolution_metrics import (
    hierarchy_mean,
    outcome_label,
    pp,
    ratio,
)
from mindie_bench.scorer.evolution_retention import (
    evaluate_growth,
    evaluate_retention,
    joint_retention_verdict,
)


def compute_si(
    pairs: Sequence[Mapping[str, object]],
    *,
    families: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Recompute paired SI counts and micro/macro gains from simple records."""
    weights = dict(families or {})
    if not weights:
        observed = sorted(
            {str(row.get("family") or "default") for row in pairs} or {"default"}
        )
        weights = {family: 1.0 / len(observed) for family in observed}
    return _compute_si_metrics(pairs, families=weights)


def compute_rsi(
    quartets: Sequence[Mapping[str, object]],
    *,
    families: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Recompute four-version RSI metrics from complete quartet records."""
    weights = dict(families or {})
    if not weights:
        observed = sorted(
            {str(row.get("family") or "default") for row in quartets} or {"default"}
        )
        weights = {family: 1.0 / len(observed) for family in observed}
    return _compute_rsi_metrics(quartets, families=weights)


def compute_retention(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Alias for retention evaluation over qualified evidence."""
    return evaluate_retention(plan, evidence)


def compute_growth(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Alias for product growth evaluation over qualified evidence."""
    return evaluate_growth(plan, evidence)


def _cell_index(plan: Mapping[str, Any]) -> dict[tuple[object, ...], str]:
    index: dict[tuple[object, ...], str] = {}
    for cell in plan["cells"]:
        key = (
            cell.get("chain_id"),
            cell.get("pair_id"),
            cell.get("role"),
            cell.get("repetition"),
        )
        index[key] = cell["cell_id"]
    return index


def _cell_outcome(
    evidence: Mapping[str, Any], cell_id: str | None
) -> dict[str, Any]:
    if cell_id is None:
        return {
            "present": False,
            "eligible": False,
            "business_valid": False,
            "business_pass": None,  # nosec B105 - nullable outcome field, not a secret
            "terminal_status": None,
            "plan_status": "planned",
            "isolation_status": "pending",
            "reasons": ["planned_cell_missing"],
            "receipt": None,
            "revoked": False,
        }
    info = evidence["cell_infos"][cell_id]
    return {
        "cell_id": cell_id,
        **info,
    }


def _pair_reason(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> str:
    if not baseline["present"]:
        return "missing_baseline"
    if candidate.get("plan_status") == "blocked":
        reason = str(candidate.get("blocked_reason") or "")
        if reason.startswith("update_not_updated") or reason.startswith(
            "version_not_available"
        ):
            return "learning_blocked"
        return "candidate_blocked"
    if not candidate["present"]:
        return "missing_candidate"
    if candidate.get("revoked"):
        return "revoked"
    if baseline.get("revoked"):
        return "revoked_baseline"
    if candidate["isolation_status"] != "valid":
        return f"isolation_{candidate['isolation_status']}"
    if baseline["isolation_status"] != "valid":
        return f"isolation_baseline_{baseline['isolation_status']}"
    if candidate.get("terminal_status") in {"infra_failed", "unknown"}:
        return f"terminal_{candidate['terminal_status']}"
    if baseline.get("terminal_status") in {"infra_failed", "unknown"}:
        return f"terminal_baseline_{baseline['terminal_status']}"
    if not candidate["eligible"] or not baseline["eligible"]:
        reasons = list(candidate.get("reasons") or []) + list(
            baseline.get("reasons") or []
        )
        return reasons[0] if reasons else "ineligible"
    return "unknown"


def _family_for_cell(plan: Mapping[str, Any], cell: Mapping[str, Any]) -> str | None:
    if cell.get("family"):
        return str(cell["family"])
    task_id = cell["task_id"]
    family = (plan.get("scoring") or {}).get("task_families", {}).get(task_id)
    if family:
        return str(family)
    task_family = plan["tasks"][task_id].get("scoring_family")
    if task_family:
        return str(task_family)
    families = (plan.get("scoring") or {}).get("families") or {}
    return next(iter(families)) if len(families) == 1 else None


def _planned_delivery_rates(
    plan: Mapping[str, Any],
    evidence: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    families = (plan.get("scoring") or {}).get("families") or {}
    rows = []
    verified_passes = 0
    for cell in cells:
        info = evidence["cell_infos"][cell["cell_id"]]
        passed = 1.0 if info["eligible"] and info["business_pass"] is True else 0.0
        verified_passes += int(passed)
        rows.append(
            {
                "family": _family_for_cell(plan, cell),
                "task_id": cell["task_id"],
                "chain_id": cell.get("chain_id") or "default",
                "repetition": cell["repetition"],
                "value": passed,
            }
        )
    hierarchical = hierarchy_mean(rows, families) if families else {"value": None, "families": {}}
    planned = len(cells)
    return {
        "planned": planned,
        "verified_passes": verified_passes,
        "planned_delivery_rate": ratio(verified_passes, planned) if planned else None,
        "macro_planned_delivery_rate": hierarchical["value"],
        "families": hierarchical["families"],
        "missing_families": hierarchical.get("missing_families", []),
    }


def evaluate_si(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    index = _cell_index(plan)
    families = (plan.get("scoring") or {}).get("families") or {}
    pairs_plan = plan.get("pairs") or []
    chains = plan.get("chains") or []
    eval_repetitions = int(plan.get("eval_repetitions") or 1)
    replanned = len(pairs_plan) * len(chains) * eval_repetitions
    valid_pairs: list[dict[str, Any]] = []
    pair_details: list[dict[str, Any]] = []
    not_comparable: dict[str, int] = {}
    self_pairs: list[dict[str, Any]] = []
    seed_records: list[dict[str, Any]] = []
    learning_units = 0
    learning_successes = 0
    diag_rerun_pairs: list[dict[str, Any]] = []
    diag_auto_pairs: list[dict[str, Any]] = []
    diag_human_pairs: list[dict[str, Any]] = []
    diag_planned = 0
    diag_reasons: dict[str, int] = {}
    for pair in pairs_plan:
        pair_id = pair["pair_id"]
        for chain in chains:
            seed_cell_id = index.get((chain, pair_id, "seed_learning", 1))
            seed_info = _cell_outcome(evidence, seed_cell_id)
            seed_cell = next(
                (cell for cell in plan["cells"] if cell["cell_id"] == seed_cell_id),
                None,
            )
            update_id = seed_cell.get("produces_update") if seed_cell else None
            update = evidence["updates"].get(update_id) if update_id else None
            learning_units += 1
            learning_success = bool(
                seed_info["eligible"]
                and seed_info["business_pass"] is True
                and update
                and update.get("status") == "updated"
                and update.get("source") == plan["learning_source"]
                and update_id not in evidence["revocations"]["revoked_updates"]
            )
            learning_successes += int(learning_success)
            seed_records.append(
                {
                    "pair_id": pair_id,
                    "chain_id": chain,
                    "seed_cell_id": seed_cell_id,
                    "terminal_status": seed_info.get("terminal_status"),
                    "seed_pass": seed_info.get("business_pass"),
                    "update_id": update_id,
                    "update_status": update.get("status") if update else None,
                    "update_reason": update.get("reason") if update else None,
                    "learning_success": learning_success,
                }
            )
            for rep in range(1, eval_repetitions + 1):
                b0_id = index.get((chain, pair_id, "near_baseline", rep))
                b1_id = index.get((chain, pair_id, "near_candidate", rep))
                b0 = _cell_outcome(evidence, b0_id)
                b1 = _cell_outcome(evidence, b1_id)
                pair_record = {"pair_id": pair_id, "chain_id": chain, "repetition": rep}
                if b0["eligible"] and b1["eligible"]:
                    label = outcome_label(b0["business_pass"], b1["business_pass"])
                    family = _family_for_cell(
                        plan,
                        next(cell for cell in plan["cells"] if cell["cell_id"] == b1_id),
                    )
                    diff = float(int(b1["business_pass"]) - int(b0["business_pass"]))
                    record = {
                        "family": family,
                        "task_id": plan["pairs"][0]["near_task"]
                        if len(pairs_plan) == 1
                        else pair.get("near_task"),
                        "chain_id": chain,
                        "repetition": rep,
                        "baseline_pass": b0["business_pass"],
                        "candidate_pass": b1["business_pass"],
                        "diff": diff,
                        "pair_id": pair_id,
                    }
                    valid_pairs.append(record)
                    pair_details.append(
                        {**pair_record, "outcome": label, "diff": diff, "valid": True}
                    )
                else:
                    reason = _pair_reason(b0, b1)
                    not_comparable[reason] = not_comparable.get(reason, 0) + 1
                    pair_details.append(
                        {
                            **pair_record,
                            "outcome": None,
                            "valid": False,
                            "reason": reason,
                            "baseline_reasons": list(b0.get("reasons") or []),
                            "candidate_reasons": list(b1.get("reasons") or []),
                        }
                    )
                a0_id = index.get((chain, pair_id, "self_baseline", rep))
                a1_id = index.get((chain, pair_id, "self_candidate", rep))
                a0 = _cell_outcome(evidence, a0_id)
                a1 = _cell_outcome(evidence, a1_id)
                if a0["eligible"] and a1["eligible"]:
                    self_pairs.append(
                        {
                            "baseline_pass": a0["business_pass"],
                            "candidate_pass": a1["business_pass"],
                            "family": _family_for_cell(
                                plan,
                                next(
                                    cell
                                    for cell in plan["cells"]
                                    if cell["cell_id"] == a1_id
                                ),
                            ),
                            "task_id": pair["self_task"],
                            "chain_id": chain,
                            "repetition": rep,
                        }
                    )
                # Diagnostics never enter main pair collections above.
                rerun_id = index.get((chain, pair_id, "diag_same_version_rerun", rep))
                if rerun_id is not None:
                    diag_planned += 1
                    rerun = _cell_outcome(evidence, rerun_id)
                    if b0["eligible"] and rerun["eligible"]:
                        diag_rerun_pairs.append(
                            {
                                "chain_id": chain,
                                "repetition": rep,
                                "first": b0["business_pass"],
                                "second": rerun["business_pass"],
                            }
                        )
                    else:
                        reason = _pair_reason(b0, rerun)
                        diag_reasons[f"same_version_rerun:{reason}"] = (
                            diag_reasons.get(f"same_version_rerun:{reason}", 0) + 1
                        )
                for role, source_kind, bucket in (
                    ("diag_direct_auto", "auto", diag_auto_pairs),
                    ("diag_direct_human", "human", diag_human_pairs),
                ):
                    diag_id = index.get((chain, pair_id, role, rep))
                    if diag_id is None:
                        continue
                    diag_planned += 1
                    diag_outcome = _cell_outcome(evidence, diag_id)
                    reference = b1 if source_kind == "auto" else _cell_outcome(
                        evidence,
                        index.get((chain, pair_id, "diag_direct_auto", rep)),
                    )
                    if reference["eligible"] and diag_outcome["eligible"]:
                        bucket.append(
                            {
                                "chain_id": chain,
                                "repetition": rep,
                                "baseline_pass": reference["business_pass"],
                                "candidate_pass": diag_outcome["business_pass"],
                            }
                        )
                    else:
                        reason = _pair_reason(reference, diag_outcome)
                        key = f"direct_{source_kind}:{reason}"
                        diag_reasons[key] = diag_reasons.get(key, 0) + 1
    si_metrics = compute_si(valid_pairs, families=families)
    counts = si_metrics["counts"]
    baseline_cells = [
        cell for cell in plan["cells"] if cell.get("scoring_scope") == "near" and cell["role"] == "near_baseline"
    ]
    candidate_cells = [
        cell for cell in plan["cells"] if cell.get("scoring_scope") == "near" and cell["role"] == "near_candidate"
    ]
    baseline_delivery = _planned_delivery_rates(plan, evidence, baseline_cells)
    candidate_delivery = _planned_delivery_rates(plan, evidence, candidate_cells)
    if (
        baseline_delivery["macro_planned_delivery_rate"] is not None
        and candidate_delivery["macro_planned_delivery_rate"] is not None
    ):
        delta_e2e = (
            candidate_delivery["macro_planned_delivery_rate"]
            - baseline_delivery["macro_planned_delivery_rate"]
        )
    else:
        delta_e2e = None
    self_counts = (
        compute_si(self_pairs, families=families)["counts"] if self_pairs else None
    )
    self_micro = self_counts["micro_gain"] if self_counts else None
    rerun_valid = len(diag_rerun_pairs)
    rerun_flips = sum(
        1 for row in diag_rerun_pairs if row["first"] != row["second"]
    )
    rerun_p2f = sum(
        1 for row in diag_rerun_pairs if row["first"] is True and row["second"] is False
    )
    rerun_f2p = sum(
        1 for row in diag_rerun_pairs if row["first"] is False and row["second"] is True
    )
    auto_metrics = compute_si(diag_auto_pairs, families=families) if diag_auto_pairs else None
    human_metrics = compute_si(diag_human_pairs, families=families) if diag_human_pairs else None
    revoked_confirmation = any(
        cell["cell_id"] in evidence["revocations"]["revoked_cells"]
        for cell in plan["cells"]
        if str(cell.get("scoring_scope") or "") in {"near", "self", "learning"}
    ) or bool(
        set(evidence["revocations"]["revoked_updates"])
        and any(
            update.get("child_role") == "V1"
            for update in plan["updates"]
            if update["update_id"] in evidence["revocations"]["revoked_updates"]
        )
    )
    result = {
        "learning_source": plan["learning_source"],
        "title": f"conditional_si_gain [{plan['learning_source']}]",
        "counts": counts,
        "conditional_gain": si_metrics["macro_gain"],
        "delta_si": si_metrics["macro_gain"],
        "delta_si_pp": pp(si_metrics["macro_gain"]),
        "micro_gain": si_metrics["micro_gain"],
        "micro_gain_pp": pp(si_metrics["micro_gain"]),
        "macro_gain": si_metrics["macro_gain"],
        "new_pass_rate": counts.get("new_pass_rate"),
        "regression_rate": counts.get("regression_rate"),
        "families": si_metrics["families"],
        "missing_families": si_metrics["missing_families"],
        "planned_pairs": replanned,
        "valid_pairs": counts["N"],
        "pair_coverage": ratio(int(counts["N"]), replanned),
        "not_comparable": dict(sorted(not_comparable.items())),
        "pairs": pair_details,
        "seed_records": seed_records,
        "learning_success_count": learning_successes,
        "learning_units": learning_units,
        "learning_success_rate": ratio(learning_successes, learning_units),
        "planned_delivery": {
            "baseline": baseline_delivery,
            "candidate": candidate_delivery,
            "delta_e2e": delta_e2e,
            "delta_e2e_pp": pp(delta_e2e),
            "micro": {
                "baseline": baseline_delivery["planned_delivery_rate"],
                "candidate": candidate_delivery["planned_delivery_rate"],
                "delta": (
                    candidate_delivery["planned_delivery_rate"]
                    - baseline_delivery["planned_delivery_rate"]
                    if baseline_delivery["planned_delivery_rate"] is not None
                    and candidate_delivery["planned_delivery_rate"] is not None
                    else None
                ),
            },
        },
        "self_retest": {
            "counts": self_counts,
            "delta_self": self_micro,
            "delta_self_pp": pp(self_micro),
        },
        "diagnostics": {
            "declared": list((plan.get("diagnostics") or {}).get("declared") or []),
            "planned_cells": diag_planned,
            "not_comparable": dict(sorted(diag_reasons.items())),
            "same_version_rerun": {
                "enabled": bool((plan.get("diagnostics") or {}).get("same_version_rerun")),
                "valid_pairs": rerun_valid,
                "flips": rerun_flips,
                "pass_to_fail": rerun_p2f,
                "fail_to_pass": rerun_f2p,
                "flip_rate": ratio(rerun_flips, rerun_valid),
                "status": "not_enabled"
                if not (plan.get("diagnostics") or {}).get("same_version_rerun")
                else ("observed" if rerun_valid else "no_valid_pairs"),
            },
            "direct_auto": {
                "enabled": bool((plan.get("diagnostics") or {}).get("direct_auto")),
                "compared_to": "B1",
                "metrics": auto_metrics,
                "valid_pairs": auto_metrics["counts"]["N"] if auto_metrics else 0,
            },
            "direct_human": {
                "enabled": bool((plan.get("diagnostics") or {}).get("direct_human")),
                "compared_to": "direct_auto",
                "metrics": human_metrics,
                "valid_pairs": human_metrics["counts"]["N"] if human_metrics else 0,
            },
        },
        "confirmatory_conclusion_valid": not revoked_confirmation,
        "revocation_affects_main": revoked_confirmation,
    }
    return result


def _rsi_chain_qualification(
    plan: Mapping[str, Any], evidence: Mapping[str, Any]
) -> tuple[dict[str, Any], int]:
    updates_by_chain_role: dict[tuple[str, str], dict[str, Any]] = {}
    for update in plan["updates"]:
        updates_by_chain_role[(update.get("chain_id"), update["child_role"])] = update
    revoked_updates = evidence["revocations"]["revoked_updates"]
    revoked_versions = set(evidence["revocations"]["affected_versions"])
    chains = plan.get("chains") or []
    result: dict[str, Any] = {}
    complete = 0
    for chain in chains:
        roles: dict[str, Any] = {
            "V0": {
                "available": True,
                "reason": None,
                "manifest_digest": plan["versions"]["V0"]["manifest_digest"],
                "version_id": plan["versions"]["V0"]["version_id"],
            }
        }
        v0_revoked = "V0" in revoked_versions
        if v0_revoked:
            roles["V0"] = {
                "available": False,
                "reason": "revoked_version",
                "manifest_digest": None,
                "version_id": None,
            }
        for role, parent_role in (
            ("V1", "V0"),
            ("V2_exp", "V1"),
            ("V2_control", "V0"),
        ):
            plan_version = plan["versions"].get(role)
            if plan_version is not None and not plan_version.get("generated"):
                available = bool(roles[parent_role]["available"]) and role not in revoked_versions
                roles[role] = {
                    "available": available,
                    "reason": (
                        None
                        if available
                        else (
                            f"parent_version_unavailable:{parent_role}"
                            if not roles[parent_role]["available"]
                            else "revoked_version"
                        )
                    ),
                    "manifest_digest": plan_version.get("manifest_digest") if available else None,
                    "version_id": plan_version.get("version_id") if available else None,
                    "update_id": None,
                }
                continue
            update = updates_by_chain_role.get((chain, role))
            update_id = update["update_id"] if update else None
            stored = evidence["updates"].get(update_id) if update_id else None
            reason = None
            available = False
            manifest_digest = None
            version_id = None
            if not roles[parent_role]["available"]:
                reason = f"parent_version_unavailable:{parent_role}"
            elif update_id in revoked_updates:
                reason = "revoked_update"
            elif role in revoked_versions:
                reason = "revoked_version"
            elif stored is None:
                reason = "update_missing"
            elif stored.get("status") != "updated":
                reason = f"update_{stored.get('status')}:{stored.get('reason')}"
            elif stored.get("source") != plan["learning_source"]:
                reason = f"update_source_mismatch:{stored.get('source')}"
            elif not stored.get("child_manifest_digest"):
                reason = "update_missing_child_manifest"
            else:
                available = True
                manifest_digest = stored.get("child_manifest_digest")
                version_id = stored.get("child_version_id")
            roles[role] = {
                "available": available,
                "reason": reason,
                "manifest_digest": manifest_digest,
                "version_id": version_id,
                "update_id": update_id,
            }
        result[chain] = roles
        if all(roles[role]["available"] for role in ("V0", "V1", "V2_exp", "V2_control")):
            complete += 1
    return result, complete


def _evaluate_experience_swap(
    plan: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    diagnostics = plan.get("diagnostics") or {}
    swap = diagnostics.get("experience_swap") or {}
    if not swap.get("enabled"):
        return {"enabled": False, "status": "not_enabled"}
    cells = [
        cell
        for cell in plan["cells"]
        if cell.get("scoring_scope") == "diagnostic_experience_swap"
    ]
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for cell in cells:
        intervention = cell.get("intervention") or {}
        key = (cell.get("chain_id"), cell["task_id"], cell["repetition"])
        group = grouped.setdefault(
            key,
            {
                "chain_id": cell.get("chain_id"),
                "task_id": cell["task_id"],
                "repetition": cell["repetition"],
                "combinations": {},
            },
        )
        receiver = str(intervention.get("receiver") or cell["version_role"])
        variant = str(intervention.get("variant") or "")
        info = evidence["cell_infos"][cell["cell_id"]]
        group["combinations"][(receiver, variant)] = {
            "eligible": info["eligible"],
            "pass": info["business_pass"],
            "reasons": info["reasons"],
        }
    receivers = sorted(
        {receiver for key in grouped.values() for receiver, _ in key["combinations"]}
    ) or list(swap.get("receivers") or [])
    complete_groups = []
    incomplete_groups = []
    for key, group in sorted(grouped.items()):
        expected = all(
            group["combinations"].get((receiver, variant), {}).get("eligible")
            for receiver in receivers
            for variant in ("baseline", "E2_0", "E2_1")
        )
        if not expected:
            reasons = {
                f"{receiver}:{variant}": group["combinations"].get(
                    (receiver, variant), {}
                ).get("reasons", ["missing"])
                for receiver in receivers
                for variant in ("baseline", "E2_0", "E2_1")
            }
            incomplete_groups.append({**{k: group[k] for k in ("chain_id", "task_id", "repetition")}, "reasons": reasons})
            continue
        complete_groups.append(group)
    by_receiver: dict[str, Any] = {}
    for receiver in receivers:
        baseline_values = [
            float(group["combinations"][(receiver, "baseline")]["pass"])
            for group in complete_groups
        ]
        e20_values = [
            float(group["combinations"][(receiver, "E2_0")]["pass"])
            for group in complete_groups
        ]
        e21_values = [
            float(group["combinations"][(receiver, "E2_1")]["pass"])
            for group in complete_groups
        ]
        if not complete_groups:
            by_receiver[receiver] = {
                "baseline": None,
                "plus_e2_0": None,
                "plus_e2_1": None,
                "source_effect": None,
                "lift_e2_0": None,
                "lift_e2_1": None,
                "observed_groups": 0,
            }
            continue
        baseline_mean = sum(baseline_values) / len(baseline_values)
        e20_mean = sum(e20_values) / len(e20_values)
        e21_mean = sum(e21_values) / len(e21_values)
        by_receiver[receiver] = {
            "baseline": baseline_mean,
            "plus_e2_0": e20_mean,
            "plus_e2_1": e21_mean,
            "source_effect": e21_mean - e20_mean,
            "source_effect_pp": (e21_mean - e20_mean) * 100.0,
            "lift_e2_0": e20_mean - baseline_mean,
            "lift_e2_0_pp": (e20_mean - baseline_mean) * 100.0,
            "lift_e2_1": e21_mean - baseline_mean,
            "lift_e2_1_pp": (e21_mean - baseline_mean) * 100.0,
            "observed_groups": len(complete_groups),
        }
    source_effects = [
        value["source_effect"]
        for value in by_receiver.values()
        if value["source_effect"] is not None
    ]
    return {
        "enabled": True,
        "status": "observed" if complete_groups else "incomplete_or_no_groups",
        "planned_groups": len(grouped),
        "complete_groups": len(complete_groups),
        "incomplete_groups": incomplete_groups[:20],
        "receivers": by_receiver,
        "source_effect_mean": (
            sum(source_effects) / len(source_effects) if source_effects else None
        ),
        "attribution_available": bool(complete_groups),
    }


def _evaluate_strategy_diagnostic(
    plan: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    diagnostics = plan.get("diagnostics") or {}
    strategy = diagnostics.get("learning_strategy") or {}
    if not strategy.get("enabled"):
        return {"enabled": False, "status": "not_enabled"}
    cells = [
        cell
        for cell in plan["cells"]
        if cell.get("scoring_scope") == "diagnostic_learning_strategy"
    ]
    families = (plan.get("scoring") or {}).get("families") or {}
    groups = list(strategy.get("groups") or ["initial", "old_rule", "new_rule"])
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for cell in cells:
        intervention = cell.get("intervention") or {}
        key = (cell.get("chain_id"), cell["task_id"], cell["repetition"])
        group = grouped.setdefault(
            key,
            {
                "chain_id": cell.get("chain_id"),
                "task_id": cell["task_id"],
                "repetition": cell["repetition"],
                "groups": {},
            },
        )
        group_name = str(intervention.get("group") or "")
        info = evidence["cell_infos"][cell["cell_id"]]
        group["groups"][group_name] = {
            "eligible": info["eligible"],
            "pass": info["business_pass"],
            "reasons": info["reasons"],
            "family": _family_for_cell(plan, cell),
        }
    complete: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        if all(
            group["groups"].get(name, {}).get("eligible") for name in groups
        ):
            complete.append(group)
        else:
            incomplete.append(
                {
                    "chain_id": group["chain_id"],
                    "task_id": group["task_id"],
                    "repetition": group["repetition"],
                    "reasons": {
                        name: group["groups"].get(name, {}).get("reasons", ["missing"])
                        for name in groups
                    },
                }
            )
    if not complete:
        return {
            "enabled": True,
            "status": "incomplete_or_no_groups",
            "planned_triples": len(grouped),
            "valid_triples": 0,
            "coverage": ratio(0, len(grouped)) if grouped else None,
            "initial_mean": None,
            "old_rule_mean": None,
            "new_rule_mean": None,
            "old_rule_gain": None,
            "new_rule_gain": None,
            "strategy_effect": None,
            "incomplete_groups": incomplete[:20],
        }
    means = {}
    rows_by_diff: dict[str, list[dict[str, Any]]] = {
        "old_rule_gain": [],
        "new_rule_gain": [],
        "strategy_effect": [],
    }
    for name in groups:
        means[name] = sum(
            float(group["groups"][name]["pass"]) for group in complete
        ) / len(complete)
    initial = "initial"
    old_rule = "old_rule" if "old_rule" in groups else groups[1]
    new_rule = "new_rule" if "new_rule" in groups else groups[2]
    for group in complete:
        initial_pass = int(group["groups"][initial]["pass"])
        old_pass = int(group["groups"][old_rule]["pass"])
        new_pass = int(group["groups"][new_rule]["pass"])
        family = group["groups"][old_rule].get("family") or (
            next(iter(families)) if len(families) == 1 else None
        )
        base = {
            "family": family,
            "task_id": group["task_id"],
            "chain_id": group["chain_id"] or "default",
            "repetition": group["repetition"],
        }
        rows_by_diff["old_rule_gain"].append({**base, "value": old_pass - initial_pass})
        rows_by_diff["new_rule_gain"].append({**base, "value": new_pass - initial_pass})
        rows_by_diff["strategy_effect"].append(
            {**base, "value": (new_pass - initial_pass) - (old_pass - initial_pass)}
        )
    macro = {
        key: hierarchy_mean(rows, families)["value"] if families else None
        for key, rows in rows_by_diff.items()
    }
    micro = {
        key: sum(row["value"] for row in rows) / len(rows)
        for key, rows in rows_by_diff.items()
    }
    return {
        "enabled": True,
        "status": "observed",
        "planned_triples": len(grouped),
        "valid_triples": len(complete),
        "coverage": ratio(len(complete), len(grouped)) if grouped else None,
        "initial_mean": means.get(initial),
        "old_rule_mean": means.get(old_rule),
        "new_rule_mean": means.get(new_rule),
        "old_rule_gain": micro["old_rule_gain"],
        "new_rule_gain": micro["new_rule_gain"],
        "strategy_effect": micro["strategy_effect"],
        "old_rule_gain_macro": macro["old_rule_gain"],
        "new_rule_gain_macro": macro["new_rule_gain"],
        "strategy_effect_macro": macro["strategy_effect"],
        "old_rule_gain_pp": micro["old_rule_gain"] * 100.0,
        "new_rule_gain_pp": micro["new_rule_gain"] * 100.0,
        "strategy_effect_pp": micro["strategy_effect"] * 100.0,
        "incomplete_groups": incomplete[:20],
    }


def evaluate_rsi(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    rsi = plan.get("rsi") or {}
    families = (plan.get("scoring") or {}).get("families") or {}
    chains = plan.get("chains") or []
    eval_tasks = rsi.get("eval_tasks") or []
    repetitions = int(rsi.get("eval_repetitions") or 1)
    index = {
        (
            cell.get("chain_id"),
            cell["task_id"],
            cell["version_role"],
            cell["repetition"],
        ): cell["cell_id"]
        for cell in plan["cells"]
        if cell["phase"] == "rsi_eval"
    }
    version_qualification, complete_chains = _rsi_chain_qualification(plan, evidence)
    quartets: list[dict[str, Any]] = []
    incomplete_quartets: list[dict[str, Any]] = []
    planned_quartets = len(chains) * len(eval_tasks) * repetitions
    role_order = ("V0", "V1", "V2_exp", "V2_control")
    for chain in chains:
        for eval_task in eval_tasks:
            task_id = eval_task["task_id"]
            family = (
                eval_task.get("family")
                or plan["tasks"][task_id].get("scoring_family")
                or (next(iter(families)) if len(families) == 1 else None)
            )
            for rep in range(1, repetitions + 1):
                outcomes = {}
                for role in role_order:
                    cell_id = index.get((chain, task_id, role, rep))
                    outcomes[role] = _cell_outcome(evidence, cell_id)
                if all(
                    outcome["eligible"] and outcome["business_valid"]
                    for outcome in outcomes.values()
                ):
                    quartets.append(
                        {
                            "family": family,
                            "task_id": task_id,
                            "chain_id": chain,
                            "repetition": rep,
                            "V0": outcomes["V0"]["business_pass"],
                            "V1": outcomes["V1"]["business_pass"],
                            "V2_exp": outcomes["V2_exp"]["business_pass"],
                            "V2_control": outcomes["V2_control"]["business_pass"],
                        }
                    )
                else:
                    missing = {
                        role: (
                            "missing"
                            if not outcomes[role]["present"]
                            else (outcomes[role]["reasons"] or ["ineligible"])
                        )
                        for role in role_order
                        if not (outcomes[role]["eligible"] and outcomes[role]["business_valid"])
                    }
                    incomplete_quartets.append(
                        {
                            "chain_id": chain,
                            "task_id": task_id,
                            "repetition": rep,
                            "missing_roles": missing,
                        }
                    )
    metrics = compute_rsi(quartets, families=families)
    complete = len(quartets)
    planned_chains = len(chains)
    complete_chain_rate = (
        ratio(complete_chains, planned_chains) if planned_chains else None
    )
    planned_delivery: dict[str, Any] = {}
    for role in role_order:
        cells = [
            cell
            for cell in plan["cells"]
            if cell["phase"] == "rsi_eval" and cell["version_role"] == role
        ]
        delivery = _planned_delivery_rates(plan, evidence, cells)
        delivery["valid_business_outcomes"] = sum(
            1
            for cell in cells
            if evidence["cell_infos"][cell["cell_id"]]["eligible"]
            and evidence["cell_infos"][cell["cell_id"]]["business_valid"]
        )
        planned_delivery[role] = delivery
    thresholds = (plan.get("scoring") or {}).get("thresholds") or {}
    min_rsi_gain = float(thresholds.get("min_rsi_gain", 0.0))
    coverage_required = float(thresholds.get("coverage_required", 1.0))
    delta_rsi = metrics["delta_rsi"]
    delta_1 = metrics["delta_1"]
    delta_0 = metrics["delta_0"]
    first_round = metrics["first_round_gain"]
    micro = metrics["micro"]
    first_round_positive = first_round is not None and first_round > 0
    delta1_positive = delta_1 is not None and delta_1 > 0
    direction_condition = first_round_positive and delta1_positive
    threshold_condition = delta_rsi is not None and delta_rsi >= min_rsi_gain
    coverage = ratio(complete, planned_quartets)
    claim_mode = str(thresholds.get("claim_mode") or "standard")
    complete_chain_ok = complete_chains == planned_chains and planned_chains > 0
    if claim_mode in {"strategy", "learning_strategy", "strategy_delayed"}:
        strategy_criterion = bool(
            delta_1 is not None
            and delta_1 > 0
            and threshold_condition
            and (coverage is not None and coverage >= coverage_required)
            and complete_chain_ok
        )
        standard_conditions = bool(
            direction_condition
            and threshold_condition
            and coverage is not None
            and coverage >= coverage_required
            and complete_chain_ok
        )
    else:
        strategy_criterion = None
        standard_conditions = bool(
            direction_condition
            and threshold_condition
            and coverage is not None
            and coverage >= coverage_required
            and complete_chain_ok
        )
    blind_stage_closed = bool(evidence.get("stage_closure")) or (
        all(
            isinstance(evidence["receipts"].get(cell["cell_id"]), Mapping)
            and evidence["receipts"][cell["cell_id"]].get("blind_stage_closed") is True
            for cell in plan["cells"]
            if cell["phase"] == "rsi_eval"
        )
        and any(cell["phase"] == "rsi_eval" for cell in plan["cells"])
    )
    revoked_main = any(
        cell["cell_id"] in evidence["revocations"]["revoked_cells"]
        for cell in plan["cells"]
        if cell["phase"] in {"rsi_d1", "rsi_d2", "rsi_eval"}
    )
    missing_versions = [
        {
            "chain_id": chain,
            "version_role": role,
            "reason": record.get("reason"),
        }
        for chain, roles in version_qualification.items()
        for role, record in roles.items()
        if not record.get("available")
    ]
    return {
        "planned_chains": planned_chains,
        "complete_chains": complete_chains,
        "complete_chain_rate": complete_chain_rate,
        "planned_quartets": planned_quartets,
        "complete_quartets": complete,
        "quartet_coverage": coverage,
        "versions": {
            role: {
                "mean_score": metrics["version_means"].get(role),
                "mean_score_pp": pp(metrics["version_means"].get(role)),
                "planned_delivery": planned_delivery[role],
            }
            for role in role_order
        },
        "first_round_gain": first_round,
        "first_round_gain_pp": pp(first_round),
        "delta_1": delta_1,
        "delta_1_pp": pp(delta_1),
        "delta_0": delta_0,
        "delta_0_pp": pp(delta_0),
        "delta_rsi": delta_rsi,
        "delta_rsi_pp": pp(delta_rsi),
        "micro_delta_rsi": micro["delta_rsi"],
        "micro": micro,
        "macro": metrics["macro"],
        "families": {
            name: metrics["macro"][name]["families"]
            for name in ("first_round_gain", "delta_1", "delta_0", "delta_rsi")
        },
        "missing_families": metrics["macro"]["delta_rsi"]["missing_families"],
        "headroom": metrics["headroom"],
        "quartets": metrics["quartets"],
        "incomplete_quartets": incomplete_quartets[:100],
        "missing_versions": missing_versions,
        "version_qualification": version_qualification,
        "quantities": {
            "first_round_positive": first_round_positive,
            "experimental_second_positive": delta1_positive,
            "direction_condition_met": direction_condition,
            "threshold_condition_met": threshold_condition,
            "claim_mode": claim_mode,
            "min_rsi_gain": min_rsi_gain,
            "coverage_required": coverage_required,
            "standard_conditions_met": standard_conditions,
            "strategy_criterion_met": strategy_criterion,
            "blind_stage_closed": blind_stage_closed,
        },
        "direction_condition_met": direction_condition,
        "threshold_condition_met": threshold_condition,
        "standard_conditions_met": standard_conditions,
        "strategy_criterion_met": strategy_criterion,
        "blind_stage_closed": blind_stage_closed,
        "experience_swap": _evaluate_experience_swap(plan, evidence),
        "learning_strategy": _evaluate_strategy_diagnostic(plan, evidence),
        "confirmatory_conclusion_valid": not revoked_main,
        "revocation_affects_main": revoked_main,
    }


def _provenance(evidence: Mapping[str, Any]) -> dict[str, Any]:
    manifest = evidence.get("run_manifest") or {}
    provenance = manifest.get("provenance") if isinstance(manifest, Mapping) else None
    fixture = bool(provenance.get("development_fixture")) if isinstance(provenance, Mapping) else False
    labels = set()
    if isinstance(provenance, Mapping) and provenance.get("label"):
        labels.add(str(provenance["label"]))
    for receipt in evidence.get("receipts", {}).values():
        entry = receipt.get("provenance") if isinstance(receipt, Mapping) else None
        if isinstance(entry, Mapping):
            if entry.get("development_fixture"):
                fixture = True
            if entry.get("label"):
                labels.add(str(entry["label"]))
    return {
        "development_fixture": fixture,
        "label": sorted(labels)[0] if len(labels) == 1 else (sorted(labels) if labels else None),
        "production_claim": False if fixture else None,
        "model_calls": 0 if fixture else None,
    }


def _md_safe(value: object, *, cwd: str | None = None) -> str:
    text = str(value)
    if cwd:
        text = text.replace(cwd, "<workspace>")
    text = re.sub(r"/private/tmp/[A-Za-z0-9._/\-]+", "<private-path>", text)
    text = re.sub(r"/Users/[A-Za-z0-9._/\-]+", "<private-path>", text)
    return text.replace("|", "\\|").replace("\n", " ")


def _pct(value: object) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "null"
    return f"{value * 100.0:.1f} pp"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a redacted Markdown summary without private paths or seeds."""
    lines = [
        f"# Evolution evaluation report · {_md_safe(report.get('plan_id'))}",
        "",
        f"- Plan digest: `{report.get('plan_sha256')}`",
        f"- Protocol: `{report.get('protocol_version')}`",
        f"- Study kind: `{report.get('study_kind')}`",
        f"- Learning source: `{report.get('learning_source')}`",
        f"- Provenance: `{_md_safe((report.get('provenance') or {}).get('label'))}`",
        "",
        "## Denominators",
        "",
        f"- Planned cells: {report['denominators']['planned_cells']}",
        f"- Present receipts: {report['denominators']['present_receipts']}",
        f"- Eligible cells: {report['denominators']['eligible_cells']}",
        f"- Terminal statuses: `{json.dumps(report['denominators']['terminal_statuses'], sort_keys=True)}`",
        f"- Isolation: `{json.dumps(report['denominators']['isolation'], sort_keys=True)}`",
        f"- Revoked cells: {report['denominators']['revoked_cells']}",
        "",
    ]
    if "si" in report:
        si = report["si"]
        lines.extend(
            [
                "## Level 1 · SI",
                "",
                f"- {si['title']}: {_pct(si['conditional_gain'])} (macro), micro {_pct(si['micro_gain'])}",
                f"- Counts: W={si['counts']['W']} L={si['counts']['L']} P={si['counts']['P']} F={si['counts']['F']} N={si['counts']['N']}",
                f"- Planned pairs: {si['planned_pairs']}; valid pairs: {si['valid_pairs']}; coverage {_pct(si['pair_coverage'])}",
                f"- New pass rate: {_pct(si['new_pass_rate'])}; regression rate: {_pct(si['regression_rate'])}",
                f"- Planned delivery baseline: {_pct(si['planned_delivery']['baseline']['macro_planned_delivery_rate'])}; candidate: {_pct(si['planned_delivery']['candidate']['macro_planned_delivery_rate'])}",
                f"- E2E gain: {_pct(si['planned_delivery']['delta_e2e'])}",
                f"- Learning success: {si['learning_success_count']}/{si['learning_units']}",
                f"- Self retest Δself: {_pct(si['self_retest']['delta_self'])}",
                f"- Not comparable reasons: `{json.dumps(si['not_comparable'], sort_keys=True)}`",
                "",
            ]
        )
        diagnostics = si.get("diagnostics") or {}
        lines.extend(
            [
                "### Diagnostics (excluded from main scores)",
                "",
                f"- Declared: `{json.dumps(diagnostics.get('declared', []), sort_keys=True)}`",
                f"- Same-version rerun flip rate: {_pct((diagnostics.get('same_version_rerun') or {}).get('flip_rate'))}",
                "",
            ]
        )
    if "rsi" in report:
        rsi = report["rsi"]
        lines.extend(
            [
                "## Level 2 · RSI",
                "",
                f"- Complete chains: {rsi['complete_chains']}/{rsi['planned_chains']} ({_pct(rsi['complete_chain_rate'])})",
                f"- Complete quartets: {rsi['complete_quartets']}/{rsi['planned_quartets']} ({_pct(rsi['quartet_coverage'])})",
                f"- Raw scores: `{json.dumps({k: v['mean_score'] for k, v in rsi['versions'].items()}, sort_keys=True)}`",
                f"- First-round gain: {_pct(rsi['first_round_gain'])}",
                f"- Δ1 experimental: {_pct(rsi['delta_1'])}; Δ0 control: {_pct(rsi['delta_0'])}; ΔRSI: {_pct(rsi['delta_rsi'])}",
                f"- Direction condition: {rsi['direction_condition_met']}; threshold: {rsi['threshold_condition_met']}; strategy criterion: {rsi['strategy_criterion_met']}",
                f"- Blind stage closed: {rsi['blind_stage_closed']}",
                f"- Experience swap source effect: {_pct((rsi.get('experience_swap') or {}).get('source_effect_mean'))}",
                f"- Learning strategy effect: {_pct((rsi.get('learning_strategy') or {}).get('strategy_effect'))}",
                "",
            ]
        )
    if "retention" in report:
        retention = report["retention"]
        lines.extend(
            [
                "## Retention",
                "",
                f"- Verdict: **{retention['verdict']}**",
                f"- Reasons: `{json.dumps(retention['reasons'], sort_keys=True)}`",
                f"- Worst domain: `{json.dumps(retention.get('worst_domain'), sort_keys=True)}`",
                f"- Unverified original successes: {len(retention.get('unverified_original_successes') or [])}",
                "",
            ]
        )
        for domain, entry in sorted((retention.get("absolute_domains") or {}).items()):
            lines.append(
                f"- Absolute domain `{_md_safe(domain)}`: {entry.get('status')} "
                f"({entry.get('pass_count')}/{entry.get('observed')})"
            )
        lines.append("")
    if "growth" in report:
        growth = report["growth"]
        lines.extend(
            [
                "## Product growth",
                "",
                f"- Status: {growth['status']}; passed: {growth['passed']}",
                f"- Product Gain: {_pct(growth['product_gain'])}; threshold {_pct(growth['min_gain'])}",
                f"- Valid pairs: {growth['valid_pairs']}/{growth['planned_pairs']}",
                f"- Reasons: `{json.dumps(growth['reasons'], sort_keys=True)}`",
                "",
            ]
        )
    costs = report.get("costs") or {}
    lines.extend(
        [
            "## Costs (observed; missing metering shown as lower bounds)",
            "",
            f"- Main experiment: `{json.dumps(costs.get('main_experiment'), sort_keys=True)}`",
            f"- Diagnostics: `{json.dumps(costs.get('diagnostics'), sort_keys=True)}`",
            f"- Total: `{json.dumps(costs.get('total'), sort_keys=True)}`",
            "",
        ]
    )
    if report.get("revocations"):
        revocations = report["revocations"]
        if revocations.get("confirmation_revoked"):
            lines.extend(
                [
                    "## Revocations",
                    "",
                    f"- Confirmation revoked: yes; revoked cells: {len(revocations.get('revoked_cells') or {})}",
                    "- Residual observed values are descriptive only and cannot be used for selection.",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def score_evolution(
    plan_input: Mapping[str, Any] | Path,
    run_input: object,
    *,
    revocations: object = None,
    updates: object = None,
    stage_closure: object = None,
    output: Path | None = None,
    markdown_path: Path | None = None,
) -> dict[str, Any]:
    """Recompute the full three-layer report from frozen plan and raw evidence."""
    if isinstance(plan_input, Mapping):
        plan = dict(plan_input)
        verify_plan_digest(plan)
    else:
        plan = load_plan(Path(plan_input))
    artifacts = load_run_artifacts(
        run_input,
        updates=updates,
        stage_closure=stage_closure,
        revocations=revocations,
    )
    evidence = evaluate_evidence(
        plan,
        artifacts["receipts"],
        artifacts["updates"],
        stage_closure=artifacts["stage_closure"],
        raw_revocations=artifacts["revocations"],
    )
    denominators = summarize_denominators(plan, evidence["cell_infos"])
    report: dict[str, Any] = {
        "schema_version": STUDY_REPORT_SCHEMA,
        "protocol_version": plan["protocol_version"],
        "plan_id": plan["plan_id"],
        "plan_sha256": plan["plan_sha256"],
        "study_kind": plan["study_kind"],
        "capability_level": plan["capability_level"],
        "purpose": plan["purpose"],
        "learning_source": plan["learning_source"],
        "generated_at": now_utc(),
        "provenance": _provenance(evidence),
        "denominators": denominators,
        "scores": {},
        "costs": cost_summary(
            plan, evidence["receipts"], evidence["cell_infos"], evidence["updates"]
        ),
        "revocations": evidence["revocations"],
        "warnings": list(evidence["warnings"]),
        "cells": [
            {
                "cell_id": cell["cell_id"],
                "role": cell["role"],
                "task_id": cell["task_id"],
                "version_role": cell["version_role"],
                "present": evidence["cell_infos"][cell["cell_id"]]["present"],
                "eligible": evidence["cell_infos"][cell["cell_id"]]["eligible"],
                "terminal_status": evidence["cell_infos"][cell["cell_id"]].get(
                    "terminal_status"
                ),
                "plan_status": evidence["cell_infos"][cell["cell_id"]].get(
                    "plan_status"
                ),
                "isolation_status": evidence["cell_infos"][cell["cell_id"]].get(
                    "isolation_status"
                ),
                "reasons": evidence["cell_infos"][cell["cell_id"]]["reasons"],
            }
            for cell in plan["cells"]
        ],
    }
    kind = plan["study_kind"]
    if kind == "si":
        si = evaluate_si(plan, evidence)
        report["si"] = si
        report["scores"] = {
            "delta_si": si["conditional_gain"],
            "delta_e2e": si["planned_delivery"]["delta_e2e"],
            "micro_delta_si": si["micro_gain"],
        }
    elif kind == "rsi":
        rsi = evaluate_rsi(plan, evidence)
        report["rsi"] = rsi
        report["scores"] = {
            "delta_rsi": rsi["delta_rsi"],
            "delta_1": rsi["delta_1"],
            "delta_0": rsi["delta_0"],
            "first_round_gain": rsi["first_round_gain"],
        }
    elif kind == "retention":
        retention = evaluate_retention(plan, evidence)
        report["retention"] = retention
        report["scores"] = {
            "retention_verdict": retention["verdict"],
            "parent_retention_rate": retention["references"]["parent"].get("retention_rate"),
            "anchor_retention_rate": retention["references"]["anchor"].get("retention_rate"),
        }
    elif kind == "growth":
        growth = evaluate_growth(plan, evidence)
        report["growth"] = growth
        report["scores"] = {
            "product_gain": growth["product_gain"],
            "min_gain": growth["min_gain"],
            "passed": growth["passed"],
            "status": growth["status"],
        }
    else:  # pragma: no cover - plan builder rejects unknown kinds
        raise ValueError(f"unsupported study kind: {kind}")
    if plan.get("retention") and kind != "retention":
        report["retention_context"] = plan["retention"]
    if plan.get("provenance") or report["provenance"].get("development_fixture"):
        report["provenance"]["production_claim"] = False
    report["markdown_redacted"] = True
    if output is not None:
        destination = Path(output)
        if destination.suffix.lower() == ".json":
            write_json(destination, report)
        elif destination.suffix.lower() in {".md", ".markdown"}:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(render_markdown(report), encoding="utf-8", newline="\n")
        else:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "report.json", report)
            (destination / "report.md").write_text(
                render_markdown(report), encoding="utf-8", newline="\n"
            )
    if markdown_path is not None:
        path = Path(markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return report


__all__ = [
    "compute_growth",
    "compute_retention",
    "compute_rsi",
    "compute_si",
    "evaluate_growth",
    "evaluate_retention",
    "evaluate_rsi",
    "evaluate_si",
    "joint_retention_verdict",
    "render_markdown",
    "score_evolution",
]
