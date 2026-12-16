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

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from mindie_bench.evaluation.evolution_plan import load_plan, verify_plan_digest
from mindie_bench.evaluation.evolution_plan_support import interval_calibration_state
from mindie_bench.evaluation.evolution_protocol import (
    STAGE_CLOSURE_SCHEMA,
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
    result: dict[str, Any] = _compute_si_metrics(pairs, families=weights)
    return result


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
    result: dict[str, Any] = _compute_rsi_metrics(quartets, families=weights)
    return result


def compute_retention(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Alias for retention evaluation over qualified evidence."""
    return evaluate_retention(plan, evidence)


def compute_growth(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Alias for product growth evaluation over qualified evidence."""
    return evaluate_growth(plan, evidence)


_BOOTSTRAP_RESAMPLES = 1000


def _finite_number(value: object) -> bool:
    """Return whether ``value`` is a finite real number, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _plan_tasks(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the plan's task mapping when it is an object."""
    raw = plan.get("tasks") or {}
    return raw if isinstance(raw, Mapping) else {}


def _source_records_by_id(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Index normalized source records by source identifier."""
    result: dict[str, Mapping[str, Any]] = {}
    sources_raw = plan.get("sources") or []
    if not isinstance(sources_raw, Sequence):
        return result
    for record in sources_raw:
        if isinstance(record, Mapping) and isinstance(record.get("source_id"), str):
            result[str(record["source_id"])] = record
    return result


def _lineage_find(parent: dict[str, str], item: str) -> str:
    """Find the deterministic root of one lineage union-find node."""
    parent.setdefault(item, item)
    root = item
    while parent[root] != root:
        root = parent[root]
    while parent[item] != item:
        next_item = parent[item]
        parent[item] = root
        item = next_item
    return root


def _lineage_union(parent: dict[str, str], left: str, right: str) -> None:
    """Merge two lineage components with a stable root selection."""
    left_root = _lineage_find(parent, left)
    right_root = _lineage_find(parent, right)
    if left_root == right_root:
        return
    if left_root < right_root:
        parent[right_root] = left_root
    else:
        parent[left_root] = right_root


def _lineage_union_all(parent: dict[str, str], items: Sequence[str]) -> None:
    """Merge all items in one lineage group."""
    if len(items) < 2:
        return
    anchor = items[0]
    for item in items[1:]:
        _lineage_union(parent, anchor, item)


def _linked_tasks_by_source(
    tasks: Mapping[str, Any],
    task_ids: Sequence[str],
    sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Map each source record to the plan tasks bound to it."""
    linked: dict[str, list[str]] = {source_id: [] for source_id in sources}
    for task_id in task_ids:
        task = tasks.get(task_id)
        if isinstance(task, Mapping):
            source_id = task.get("source_group")
            if isinstance(source_id, str) and source_id in linked:
                linked[source_id].append(task_id)
    for source_id, record in sources.items():
        for task_id in record.get("task_ids") or []:
            if (
                isinstance(task_id, str)
                and task_id in tasks
                and task_id not in linked[source_id]
            ):
                linked[source_id].append(task_id)
    return linked


def _task_field_groups(
    tasks: Mapping[str, Any], task_ids: Sequence[str], field: str
) -> list[list[str]]:
    """Group task identifiers sharing one semantic metadata field."""
    grouped: dict[str, list[str]] = {}
    for task_id in task_ids:
        task = tasks.get(task_id)
        if not isinstance(task, Mapping):
            continue
        value = task.get(field)
        if isinstance(value, str) and value:
            grouped.setdefault(value, []).append(task_id)
    return list(grouped.values())


def _source_field_groups(
    sources: Mapping[str, Mapping[str, Any]],
    linked: Mapping[str, list[str]],
    field: str,
) -> list[list[str]]:
    """Group linked tasks sharing one source-record metadata field."""
    grouped: dict[str, list[str]] = {}
    for source_id, record in sources.items():
        value = record.get(field)
        if isinstance(value, str) and value:
            grouped.setdefault(value, []).extend(linked.get(source_id, []))
    return [sorted(set(members)) for members in grouped.values()]


def _source_related_groups(
    sources: Mapping[str, Mapping[str, Any]],
    linked: Mapping[str, list[str]],
) -> list[list[str]]:
    """Group linked tasks joined by related-asset edges."""
    groups: list[list[str]] = []
    for source_id, record in sources.items():
        for related in record.get("related_asset_ids") or []:
            if isinstance(related, str) and related in sources:
                members = linked.get(source_id, []) + linked.get(related, [])
                groups.append(sorted(set(members)))
    return groups


def _si_pair_task_groups(
    plan: Mapping[str, Any], tasks: Mapping[str, Any]
) -> list[list[str]]:
    """Group SI pair base/near/self tasks as one shared learning lineage."""
    groups: list[list[str]] = []
    for pair in plan.get("pairs") or []:
        if not isinstance(pair, Mapping):
            continue
        members = [
            str(pair[key])
            for key in ("base_task", "near_task", "self_task")
            if isinstance(pair.get(key), str) and pair.get(key) in tasks
        ]
        groups.append(list(dict.fromkeys(members)))
    return groups


def _source_lineage_roots(
    plan: Mapping[str, Any], *, kind: str
) -> dict[str, str]:
    """Group tasks that share source lineage, related assets or learning lineage."""
    tasks = _plan_tasks(plan)
    task_ids = sorted(str(item) for item in tasks)
    parent = {task_id: task_id for task_id in task_ids}
    sources = _source_records_by_id(plan)
    linked = _linked_tasks_by_source(tasks, task_ids, sources)
    groups: list[Sequence[str]] = [
        linked.get(source_id, []) for source_id in sorted(sources)
    ]
    for field in ("task_family", "content_sha256", "media_source_id"):
        groups.extend(_source_field_groups(sources, linked, field))
    groups.extend(_source_related_groups(sources, linked))
    for field in (
        "source_group",
        "source_family_id",
        "task_digest",
        "public_digest",
        "provenance_digest",
    ):
        groups.extend(_task_field_groups(tasks, task_ids, field))
    if kind == "si":
        groups.extend(_si_pair_task_groups(plan, tasks))
    for members in groups:
        _lineage_union_all(parent, members)
    return {task_id: _lineage_find(parent, task_id) for task_id in task_ids}


def _task_source_records_valid(
    tasks: Mapping[str, Any],
    task_ids: set[str],
    source_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, set[str]]:
    """Validate explicit source bindings for every involved task."""
    relevant: set[str] = set()
    for task_id in sorted(task_ids):
        task = tasks.get(task_id)
        if not isinstance(task, Mapping):
            return False, relevant
        source_id = task.get("source_group")
        if not isinstance(source_id, str) or source_id not in source_by_id:
            return False, relevant
        record = source_by_id[source_id]
        if (
            record.get("implicit") is True
            or record.get("lineage_resolved") is not True
            or not isinstance(record.get("task_family"), str)
            or not record["task_family"]
        ):
            return False, relevant
        relevant.add(source_id)
    return True, relevant


def _source_related_resolved(
    source_id: str, source_by_id: Mapping[str, Mapping[str, Any]]
) -> bool:
    """Require every related asset edge to resolve to an explicit lineage."""
    for related in source_by_id[source_id].get("related_asset_ids") or []:
        if not isinstance(related, str) or related not in source_by_id:
            return False
        related_record = source_by_id[related]
        if (
            related_record.get("implicit") is True
            or related_record.get("lineage_resolved") is not True
        ):
            return False
    return True


def _interval_independence_proven(
    plan: Mapping[str, Any], task_ids: set[str]
) -> bool:
    """Require explicit, lineage-resolved source records for every scored task."""
    source_by_id = _source_records_by_id(plan)
    if not source_by_id:
        return False
    valid, relevant = _task_source_records_valid(
        _plan_tasks(plan), task_ids, source_by_id
    )
    if not valid:
        return False
    return all(
        _source_related_resolved(source_id, source_by_id)
        for source_id in relevant
    )


def _interval_calibrated(plan: Mapping[str, Any]) -> bool:
    """Return whether the frozen plan explicitly declares a calibrated interval.

    Missing, ``null`` and empty-object declarations, non-boolean values and
    conflicting aliases never declare calibration, so the plan is uncalibrated
    (RFC 8.1). The legacy top-level ``interval_calibrated`` key is read together
    with the scoring block and must agree with it.
    """
    scoring = plan.get("scoring")
    scopes: list[Mapping[str, object]] = (
        [scoring] if isinstance(scoring, Mapping) else []
    )
    if "interval_calibrated" in plan:
        scopes.append({"interval_calibrated": plan["interval_calibrated"]})
    return interval_calibration_state(*scopes) == "calibrated"


def _row_involved_tasks(
    plan: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    kind: str,
) -> set[str]:
    """Return every task whose lineage influences the interval rows."""
    involved = {str(row.get("task_id") or "") for row in rows}
    if kind != "si":
        return involved
    pairs_by_id = {
        str(pair.get("pair_id")): pair
        for pair in plan.get("pairs") or []
        if isinstance(pair, Mapping)
    }
    for row in rows:
        pair = pairs_by_id.get(str(row.get("pair_id")))
        if not isinstance(pair, Mapping):
            continue
        for key in ("base_task", "self_task", "near_task"):
            if isinstance(pair.get(key), str):
                involved.add(str(pair[key]))
    return involved


def _group_rows_by_cluster(
    roots: Mapping[str, str], rows: Sequence[Mapping[str, Any]]
) -> dict[str, list[Mapping[str, Any]]]:
    """Attach every outcome row to its independent source-family root."""
    clustered: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        task_id = str(row.get("task_id") or "")
        clustered.setdefault(roots.get(task_id, task_id), []).append(row)
    return clustered


def _cluster_relation_flags(
    clustered: Mapping[str, Sequence[Mapping[str, Any]]], kind: str
) -> tuple[bool, bool]:
    """Detect shared lineage and cross-family correlation inside clusters."""
    shared_lineage = False
    cross_family = False
    for members in clustered.values():
        units: set[str] = set()
        families: set[str] = set()
        for row in members:
            task_id = str(row.get("task_id") or "")
            if kind == "si" and row.get("pair_id") is not None:
                units.add(f"pair:{row['pair_id']}")
            else:
                units.add(f"task:{task_id}")
            if row.get("family") is not None:
                families.add(str(row["family"]))
        shared_lineage = shared_lineage or len(units) > 1
        cross_family = cross_family or len(families) > 1
    return shared_lineage, cross_family


def _valid_cluster_rows(
    clustered: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, list[Mapping[str, Any]]]:
    """Keep only rows with a family and finite numeric value."""
    result: dict[str, list[Mapping[str, Any]]] = {}
    for root, members in clustered.items():
        valid = [
            row
            for row in members
            if row.get("family") is not None and _finite_number(row.get("value"))
        ]
        if valid:
            result[root] = valid
    return result


def _interval_inputs_usable(
    rows: Sequence[Mapping[str, Any]],
    observed: object,
    missing_families: Sequence[str],
    valid_cluster_rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> bool:
    """Check that observed and resample inputs exist for interval estimation."""
    return bool(
        rows
        and observed is not None
        and _finite_number(observed)
        and not missing_families
        and valid_cluster_rows
    )


def _replicate_macro(
    replicate_rows: Sequence[Mapping[str, Any]]
) -> float | None:
    """Recompute hierarchical macro mean for one bootstrap replicate."""
    present_families = sorted({str(row["family"]) for row in replicate_rows})
    family_means: list[float] = []
    for family in present_families:
        family_rows = [
            row for row in replicate_rows if str(row["family"]) == family
        ]
        value = hierarchy_mean(family_rows, {family: 1.0}).get("value")
        if _finite_number(value):
            family_means.append(float(cast(int | float, value)))
    if not family_means:
        return None
    return sum(family_means) / len(family_means)


def _bootstrap_cluster_replicates(
    cluster_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    seed_material: str,
) -> list[float]:
    """Draw deterministic source-family cluster bootstrap macro replicates."""
    keys = sorted(cluster_rows)
    if not keys:
        return []
    state = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
    replicates: list[float] = []
    for _ in range(_BOOTSTRAP_RESAMPLES):
        replicate_rows: list[dict[str, Any]] = []
        for draw_index in range(len(keys)):
            state = (state * 6364136223846793005 + 1442695040888963407) & (
                (1 << 64) - 1
            )
            key = keys[(state >> 16) % len(keys)]
            for row in cluster_rows[key]:
                replicate_rows.append(
                    {
                        "family": str(row["family"]),
                        "task_id": f"{row.get('task_id')}#{draw_index}",
                        "chain_id": str(row.get("chain_id") or "default"),
                        "repetition": row.get("repetition"),
                        "value": float(cast(int | float, row["value"])),
                    }
                )
        value = _replicate_macro(replicate_rows)
        if value is not None:
            replicates.append(value)
    return replicates


def _sorted_quantile(values: Sequence[float], q: float) -> float:
    """Interpolate one quantile from sorted bootstrap values."""
    position = q * (len(values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(values) - 1)
    fraction = position - lower_index
    return values[lower_index] * (1.0 - fraction) + values[upper_index] * fraction


def _cluster_interval(
    plan: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    kind: str,
    observed: object,
    confidence: float,
    seed_material: str,
    half_range: float,
    missing_families: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute a deterministic source-family cluster bootstrap interval."""
    level = max(1e-6, min(1.0 - 1e-6, float(confidence)))
    roots = _source_lineage_roots(plan, kind=kind)
    involved_tasks = _row_involved_tasks(plan, rows, kind)
    clustered = _group_rows_by_cluster(roots, rows)
    shared_lineage, cross_family = _cluster_relation_flags(clustered, kind)
    independence_proven = _interval_independence_proven(plan, involved_tasks)
    calibrated = _interval_calibrated(plan)
    cluster_count = len(clustered)
    base: dict[str, Any] = {
        "lower": None,
        "upper": None,
        "confidence": level,
        "observed": observed,
        "observed_value": observed,
        "value_range": float(half_range),
        "clusters": cluster_count,
        "independent_family_count": cluster_count,
        "resamples": 0,
        "insufficient_independent_families": cluster_count < 2,
        "shared_lineage": shared_lineage,
        "cross_family_correlated": cross_family,
        "independence_proven": independence_proven,
        "calibrated": calibrated,
        "descriptive_only": True,
        "inference_eligible": False,
        "weighting": "task_equal_within_chain_chain_equal_within_family_family_equal_macro",
    }
    valid_cluster_rows = _valid_cluster_rows(clustered)
    if not _interval_inputs_usable(rows, observed, missing_families, valid_cluster_rows):
        base["method"] = (
            "unavailable_missing_family"
            if missing_families
            else "unavailable_no_observations"
        )
        return base
    if cluster_count < 2:
        base["method"] = "observed_only_insufficient_independent_families"
        return base
    replicates = _bootstrap_cluster_replicates(
        valid_cluster_rows, seed_material=seed_material
    )
    if not replicates:
        base["method"] = "unavailable_no_observations"
        return base
    replicates.sort()
    alpha = (1.0 - level) / 2.0
    descriptive_only = (
        shared_lineage
        or cross_family
        or not independence_proven
        or not calibrated
    )
    base.update(
        {
            "lower": _sorted_quantile(replicates, alpha),
            "upper": _sorted_quantile(replicates, 1.0 - alpha),
            "method": "family_cluster_bootstrap",
            "resamples": _BOOTSTRAP_RESAMPLES,
            "descriptive_only": descriptive_only,
            "inference_eligible": not descriptive_only,
            "interval_scope": "descriptive" if descriptive_only else "inferential",
        }
    )
    return base


def _si_intervals(
    plan: Mapping[str, Any],
    si_metrics: Mapping[str, Any],
    pair_rows: Sequence[Mapping[str, Any]],
    delta_e2e: float | None,
    delivery_rows: Sequence[Mapping[str, Any]],
    confidence: float,
    si_missing_families: Sequence[str] = (),
    e2e_missing_families: Sequence[str] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    delta_si_interval = _cluster_interval(
        plan,
        pair_rows,
        kind="si",
        observed=si_metrics["macro_gain"],
        confidence=confidence,
        seed_material=f"{plan['plan_sha256']}:si:delta_si",
        half_range=1.0,
        missing_families=si_missing_families,
    )
    delta_e2e_interval = _cluster_interval(
        plan,
        delivery_rows,
        kind="si",
        observed=delta_e2e,
        confidence=confidence,
        seed_material=f"{plan['plan_sha256']}:si:delta_e2e",
        half_range=1.0,
        missing_families=e2e_missing_families,
    )
    return delta_si_interval, delta_e2e_interval


def _rsi_intervals(
    plan: Mapping[str, Any],
    metrics: Mapping[str, Any],
    confidence: float,
) -> dict[str, dict[str, Any]]:
    half_ranges = {
        "first_round_gain": 1.0,
        "delta_1": 1.0,
        "delta_0": 1.0,
        "delta_rsi": 2.0,
    }
    quartets = metrics.get("quartets") or []
    intervals: dict[str, dict[str, Any]] = {}
    for name, half_range in half_ranges.items():
        rows = [
            {
                "family": row["family"],
                "task_id": row["task_id"],
                "chain_id": row["chain_id"],
                "repetition": row["repetition"],
                "value": row[name],
            }
            for row in quartets
            if isinstance(row, Mapping)
        ]
        intervals[name] = _cluster_interval(
            plan,
            rows,
            kind="rsi",
            observed=metrics.get(name),
            confidence=confidence,
            seed_material=f"{plan['plan_sha256']}:rsi:{name}",
            half_range=half_range,
            missing_families=tuple(
                metrics.get("macro", {}).get(name, {}).get("missing_families") or []
            ),
        )
    return intervals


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


def _delivered_value(info: Mapping[str, Any] | None) -> float:
    """Return one planned delivery indicator without treating missing as pass."""
    if info and info.get("eligible") and info.get("business_pass") is True:
        return 1.0
    return 0.0


def _si_delivery_row(
    plan: Mapping[str, Any],
    evidence: Mapping[str, Any],
    pair: Mapping[str, Any],
    chain: str,
    rep: int,
    b0_id: str | None,
    b1_id: str | None,
) -> tuple[Any, str, dict[str, Any]]:
    """Build the planned-delivery diff row and near-cell family identity."""
    near_task = str(pair["near_task"])
    near_cell = next(
        (cell for cell in plan["cells"] if cell["cell_id"] == b1_id),
        None,
    )
    family = (
        _family_for_cell(plan, near_cell)
        if near_cell is not None
        else pair.get("family")
    )
    cell_infos = evidence["cell_infos"]
    b0_info = cell_infos.get(str(b0_id)) if b0_id is not None else None
    b1_info = cell_infos.get(str(b1_id)) if b1_id is not None else None
    row = {
        "family": family,
        "task_id": near_task,
        "chain_id": chain,
        "repetition": rep,
        "value": _delivered_value(b0_info) * -1.0 + _delivered_value(b1_info),
        "pair_id": pair["pair_id"],
    }
    return family, near_task, row


def evaluate_si(plan: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    index = _cell_index(plan)
    families = (plan.get("scoring") or {}).get("families") or {}
    pairs_plan = plan.get("pairs") or []
    chains = plan.get("chains") or []
    eval_repetitions = int(plan.get("eval_repetitions") or 1)
    replanned = len(pairs_plan) * len(chains) * eval_repetitions
    valid_pairs: list[dict[str, Any]] = []
    si_rows: list[dict[str, Any]] = []
    delivery_rows: list[dict[str, Any]] = []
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
                and evidence.get("update_eligibility", {}).get(update_id) is True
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
                family, near_task, delivery_row = _si_delivery_row(
                    plan,
                    evidence,
                    pair,
                    chain,
                    rep,
                    b0_id,
                    b1_id,
                )
                delivery_rows.append(delivery_row)
                pair_record = {"pair_id": pair_id, "chain_id": chain, "repetition": rep}
                if b0["eligible"] and b1["eligible"]:
                    label = outcome_label(b0["business_pass"], b1["business_pass"])
                    diff = float(int(b1["business_pass"]) - int(b0["business_pass"]))
                    record = {
                        "family": family,
                        "task_id": near_task,
                        "chain_id": chain,
                        "repetition": rep,
                        "baseline_pass": b0["business_pass"],
                        "candidate_pass": b1["business_pass"],
                        "diff": diff,
                        "pair_id": pair_id,
                    }
                    valid_pairs.append(record)
                    si_rows.append(
                        {
                            "family": family,
                            "task_id": near_task,
                            "chain_id": chain,
                            "repetition": rep,
                            "value": diff,
                            "pair_id": pair_id,
                        }
                    )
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
                    diag_cell = next(
                        cell for cell in plan["cells"] if cell["cell_id"] == diag_id
                    )
                    reference = b1 if source_kind == "auto" else _cell_outcome(
                        evidence,
                        index.get((chain, pair_id, "diag_direct_auto", rep)),
                    )
                    if reference["eligible"] and diag_outcome["eligible"]:
                        bucket.append(
                            {
                                "family": _family_for_cell(plan, diag_cell),
                                "task_id": pair["near_task"],
                                "pair_id": pair_id,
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
    thresholds = (plan.get("scoring") or {}).get("thresholds") or {}
    min_si_gain = float(thresholds.get("min_si_gain", 0.0))
    min_e2e_gain = float(thresholds.get("min_e2e_gain", 0.0))
    min_rsi_gain = float(thresholds.get("min_rsi_gain", 0.0))
    min_strategy_gain = float(thresholds.get("min_strategy_gain", 0.0))
    non_inferiority_raw = thresholds.get("non_inferiority")
    non_inferiority = (
        float(non_inferiority_raw) if non_inferiority_raw is not None else None
    )
    confidence = float(thresholds.get("confidence", 0.95))
    coverage_required = float(thresholds.get("coverage_required", 1.0))
    conditional_gain = si_metrics["macro_gain"]
    delta_si_interval, delta_e2e_interval = _si_intervals(
        plan,
        si_metrics,
        si_rows,
        delta_e2e,
        delivery_rows,
        confidence,
        si_metrics.get("missing_families") or (),
        sorted(
            set(baseline_delivery.get("missing_families") or [])
            | set(candidate_delivery.get("missing_families") or [])
        ),
    )
    lower_si = delta_si_interval.get("lower")
    lower_e2e = delta_e2e_interval.get("lower")
    threshold_condition = (
        bool(delta_si_interval.get("inference_eligible"))
        and lower_si is not None
        and float(lower_si) > min_si_gain
    )
    pair_coverage = ratio(int(counts["N"]), replanned)
    coverage_condition = pair_coverage is not None and pair_coverage >= coverage_required
    e2e_threshold_condition = (
        bool(delta_e2e_interval.get("inference_eligible"))
        and lower_e2e is not None
        and float(lower_e2e) > min_e2e_gain
    )
    non_inferiority_condition = None
    if non_inferiority is not None:
        non_inferiority_condition = (
            bool(delta_e2e_interval.get("inference_eligible"))
            and lower_e2e is not None
            and float(lower_e2e) >= -non_inferiority
        )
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
    conditions_met = bool(
        threshold_condition
        and e2e_threshold_condition
        and coverage_condition
        and non_inferiority_condition is not False
    )
    confirmatory_integrity = bool(
        not revoked_confirmation
        and evidence.get("formal_evidence")
        and evidence.get("evidence_complete")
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
        "pair_coverage": pair_coverage,
        "threshold_condition_met": threshold_condition,
        "conditional_gain_threshold_met": threshold_condition,
        "e2e_threshold_condition_met": e2e_threshold_condition,
        "coverage_condition_met": coverage_condition,
        "non_inferiority_condition_met": non_inferiority_condition,
        "min_si_gain": min_si_gain,
        "min_e2e_gain": min_e2e_gain,
        "min_rsi_gain": min_rsi_gain,
        "min_strategy_gain": min_strategy_gain,
        "non_inferiority": non_inferiority,
        "confidence": confidence,
        "coverage_required": coverage_required,
        "confidence_intervals": {
            "delta_si": delta_si_interval,
            "delta_e2e": delta_e2e_interval,
        },
        "delta_si_interval": delta_si_interval,
        "delta_e2e_interval": delta_e2e_interval,
        "point_threshold_met": (
            conditional_gain is not None and conditional_gain > min_si_gain
        ),
        "conditions_met": conditions_met,
        "effect_conclusion_valid": conditions_met,
        "capability_improvement_supported": bool(
            conditions_met and confirmatory_integrity
        ),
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
        "confirmatory_conclusion_valid": confirmatory_integrity,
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
    invalid_updates = evidence.get("invalid_updates") or {}
    update_eligibility = evidence.get("update_eligibility") or {}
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
            elif update_id in invalid_updates:
                reason = "update_rejected:" + ",".join(invalid_updates[update_id])
            elif stored is None:
                reason = "update_missing"
            elif stored.get("status") != "updated":
                reason = f"update_{stored.get('status')}:{stored.get('reason')}"
            elif stored.get("source") != plan["learning_source"]:
                reason = f"update_source_mismatch:{stored.get('source')}"
            elif not stored.get("child_manifest_digest"):
                reason = "update_missing_child_manifest"
            elif not update_eligibility.get(str(update_id), False):
                reason = "update_learning_cell_not_passed"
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
    min_strategy_gain = float(thresholds.get("min_strategy_gain", 0.0))
    coverage_required = float(thresholds.get("coverage_required", 1.0))
    non_inferiority_raw = thresholds.get("non_inferiority")
    non_inferiority = (
        float(non_inferiority_raw) if non_inferiority_raw is not None else None
    )
    confidence = float(thresholds.get("confidence", 0.95))
    delta_rsi = metrics["delta_rsi"]
    delta_1 = metrics["delta_1"]
    delta_0 = metrics["delta_0"]
    first_round = metrics["first_round_gain"]
    micro = metrics["micro"]
    rsi_intervals = _rsi_intervals(plan, metrics, confidence)
    lower_rsi = rsi_intervals["delta_rsi"].get("lower")
    lower_first_round = rsi_intervals["first_round_gain"].get("lower")
    rsi_inference_eligible = bool(
        rsi_intervals["delta_rsi"].get("inference_eligible")
    )
    first_round_inference_eligible = bool(
        rsi_intervals["first_round_gain"].get("inference_eligible")
    )
    first_round_positive = first_round is not None and first_round > 0
    delta1_positive = delta_1 is not None and delta_1 > 0
    direction_condition = first_round_positive and delta1_positive
    threshold_condition = (
        rsi_inference_eligible
        and lower_rsi is not None
        and float(lower_rsi) > min_rsi_gain
    )
    strategy_threshold = max(min_rsi_gain, min_strategy_gain)
    strategy_gain_condition = (
        rsi_inference_eligible
        and lower_rsi is not None
        and float(lower_rsi) > strategy_threshold
    )
    non_inferiority_condition = None
    if non_inferiority is not None:
        non_inferiority_condition = (
            first_round_inference_eligible
            and lower_first_round is not None
            and float(lower_first_round) >= -non_inferiority
        )
    coverage = ratio(complete, planned_quartets)
    claim_mode = str(thresholds.get("claim_mode") or "standard")
    complete_chain_ok = complete_chains == planned_chains and planned_chains > 0
    if claim_mode in {"strategy", "learning_strategy", "strategy_delayed"}:
        strategy_criterion = bool(
            delta_1 is not None
            and delta_1 > 0
            and strategy_gain_condition
            and (coverage is not None and coverage >= coverage_required)
            and complete_chain_ok
            and non_inferiority_condition is not False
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
    capability_supported = bool(
        strategy_criterion
        if claim_mode in {"strategy", "learning_strategy", "strategy_delayed"}
        else standard_conditions
    )
    closure = evidence.get("stage_closure")
    closure_valid = bool(
        isinstance(closure, Mapping)
        and closure.get("schema_version") == STAGE_CLOSURE_SCHEMA
        and closure.get("plan_sha256") == plan["plan_sha256"]
        and closure.get("all_learning_settled") is True
    )
    blind_stage_closed = closure_valid
    revoked_main = any(
        cell["cell_id"] in evidence["revocations"]["revoked_cells"]
        for cell in plan["cells"]
        if cell["phase"] in {"rsi_d1", "rsi_d2", "rsi_eval"}
    )
    confirmatory_integrity = bool(
        not revoked_main
        and evidence.get("formal_evidence")
        and evidence.get("evidence_complete")
        and blind_stage_closed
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
        "confidence_intervals": rsi_intervals,
        "delta_rsi_interval": rsi_intervals["delta_rsi"],
        "first_round_gain_interval": rsi_intervals["first_round_gain"],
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
            "strategy_gain_condition_met": strategy_gain_condition,
            "non_inferiority_condition_met": non_inferiority_condition,
            "claim_mode": claim_mode,
            "min_rsi_gain": min_rsi_gain,
            "min_strategy_gain": min_strategy_gain,
            "strategy_threshold": strategy_threshold,
            "non_inferiority": non_inferiority,
            "confidence": confidence,
            "delta_rsi_lower_bound": lower_rsi,
            "first_round_lower_bound": lower_first_round,
            "coverage_required": coverage_required,
            "standard_conditions_met": standard_conditions,
            "strategy_criterion_met": strategy_criterion,
            "blind_stage_closed": blind_stage_closed,
            "rsi_inference_eligible": rsi_inference_eligible,
            "first_round_inference_eligible": first_round_inference_eligible,
        },
        "direction_condition_met": direction_condition,
        "threshold_condition_met": threshold_condition,
        "strategy_gain_condition_met": strategy_gain_condition,
        "non_inferiority_condition_met": non_inferiority_condition,
        "standard_conditions_met": standard_conditions,
        "strategy_criterion_met": strategy_criterion,
        "effect_conclusion_valid": capability_supported,
        "capability_improvement_supported": bool(
            capability_supported and confirmatory_integrity
        ),
        "blind_stage_closed": blind_stage_closed,
        "experience_swap": _evaluate_experience_swap(plan, evidence),
        "learning_strategy": _evaluate_strategy_diagnostic(plan, evidence),
        "confirmatory_conclusion_valid": confirmatory_integrity,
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
        "formal_evidence": bool(evidence.get("formal_evidence")),
        "evidence_complete": bool(evidence.get("evidence_complete")),
        "development_only": bool(fixture)
        or any(
            isinstance(receipt.get("isolation"), Mapping)
            and receipt["isolation"].get("development_only") is True
            for receipt in evidence.get("receipts", {}).values()
        ),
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
                f"- ΔSI interval: observed {_pct(si['delta_si_interval'].get('observed'))}; lower {_pct(si['delta_si_interval'].get('lower'))}; upper {_pct(si['delta_si_interval'].get('upper'))}; scope {_md_safe(si['delta_si_interval'].get('interval_scope') or 'unavailable')}",
                f"- ΔE2E interval: observed {_pct(si['delta_e2e_interval'].get('observed'))}; lower {_pct(si['delta_e2e_interval'].get('lower'))}; upper {_pct(si['delta_e2e_interval'].get('upper'))}; scope {_md_safe(si['delta_e2e_interval'].get('interval_scope') or 'unavailable')}",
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
                f"- ΔRSI interval: observed {_pct(rsi['delta_rsi_interval'].get('observed'))}; lower {_pct(rsi['delta_rsi_interval'].get('lower'))}; upper {_pct(rsi['delta_rsi_interval'].get('upper'))}; scope {_md_safe(rsi['delta_rsi_interval'].get('interval_scope') or 'unavailable')}",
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
    learning_source = plan.get("learning_source")
    if learning_source not in {"controlled_injection", "agent_native", "human"}:
        raise ValueError(f"unsupported learning_source: {learning_source!r}")
    rsi_block = plan.get("rsi")
    if isinstance(rsi_block, Mapping) and rsi_block.get("learning_source") not in {
        None,
        learning_source,
    }:
        raise ValueError("RSI learning_source conflicts with top-level learning_source")
    for update_spec in plan.get("updates") or []:
        if update_spec.get("source") not in {None, learning_source}:
            raise ValueError(
                f"update {update_spec.get('update_id')} source conflicts with plan learning_source"
            )
        child_version = (plan.get("versions") or {}).get(update_spec.get("child_role"))
        if not isinstance(child_version, Mapping) or not child_version.get("generated"):
            raise ValueError(
                f"update {update_spec.get('update_id')} child version must be generated"
            )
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
    formal_conclusion_valid = (
        bool(report["provenance"].get("formal_evidence"))
        and bool(report["provenance"].get("evidence_complete"))
        and not bool(report["revocations"].get("confirmation_revoked"))
    )
    if kind == "rsi":
        formal_conclusion_valid = formal_conclusion_valid and bool(
            report["rsi"].get("blind_stage_closed")
        )
    report["formal_conclusion_valid"] = formal_conclusion_valid
    if kind == "si":
        effect_valid = bool(report["si"].get("effect_conclusion_valid"))
        report["effect_conclusion_valid"] = effect_valid
        report["capability_improvement_supported"] = bool(
            formal_conclusion_valid and effect_valid
        )
    elif kind == "rsi":
        effect_valid = bool(report["rsi"].get("effect_conclusion_valid"))
        report["effect_conclusion_valid"] = effect_valid
        report["capability_improvement_supported"] = bool(
            formal_conclusion_valid and effect_valid
        )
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
