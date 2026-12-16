"""Freeze three-layer evolution plans with provenance, exposure and score rules.

[Role] Validate SI, RSI, retention and growth study declarations; enumerate
every planned session and update; bind deterministic plan identities.
[Invariants] Plans are immutable JSON documents; absolute paths and timestamps
are excluded from the semantic digest; cross-purpose sources fail closed;
source exposure, weights and dependencies are checked before any dispatch.
[Timeouts & Locks] Bounded local reads only; no model, solver or hardware
execution and no claim to own the exposure ledger lock beyond validation.
[Side-Effect Policy] Writes only an explicitly requested new plan file or
directory, refusing overwrite.
"""

from __future__ import annotations

import math
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_bench.evaluation.evolution_exposure import (
    ExposureConflictError,
    ExposureLimitError,
    validate_exposure,
)
from mindie_bench.evaluation.evolution_plan_support import (
    PlanValidationError,
    _normalize_chain_ids,
    _positive_number,
    assign_input_commitments,
    audit_sources,
    canonical_purpose,
    diagnostic_enabled,
    get_alias,
    normalize_base_knowledge,
    normalize_diagnostics,
    normalize_scoring,
    normalize_tasks,
    normalize_versions,
    safe_task_id,
)
from mindie_bench.evaluation.evolution_protocol import (
    ISOLATION_SCHEMA,
    PLAN_SCHEMA,
    PROTOCOL_VERSION,
    CellBinding,
    EvolutionPlan,
    EvolutionReceipt,
    PlannedCell,
    ResearchSnapshot,
    StudyReport,
    TaskBinding,
    UpdateReceipt,
    canonical_digest,
    ensure_private_directory,
    is_digest,
    load_document,
    now_utc,
    safe_identifier,
)
from mindie_bench.io import read_json, write_json

_VOLATILE_PLAN_KEYS = frozenset({"plan_sha256", "plan_digest", "created_at", "runtime"})
_LEARNING_SOURCES = {"controlled_injection", "agent_native", "human"}


def _safe_cell_id(*parts: object) -> str:
    text = "__".join(str(part) for part in parts)
    cleaned = "".join(ch if ch.isalnum() or ch in "_.-" else "-" for ch in text)
    cleaned = cleaned.strip("-")
    if not cleaned or len(cleaned) > 160:
        raise PlanValidationError(f"cannot build a safe cell identifier from {parts!r}")
    return cleaned


def _add_task_ref(
    raw_tasks: dict[str, dict[str, Any]], ref: object, *, field_name: str
) -> str:
    if isinstance(ref, str):
        task_id = safe_task_id(ref)
        raw_tasks.setdefault(task_id, {})
        return task_id
    if isinstance(ref, Mapping):
        task_id_raw = get_alias(ref, ("task_id", "id", "task", "name"))
        if type(task_id_raw) is not str:
            raise PlanValidationError(f"{field_name} reference needs a task identifier")
        task_id = safe_task_id(task_id_raw)
        spec = dict(ref)
        spec["task_id"] = task_id
        existing = raw_tasks.setdefault(task_id, {})
        for key, value in spec.items():
            if key in existing and existing[key] != value:
                if key in {"family", "scoring_family"} and existing[key] is None:
                    existing[key] = value
                else:
                    raise PlanValidationError(
                        f"conflicting definitions for task {task_id}: {key}"
                    )
            else:
                existing[key] = value
        return task_id
    raise PlanValidationError(f"{field_name} reference must be a task id or object")


def _add_explicit_tasks(
    raw_tasks: dict[str, dict[str, Any]], value: object
) -> None:
    if value is None:
        return
    if isinstance(value, Mapping):
        for key, spec in value.items():
            task_id = safe_task_id(key)
            if not isinstance(spec, Mapping):
                raise PlanValidationError(f"task {task_id} definition must be an object")
            row = dict(spec)
            row.setdefault("task_id", task_id)
            if row["task_id"] != task_id:
                raise PlanValidationError(f"task key and task_id differ: {task_id}")
            raw_tasks[task_id] = row
        return
    if isinstance(value, list):
        for spec in value:
            if not isinstance(spec, Mapping):
                raise PlanValidationError("task entries must be objects")
            task_id = get_alias(spec, ("task_id", "id", "name"))
            if type(task_id) is not str:
                raise PlanValidationError("task entry needs a task_id")
            task_id = safe_task_id(task_id)
            row = dict(spec)
            if task_id in raw_tasks:
                raise PlanValidationError(f"duplicate task definition: {task_id}")
            raw_tasks[task_id] = row
        return
    raise PlanValidationError("tasks must be an object or list")


def _diag_raw_tasks(diag_raw: object) -> list[str]:
    if not isinstance(diag_raw, Mapping):
        return []
    result: list[str] = []
    for aliases, fallback_keys in (
        (("experience_swap", "swap"), ("diagnostic_tasks", "swap_tasks")),
        (("learning_strategy", "strategy"), ("strategy_tasks", "diagnostic_tasks")),
    ):
        if not any(key in diag_raw and diag_raw[key] is not None for key in aliases):
            continue
        raw = get_alias(diag_raw, aliases)
        if not diagnostic_enabled(raw):
            continue
        config = raw if isinstance(raw, Mapping) else {}
        tasks = get_alias(
            config,
            ("tasks", "task_ids", "diagnostic_tasks"),
            get_alias(diag_raw, fallback_keys, []),
        )
        if isinstance(tasks, list):
            result.extend(str(item) for item in tasks if isinstance(item, str))
    return list(dict.fromkeys(result))


def _normalize_si_pairs(
    config: Mapping[str, Any], raw_tasks: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    raw_pairs = config.get("pairs")
    if raw_pairs is None:
        base = get_alias(config, ("base_task", "seed_task", "base"))
        near = get_alias(config, ("near_dev", "near_task", "eval_task", "near"))
        if base is None and near is None:
            raise PlanValidationError("SI plan requires [[pairs]] with base and near_dev")
        raw_pairs = [
            {
                "pair_id": "pair-01",
                "base": base,
                "near_dev": near,
                "family": get_alias(config, ("family", "scoring_family")),
            }
        ]
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise PlanValidationError("pairs must be a nonempty list")
    pairs: list[dict[str, Any]] = []
    groups: dict[str, str] = {}
    seen_pairs: set[str] = set()
    seen_near_tasks: set[str] = set()
    for index, raw in enumerate(raw_pairs):
        if not isinstance(raw, Mapping):
            raise PlanValidationError("pair entries must be objects")
        pair_id_raw = get_alias(raw, ("pair_id", "id", "name"), f"pair-{index + 1:02d}")
        pair_id = safe_identifier(str(pair_id_raw), "pair_id")
        if pair_id in seen_pairs:
            raise PlanValidationError(f"duplicate pair identifier: {pair_id}")
        seen_pairs.add(pair_id)
        base_raw = get_alias(raw, ("base", "seed_task", "learning_task", "A"))
        near_raw = get_alias(raw, ("near_dev", "near_task", "eval_task", "B", "validation"))
        if base_raw is None or near_raw is None:
            raise PlanValidationError(f"pair {pair_id} requires base and near_dev tasks")
        base_id = _add_task_ref(raw_tasks, base_raw, field_name="pair.base")
        near_id = _add_task_ref(raw_tasks, near_raw, field_name="pair.near_dev")
        self_raw = get_alias(raw, ("self_task", "retest_task", "self"), base_raw)
        self_id = _add_task_ref(raw_tasks, self_raw, field_name="pair.self_task")
        if near_id in seen_near_tasks:
            raise PlanValidationError(
                f"duplicate scoring pair near_dev task: {near_id}"
            )
        seen_near_tasks.add(near_id)
        if near_id in {base_id, self_id}:
            raise PlanValidationError(
                f"pair {pair_id} cannot use the same task for learning and migration"
            )
        for task_id in {base_id, self_id}:
            if task_id in groups and groups[task_id] != "learn":
                raise PlanValidationError(f"task {task_id} crosses evaluation purposes")
            groups[task_id] = "learn"
        if near_id in groups and groups[near_id] != "migration":
            raise PlanValidationError(f"task {near_id} crosses evaluation purposes")
        groups[near_id] = "migration"
        family = get_alias(raw, ("family", "scoring_family"))
        pairs.append(
            {
                "pair_id": pair_id,
                "base_task": base_id,
                "near_task": near_id,
                "self_task": self_id,
                "family": str(family) if family is not None else None,
                "mechanism": raw.get("mechanism"),
                "candidate_version": raw.get("candidate_version"),
                "source_group": raw.get("source_group") or raw.get("source_id"),
            }
        )
    return pairs, groups


def _task_sessions(value: object, name: str) -> int:
    if value is None:
        return 1
    if type(value) is not int or value < 1:
        raise PlanValidationError(f"{name} sessions must be a positive integer")
    if value != 1:
        raise PlanValidationError(
            f"{name} currently supports one learning session per branch/round"
        )
    return value


def _normalize_rsi(
    config: Mapping[str, Any],
    raw_tasks: dict[str, dict[str, Any]],
    default_repetitions: int,
    learning_source: str,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    block = config.get("rsi") or config.get("level2")
    if not isinstance(block, Mapping):
        raise PlanValidationError("RSI plan requires an rsi object")
    d1_raw = get_alias(block, ("d1", "D1", "learn_d1", "round1"))
    d2_raw = get_alias(block, ("d2", "D2", "learn_d2", "round2"))
    eval_raw = get_alias(
        block, ("eval_tasks", "T_eval", "t_eval", "final_tasks", "eval")
    )
    if d1_raw is None or d2_raw is None or eval_raw is None:
        raise PlanValidationError("RSI plan requires d1, d2 and eval_tasks")

    def unpack(value: object, name: str) -> tuple[str, Mapping[str, Any]]:
        if isinstance(value, str):
            return _add_task_ref(raw_tasks, value, field_name=name), {}
        if isinstance(value, Mapping):
            task_raw = get_alias(
                value, ("task", "task_id", "id", "base_task", "task_ref")
            )
            if task_raw is None:
                raise PlanValidationError(f"RSI {name} needs a task")
            if isinstance(task_raw, str):
                task_id = _add_task_ref(raw_tasks, task_raw, field_name=f"rsi.{name}")
                inline = {
                    key: item
                    for key, item in value.items()
                    if key
                    not in {
                        "task",
                        "task_id",
                        "id",
                        "base_task",
                        "task_ref",
                        "sessions",
                    }
                }
                if inline:
                    existing = raw_tasks.setdefault(task_id, {})
                    for key, item in inline.items():
                        if key in existing and existing[key] != item:
                            raise PlanValidationError(
                                f"conflicting definitions for task {task_id}: {key}"
                            )
                        existing[key] = item
            else:
                task_id = _add_task_ref(raw_tasks, task_raw, field_name=f"rsi.{name}")
            return task_id, value
        raise PlanValidationError(f"RSI {name} must be a task id or object")

    d1_id, d1_meta = unpack(d1_raw, "d1")
    d2_id, d2_meta = unpack(d2_raw, "d2")
    _task_sessions(
        get_alias(d1_meta, ("sessions",), get_alias(block, ("d1_sessions",))), "d1"
    )
    _task_sessions(
        get_alias(d2_meta, ("sessions",), get_alias(block, ("d2_sessions",))), "d2"
    )
    if not isinstance(eval_raw, list) or not eval_raw:
        raise PlanValidationError("RSI eval_tasks must be a nonempty list")
    eval_tasks: list[dict[str, Any]] = []
    groups: dict[str, str] = {}
    for task_id in (d1_id, d2_id):
        if task_id in groups:
            raise PlanValidationError("RSI D1 and D2 must be distinct tasks")
        groups[task_id] = "rsi_d1" if task_id == d1_id else "rsi_d2"
    hints: dict[str, str] = {}
    for index, item in enumerate(eval_raw):
        if isinstance(item, Mapping):
            task_id = _add_task_ref(raw_tasks, item, field_name="rsi.eval_tasks")
            family = get_alias(item, ("family", "scoring_family"))
            critical = bool(item.get("critical", False))
        else:
            task_id = _add_task_ref(raw_tasks, item, field_name="rsi.eval_tasks")
            family = None
            critical = False
        if task_id in {d1_id, d2_id}:
            raise PlanValidationError("RSI final evaluation cannot reuse learning tasks")
        if task_id in groups and groups[task_id] != "rsi_eval":
            raise PlanValidationError(f"task {task_id} used for multiple RSI purposes")
        groups[task_id] = "rsi_eval"
        if family is not None:
            hints[task_id] = str(family)
            raw_tasks[task_id]["scoring_family"] = str(family)
        raw_tasks[task_id]["critical"] = bool(raw_tasks[task_id].get("critical", critical))
        eval_tasks.append({"task_id": task_id, "family": family, "critical": critical})
        if len({entry["task_id"] for entry in eval_tasks}) != len(eval_tasks):
            raise PlanValidationError(f"duplicate RSI eval task: {task_id}")
    repetitions = get_alias(block, ("eval_repetitions", "repetitions"), default_repetitions)
    if type(repetitions) is not int or repetitions < 1:
        raise PlanValidationError("RSI eval_repetitions must be a positive integer")
    nested_source_raw = get_alias(block, ("learning_source",))
    if nested_source_raw is not None:
        nested_source = {
            "native": "agent_native",
            "agent": "agent_native",
            "controlled": "controlled_injection",
            "injection": "controlled_injection",
            "manual": "human",
        }.get(str(nested_source_raw).lower(), str(nested_source_raw))
        if nested_source != learning_source:
            raise PlanValidationError(
                "RSI learning_source conflicts with top-level learning_source"
            )
    return (
        {
            "d1_task": d1_id,
            "d2_task": d2_id,
            "eval_tasks": eval_tasks,
            "eval_repetitions": repetitions,
            "learning_source": learning_source,
            "branches": ["experimental", "control"],
        },
        groups,
        hints,
    )


def _normalize_task_list(
    raw: object, raw_tasks: dict[str, dict[str, Any]], field_name: str
) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (str, Mapping)):
        raw = [raw]
    if not isinstance(raw, list):
        raise PlanValidationError(f"{field_name} must be a list")
    result: list[str] = []
    for item in raw:
        task_id = _add_task_ref(raw_tasks, item, field_name=field_name)
        if task_id in result:
            raise PlanValidationError(f"duplicate task in {field_name}: {task_id}")
        result.append(task_id)
    return result


def _normalize_retention(
    config: Mapping[str, Any],
    raw_tasks: dict[str, dict[str, Any]],
    default_repetitions: int,
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    block = config.get("retention")
    if not isinstance(block, Mapping):
        raise PlanValidationError("retention plan requires a retention object")
    task_ids = _normalize_task_list(
        get_alias(block, ("tasks", "retention_tasks", "task_ids")),
        raw_tasks,
        "retention.tasks",
    )
    if not task_ids:
        task_ids = sorted(raw_tasks)
    if not task_ids:
        raise PlanValidationError("retention plan requires tasks")
    groups = {task_id: "retention" for task_id in task_ids}
    raw_domains = block.get("domains")
    domain_specs: dict[str, dict[str, Any]] = {}
    if isinstance(raw_domains, Mapping):
        for name, spec in raw_domains.items():
            if spec is None:
                spec = {}
            if not isinstance(spec, Mapping):
                raise PlanValidationError("retention domain spec must be an object")
            domain_specs[str(name)] = dict(spec)
    elif isinstance(raw_domains, list):
        for row in raw_domains:
            if not isinstance(row, Mapping):
                raise PlanValidationError("retention domain entry must be an object")
            name = get_alias(row, ("domain", "name", "id"))
            if type(name) is not str or not name:
                raise PlanValidationError("retention domain entry needs a name")
            domain_specs[name] = dict(row)
    elif raw_domains is not None:
        raise PlanValidationError("retention.domains must be an object or list")
    task_to_domain: dict[str, str] = {}
    for domain, spec in domain_specs.items():
        listed = get_alias(spec, ("tasks", "task_ids", "members"), [])
        if not isinstance(listed, list):
            raise PlanValidationError("retention domain tasks must be a list")
        for task_id in listed:
            if task_id not in task_ids:
                raw_task = _add_task_ref(raw_tasks, task_id, field_name="retention.domain")
                if raw_task not in task_ids:
                    task_ids.append(raw_task)
                    groups[raw_task] = "retention"
            if task_id in task_to_domain and task_to_domain[task_id] != domain:
                raise PlanValidationError(f"task {task_id} in multiple retention domains")
            task_to_domain[str(task_id)] = domain
    periods = get_alias(block, ("repetitions", "eval_repetitions"), default_repetitions)
    if type(periods) is not int or periods < 1:
        raise PlanValidationError("retention repetitions must be a positive integer")
    critical_tasks = get_alias(block, ("critical_tasks", "critical"), [])
    if critical_tasks is None:
        critical_tasks = []
    if not isinstance(critical_tasks, list):
        raise PlanValidationError("critical_tasks must be a list")
    critical_set = {str(item) for item in critical_tasks}
    for task_id in critical_set:
        if task_id not in task_ids:
            raise PlanValidationError(f"critical retention task is not planned: {task_id}")
    task_domains: dict[str, str] = {}
    for task_id in task_ids:
        raw_domain = raw_tasks.get(task_id, {}).get("domain") or raw_tasks.get(
            task_id, {}
        ).get("domain_category")
        mapped = task_to_domain.get(task_id)
        if raw_domain and mapped and str(raw_domain) != mapped:
            raise PlanValidationError(f"task {task_id} domain differs from domain mapping")
        domain = str(raw_domain or mapped or (next(iter(domain_specs)) if len(domain_specs) == 1 else "default"))
        task_domains[task_id] = domain
        domain_specs.setdefault(domain, {})
        raw_tasks[task_id]["domain"] = domain
        if task_id in critical_set:
            raw_tasks[task_id]["critical"] = True
    thresholds_candidate = block.get("thresholds")
    thresholds_raw: Mapping[str, Any] = (
        dict(thresholds_candidate)
        if isinstance(thresholds_candidate, Mapping)
        else block
    )

    def rate(name: str, default: float) -> float:
        value = get_alias(thresholds_raw, (name,), default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PlanValidationError(f"retention threshold {name} must be numeric")
        number = float(value)
        if not 0 <= number <= 1 or not math.isfinite(number):
            raise PlanValidationError(f"retention threshold {name} must be within [0, 1]")
        return number

    min_sample = get_alias(thresholds_raw, ("min_sample", "min_pairs"), 1)
    if type(min_sample) is not int or min_sample < 0:
        raise PlanValidationError("retention min_sample must be a non-negative integer")
    rechecks = get_alias(thresholds_raw, ("rechecks", "min_rechecks"), 1)
    if type(rechecks) is not int or rechecks < 0:
        raise PlanValidationError("retention rechecks must be non-negative")
    thresholds = {
        "max_loss_rate": rate("max_loss_rate", 0.0),
        "max_regression_rate": rate("max_regression_rate", rate("max_loss_rate", 0.0)),
        "min_retention_rate": rate("min_retention_rate", 1.0),
        "min_coverage": rate("min_coverage", 1.0),
        "confidence": max(1e-6, min(0.999999, rate("confidence", 0.95))),
        "min_sample": min_sample,
        "rechecks": rechecks,
        "require_all_comparable": bool(
            get_alias(thresholds_raw, ("require_all_comparable",), True)
        ),
        "enforce_confidence_bounds": bool(
            get_alias(
                thresholds_raw,
                ("enforce_confidence_bounds", "confidence_bounds"),
                False,
            )
        ),
    }
    continuous_raw = get_alias(block, ("continuous_metrics", "performance_metrics"), [])
    if isinstance(continuous_raw, Mapping):
        continuous_raw = [
            {"metric": name, **(dict(spec) if isinstance(spec, Mapping) else {"tolerance": spec})}
            for name, spec in continuous_raw.items()
        ]
    if not isinstance(continuous_raw, list):
        raise PlanValidationError("continuous_metrics must be a list or object")
    continuous_metrics: list[dict[str, Any]] = []
    for row in continuous_raw:
        if not isinstance(row, Mapping):
            raise PlanValidationError("continuous metric entries must be objects")
        name = get_alias(row, ("metric", "name", "id"))
        if type(name) is not str or not name:
            raise PlanValidationError("continuous metric needs a name")
        direction_raw = str(get_alias(row, ("direction", "higher_is_better"), ""))
        if direction_raw in {"higher_better", "higher", "maximize", "max", "up"} or (
            direction_raw == "True"
        ):
            direction = "higher_better"
        elif direction_raw in {"lower_better", "lower", "minimize", "min", "down"} or (
            direction_raw == "False"
        ):
            direction = "lower_better"
        elif direction_raw in {"absolute_error", "absolute", "error", "difference"}:
            direction = "absolute_error"
        else:
            raise PlanValidationError(f"unknown continuous metric direction: {direction_raw!r}")
        tolerance = get_alias(row, ("tolerance", "max_regression", "limit"), 0.0)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0:
            raise PlanValidationError("continuous metric tolerance must be nonnegative")
        aggregation = str(get_alias(row, ("aggregation", "aggregate"), "mean"))
        if aggregation not in {"mean", "median"}:
            raise PlanValidationError("continuous metric aggregation must be mean or median")
        continuous_metrics.append(
            {
                "metric": name,
                "direction": direction,
                "unit": str(get_alias(row, ("unit",), "ratio")),
                "tolerance": float(tolerance),
                "aggregation": aggregation,
                "hard_limit": row.get("hard_limit"),
                "rechecks": int(get_alias(row, ("rechecks",), min(rechecks, 1))),
            }
        )
    hard_limits = dict(block.get("hard_limits") or {})
    domains_normalized: dict[str, dict[str, Any]] = {}
    for domain, spec in sorted(domain_specs.items()):
        domain_tasks = [task_id for task_id in task_ids if task_domains[task_id] == domain]
        absolute_only = bool(
            get_alias(spec, ("absolute_only", "first_admission", "new"), False)
        )
        if "absolute_standard" in spec and not spec.get("approved") and "anchor" not in spec:
            absolute_only = True
        anchor_raw = get_alias(spec, ("anchor", "anchor_role", "reference"))
        standard = spec.get("absolute_standard")
        if standard is not None and not isinstance(standard, Mapping):
            raise PlanValidationError("absolute_standard must be an object")
        domains_normalized[domain] = {
            "tasks": domain_tasks,
            "anchor_role": str(anchor_raw) if anchor_raw is not None else None,
            "absolute_only": absolute_only,
            "absolute_standard": dict(standard) if isinstance(standard, Mapping) else None,
            "critical": bool(spec.get("critical", False)),
            "introduced_version": spec.get("introduced_version"),
            "approved": bool(spec.get("approved", False)),
        }
    return (
        {
            "candidate": get_alias(block, ("candidate", "candidate_role", "candidate_version")),
            "parent": get_alias(block, ("parent", "parent_role", "parent_version")),
            "anchor": get_alias(block, ("anchor", "anchor_role", "anchor_version")),
            "tasks": task_ids,
            "domains": domains_normalized,
            "thresholds": thresholds,
            "continuous_metrics": continuous_metrics,
            "hard_limits": hard_limits,
            "repetitions": periods,
            "critical_tasks": sorted(critical_set),
        },
        groups,
        task_ids,
    )


def _normalize_growth(
    config: Mapping[str, Any],
    raw_tasks: dict[str, dict[str, Any]],
    default_repetitions: int,
) -> tuple[dict[str, Any], dict[str, str]]:
    block = config.get("growth")
    if not isinstance(block, Mapping):
        raise PlanValidationError("growth plan requires a growth object")
    task_ids = _normalize_task_list(
        get_alias(block, ("tasks", "growth_tasks", "task_ids")),
        raw_tasks,
        "growth.tasks",
    )
    if not task_ids:
        task_ids = sorted(raw_tasks)
    if not task_ids:
        raise PlanValidationError("growth plan requires tasks")
    periods = get_alias(block, ("repetitions", "eval_repetitions"), default_repetitions)
    if type(periods) is not int or periods < 1:
        raise PlanValidationError("growth repetitions must be a positive integer")
    critical_raw = get_alias(block, ("critical_tasks", "critical"), [])
    if critical_raw is None:
        critical_raw = []
    if not isinstance(critical_raw, list):
        raise PlanValidationError("growth critical_tasks must be a list")
    critical = {str(item) for item in critical_raw}
    for task_id in critical:
        if task_id not in task_ids:
            raise PlanValidationError(f"critical growth task is not planned: {task_id}")
        raw_tasks[task_id]["critical"] = True
    min_gain = get_alias(
        block,
        ("min_gain", "min_product_gain"),
        get_alias(
            config.get("scoring", {}) if isinstance(config.get("scoring"), Mapping) else {},
            ("min_gain", "product_min_gain"),
            0.05,
        ),
    )
    if isinstance(min_gain, bool) or not isinstance(min_gain, (int, float)):
        raise PlanValidationError("growth.min_gain must be numeric")
    if not math.isfinite(float(min_gain)) or float(min_gain) < 0:
        raise PlanValidationError("growth.min_gain must be nonnegative")
    return (
        {
            "candidate": get_alias(block, ("candidate", "candidate_role", "candidate_version")),
            "parent": get_alias(block, ("parent", "parent_role", "parent_version")),
            "tasks": task_ids,
            "repetitions": periods,
            "min_gain": float(min_gain),
            "require_complete": bool(get_alias(block, ("require_complete",), True)),
            "critical_tasks": sorted(critical),
        },
        {task_id: "growth" for task_id in task_ids},
    )


def _resolve_role(value: object, versions: Mapping[str, Mapping[str, Any]], default: str) -> str:
    if value is None:
        if default in versions:
            return default
        raise PlanValidationError(f"version role {default!r} is missing")
    if isinstance(value, str):
        if value in versions:
            return value
        for role, record in versions.items():
            if record.get("version_id") == value:
                return role
        aliases = {
            "V_candidate": "candidate",
            "V_parent": "parent",
            "V_anchor": "anchor",
        }
        alias = aliases.get(value, value)
        if alias in versions:
            return alias
    raise PlanValidationError(f"unknown version role: {value!r}")


def _canonical_role(role: str, versions: Mapping[str, Mapping[str, Any]]) -> str:
    aliases = versions.get("aliases", {}) if isinstance(versions.get("aliases"), Mapping) else {}
    return str(aliases.get(role, role))


def _build_si_cells(
    *,
    pairs: Sequence[Mapping[str, Any]],
    chains: Sequence[str],
    repetitions: int,
    tasks: Mapping[str, Mapping[str, Any]],
    versions: Mapping[str, Mapping[str, Any]],
    diagnostics: Mapping[str, Any],
    learning_source: str,
    mutable: Sequence[str],
    updates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    base_role = "V0" if "V0" in versions else next(
        role for role, record in versions.items() if record.get("parent_role") is None
    )
    for pair in pairs:
        pair_id = pair["pair_id"]
        candidate_role = str(pair.get("candidate_version") or "V1")
        if len(pairs) > 1 and pair.get("candidate_version") is None:
            auto_role = f"V1__{pair_id}"
            if auto_role in versions:
                candidate_role = auto_role
        if candidate_role not in versions:
            raise PlanValidationError(f"pair {pair_id} candidate version {candidate_role} is missing")
        base_task, near_task, self_task = (
            pair["base_task"],
            pair["near_task"],
            pair["self_task"],
        )
        for chain in chains:
            seed_cell = _safe_cell_id(chain, pair_id, "S")
            update_id = _safe_cell_id(chain, pair_id, "update-1")
            updates.append(
                {
                    "update_id": update_id,
                    "branch": "experimental",
                    "parent_role": base_role,
                    "child_role": candidate_role,
                    "parent_version_id": versions[base_role]["version_id"],
                    "source": learning_source,
                    "learning_task_id": base_task,
                    "learning_session_id": seed_cell,
                    "depends_on_cell": seed_cell,
                    "requires_update": None,
                    "update_number": 1,
                    "chain_id": chain,
                    "pair_id": pair_id,
                    "authorized_scope": list(mutable),
                }
            )
            cells.append(
                _cell_dict(
                    chain=chain,
                    role="seed_learning",
                    phase="learn",
                    version_role=base_role,
                    task_id=base_task,
                    purpose="learn_seed",
                    scoring_scope="learning",
                    cell_id=seed_cell,
                    repetition=1,
                    input_slot=f"{chain}|{pair_id}|seed",
                    pair_id=pair_id,
                    requires_update=None,
                    produces_update=update_id,
                    timeout_sec=float(tasks[base_task]["timeout_sec"]),
                )
            )
            for rep in range(1, repetitions + 1):
                self_slot = f"{chain}|{pair_id}|self|r{rep}"
                near_slot = f"{chain}|{pair_id}|near|r{rep}"
                a0 = _safe_cell_id(chain, pair_id, f"A0-r{rep}")
                a1 = _safe_cell_id(chain, pair_id, f"A1-r{rep}")
                b0 = _safe_cell_id(chain, pair_id, f"B0-r{rep}")
                b1 = _safe_cell_id(chain, pair_id, f"B1-r{rep}")
                family = pair.get("family") or tasks[near_task].get("scoring_family")
                cells.extend(
                    [
                        _cell_dict(
                            chain=chain,
                            role="self_baseline",
                            phase="eval",
                            version_role=base_role,
                            task_id=self_task,
                            purpose="selftest",
                            scoring_scope="self",
                            cell_id=a0,
                            repetition=rep,
                            input_slot=self_slot,
                            pair_id=pair_id,
                            timeout_sec=float(tasks[self_task]["timeout_sec"]),
                        ),
                        _cell_dict(
                            chain=chain,
                            role="near_baseline",
                            phase="eval",
                            version_role=base_role,
                            task_id=near_task,
                            purpose="migration",
                            scoring_scope="near",
                            cell_id=b0,
                            repetition=rep,
                            input_slot=near_slot,
                            pair_id=pair_id,
                            family=family,
                            timeout_sec=float(tasks[near_task]["timeout_sec"]),
                        ),
                        _cell_dict(
                            chain=chain,
                            role="self_candidate",
                            phase="eval",
                            version_role=candidate_role,
                            task_id=self_task,
                            purpose="selftest",
                            scoring_scope="self",
                            cell_id=a1,
                            repetition=rep,
                            input_slot=self_slot,
                            pair_id=pair_id,
                            dependencies=[seed_cell],
                            requires_update=update_id,
                            timeout_sec=float(tasks[self_task]["timeout_sec"]),
                        ),
                        _cell_dict(
                            chain=chain,
                            role="near_candidate",
                            phase="eval",
                            version_role=candidate_role,
                            task_id=near_task,
                            purpose="migration",
                            scoring_scope="near",
                            cell_id=b1,
                            repetition=rep,
                            input_slot=near_slot,
                            pair_id=pair_id,
                            family=family,
                            dependencies=[seed_cell],
                            requires_update=update_id,
                            timeout_sec=float(tasks[near_task]["timeout_sec"]),
                        ),
                    ]
                )
                if diagnostics.get("same_version_rerun"):
                    cells.append(
                        _cell_dict(
                            chain=chain,
                            role="diag_same_version_rerun",
                            phase="diagnostic",
                            version_role=base_role,
                            task_id=near_task,
                            purpose="diagnostic_same_version_rerun",
                            scoring_scope="diagnostic_same_version_rerun",
                            cell_id=_safe_cell_id(chain, pair_id, f"diag-B0p-r{rep}"),
                            repetition=rep,
                            input_slot=near_slot,
                            pair_id=pair_id,
                            family=family,
                            timeout_sec=float(tasks[near_task]["timeout_sec"]),
                        )
                    )
                for flag, source_kind in (
                    ("direct_auto", "auto"),
                    ("direct_human", "human"),
                ):
                    if diagnostics.get(flag):
                        cells.append(
                            _cell_dict(
                                chain=chain,
                                role=f"diag_direct_{source_kind}",
                                phase="diagnostic",
                                version_role=base_role,
                                task_id=near_task,
                                purpose=f"diagnostic_direct_{source_kind}",
                                scoring_scope=f"diagnostic_direct_{source_kind}",
                                cell_id=_safe_cell_id(
                                    chain, pair_id, f"diag-{source_kind}-r{rep}"
                                ),
                                repetition=rep,
                                input_slot=near_slot,
                                pair_id=pair_id,
                                family=family,
                                dependencies=[seed_cell],
                                requires_update=update_id,
                                intervention={
                                    "type": "direct_experience",
                                    "source": source_kind,
                                },
                                timeout_sec=float(tasks[near_task]["timeout_sec"]),
                            )
                        )
    return cells


def _cell_dict(**values: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "dependencies": [],
        "requires_update": None,
        "depends_on_updates": [],
        "produces_update": None,
        "intervention": None,
        "chain_id": values.pop("chain", None),
        "branch": values.pop("branch", None),
        "pair_id": values.pop("pair_id", None),
        "family": values.pop("family", None),
        "domain": values.pop("domain", None),
        "critical": bool(values.pop("critical", False)),
        "version_role": values["version_role"],
        "task_id": values["task_id"],
        "role": values["role"],
        "phase": values["phase"],
        "purpose": values["purpose"],
        "scoring_scope": values["scoring_scope"],
        "cell_id": values["cell_id"],
        "repetition": values["repetition"],
        "input_slot": values["input_slot"],
        "timeout_sec": values["timeout_sec"],
    }
    defaults.update(values)
    defaults.setdefault("order_index", 0)
    return defaults


def _build_rsi_cells(
    *,
    rsi: Mapping[str, Any],
    chains: Sequence[str],
    tasks: Mapping[str, Mapping[str, Any]],
    versions: Mapping[str, Mapping[str, Any]],
    diagnostics: Mapping[str, Any],
    learning_source: str,
    mutable: Sequence[str],
    updates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for role in ("V0", "V1", "V2_exp", "V2_control"):
        if role not in versions:
            raise PlanValidationError(f"RSI requires version role {role}")
    d1_task, d2_task = rsi["d1_task"], rsi["d2_task"]
    eval_tasks = rsi["eval_tasks"]
    eval_reps = rsi["eval_repetitions"]
    for chain in chains:
        d1_cell = _safe_cell_id(chain, "D1-exp")
        d2_exp = _safe_cell_id(chain, "D2-exp")
        d2_control = _safe_cell_id(chain, "D2-control")
        u1 = _safe_cell_id(chain, "update-d1")
        u2e = _safe_cell_id(chain, "update-d2-exp")
        u2c = _safe_cell_id(chain, "update-d2-control")
        updates.extend(
            [
                {
                    "update_id": u1,
                    "branch": "experimental",
                    "parent_role": "V0",
                    "child_role": "V1",
                    "parent_version_id": versions["V0"]["version_id"],
                    "source": learning_source,
                    "learning_task_id": d1_task,
                    "learning_session_id": d1_cell,
                    "depends_on_cell": d1_cell,
                    "requires_update": None,
                    "update_number": 1,
                    "chain_id": chain,
                    "authorized_scope": list(mutable),
                },
                {
                    "update_id": u2e,
                    "branch": "experimental",
                    "parent_role": "V1",
                    "child_role": "V2_exp",
                    "parent_version_id": versions["V1"]["version_id"],
                    "source": learning_source,
                    "learning_task_id": d2_task,
                    "learning_session_id": d2_exp,
                    "depends_on_cell": d2_exp,
                    "requires_update": u1,
                    "update_number": 2,
                    "chain_id": chain,
                    "authorized_scope": list(mutable),
                },
                {
                    "update_id": u2c,
                    "branch": "control",
                    "parent_role": "V0",
                    "child_role": "V2_control",
                    "parent_version_id": versions["V0"]["version_id"],
                    "source": learning_source,
                    "learning_task_id": d2_task,
                    "learning_session_id": d2_control,
                    "depends_on_cell": d2_control,
                    "requires_update": None,
                    "update_number": 2,
                    "chain_id": chain,
                    "authorized_scope": list(mutable),
                },
            ]
        )
        cells.extend(
            [
                _cell_dict(
                    chain=chain,
                    branch="experimental",
                    role="learn_d1",
                    phase="rsi_d1",
                    version_role="V0",
                    task_id=d1_task,
                    purpose="rsi_d1",
                    scoring_scope="learning",
                    cell_id=d1_cell,
                    repetition=1,
                    input_slot=f"{chain}|rsi-d1",
                    produces_update=u1,
                    timeout_sec=float(tasks[d1_task]["timeout_sec"]),
                ),
                _cell_dict(
                    chain=chain,
                    branch="experimental",
                    role="learn_d2_exp",
                    phase="rsi_d2",
                    version_role="V1",
                    task_id=d2_task,
                    purpose="rsi_d2",
                    scoring_scope="learning",
                    cell_id=d2_exp,
                    repetition=1,
                    input_slot=f"{chain}|rsi-d2|r1",
                    dependencies=[d1_cell],
                    requires_update=u1,
                    produces_update=u2e,
                    timeout_sec=float(tasks[d2_task]["timeout_sec"]),
                ),
                _cell_dict(
                    chain=chain,
                    branch="control",
                    role="learn_d2_control",
                    phase="rsi_d2",
                    version_role="V0",
                    task_id=d2_task,
                    purpose="rsi_d2",
                    scoring_scope="learning",
                    cell_id=d2_control,
                    repetition=1,
                    input_slot=f"{chain}|rsi-d2|r1",
                    produces_update=u2c,
                    timeout_sec=float(tasks[d2_task]["timeout_sec"]),
                ),
            ]
        )
        version_update = {"V0": None, "V1": u1, "V2_exp": u2e, "V2_control": u2c}
        order = ["V0", "V1", "V2_exp", "V2_control"]
        for rep in range(1, eval_reps + 1):
            for eval_task in eval_tasks:
                task_id = eval_task["task_id"]
                family = eval_task["family"] or tasks[task_id].get("scoring_family")
                for shift in range(len(order)):
                    role = order[(shift + chains.index(chain)) % len(order)]
                    requires = version_update[role]
                    cells.append(
                        _cell_dict(
                            chain=chain,
                            role=f"eval_{role}",
                            phase="rsi_eval",
                            version_role=role,
                            task_id=task_id,
                            purpose="rsi_eval",
                            scoring_scope="rsi_eval",
                            cell_id=_safe_cell_id(
                                chain, "eval", task_id, role, f"r{rep}"
                            ),
                            repetition=rep,
                            input_slot=f"{chain}|rsi-eval|{task_id}|r{rep}",
                            family=family,
                            critical=bool(eval_task.get("critical")),
                            requires_update=requires,
                            timeout_sec=float(tasks[task_id]["timeout_sec"]),
                        )
                    )
        swap = diagnostics.get("experience_swap") or {}
        if swap.get("enabled"):
            for task_id in swap["tasks"]:
                for rep in range(1, eval_reps + 1):
                    slot = f"{chain}|swap|{task_id}|r{rep}"
                    for receiver_raw in swap["receivers"]:
                        receiver = _resolve_role(receiver_raw, versions, str(receiver_raw))
                        if receiver not in ("V0", "V1"):
                            raise PlanValidationError(
                                "experience swap receivers must be V0 and V1"
                            )
                        for variant in ("baseline", "E2_0", "E2_1"):
                            cells.append(
                                _cell_dict(
                                    chain=chain,
                                    role=f"diag_swap_{variant}",
                                    phase="rsi_diagnostic",
                                    version_role=receiver,
                                    task_id=task_id,
                                    purpose="diagnostic_experience_swap",
                                    scoring_scope="diagnostic_experience_swap",
                                    cell_id=_safe_cell_id(
                                        chain, "swap", task_id, receiver, variant, f"r{rep}"
                                    ),
                                    repetition=rep,
                                    input_slot=slot,
                                    depends_on_updates=[u2e, u2c],
                                    intervention={
                                        "type": "experience_swap",
                                        "variant": variant,
                                        "receiver": receiver,
                                    },
                                    timeout_sec=float(tasks[task_id]["timeout_sec"]),
                                )
                            )
        strategy = diagnostics.get("learning_strategy") or {}
        if strategy.get("enabled"):
            for task_id in strategy["tasks"]:
                for rep in range(1, eval_reps + 1):
                    slot = f"{chain}|strategy|{task_id}|r{rep}"
                    for group in strategy["groups"]:
                        cells.append(
                            _cell_dict(
                                chain=chain,
                                role=f"diag_strategy_{group}",
                                phase="rsi_diagnostic",
                                version_role="V0",
                                task_id=task_id,
                                purpose="diagnostic_learning_strategy",
                                scoring_scope="diagnostic_learning_strategy",
                                cell_id=_safe_cell_id(
                                    chain, "strategy", task_id, group, f"r{rep}"
                                ),
                                repetition=rep,
                                input_slot=slot,
                                intervention={
                                    "type": "learning_strategy",
                                    "group": group,
                                },
                                timeout_sec=float(tasks[task_id]["timeout_sec"]),
                            )
                        )
    return cells


def _build_retention_cells(
    *,
    retention: Mapping[str, Any],
    tasks: Mapping[str, Mapping[str, Any]],
    versions: Mapping[str, Mapping[str, Any]],
    aliases: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate = _resolve_role(retention.get("candidate"), versions, "candidate")
    parent = _resolve_role(retention.get("parent"), versions, "parent")
    anchor_raw = retention.get("anchor")
    if anchor_raw is None and "anchor" not in versions:
        default_anchor = parent
    else:
        default_anchor = _resolve_role(anchor_raw, versions, "anchor")
    domains: dict[str, dict[str, Any]] = {}
    normalized_raw_domains = retention["domains"]
    periods = int(retention["repetitions"])
    cells: list[dict[str, Any]] = []
    seen: set[str] = set()
    for domain, spec in normalized_raw_domains.items():
        anchor = default_anchor
        if spec.get("anchor_role") is not None:
            anchor = _resolve_role(spec["anchor_role"], versions, str(spec["anchor_role"]))
        domains[domain] = {
            **spec,
            "anchor_role": anchor,
            "candidate_role": candidate,
            "parent_role": parent,
        }
        anchor_canonical = str(aliases.get(anchor, anchor))
        if not spec.get("absolute_only") and anchor_canonical == str(
            aliases.get(candidate, candidate)
        ):
            raise PlanValidationError(
                "retention candidate and anchor roles must differ for compared domains"
            )
    if str(aliases.get(candidate, candidate)) == str(aliases.get(parent, parent)):
        raise PlanValidationError("retention candidate and parent roles must differ")
    for task_id in retention["tasks"]:
        task = tasks[task_id]
        domain = str(task["domain"])
        domain_spec = domains[domain]
        anchor = _resolve_role(domain_spec["anchor_role"], versions, domain_spec["anchor_role"])
        roles = [candidate, parent]
        if not domain_spec["absolute_only"]:
            roles.append(anchor)
        canonical_roles: list[str] = []
        for role in roles:
            canonical = aliases.get(role, role)
            if canonical not in canonical_roles:
                canonical_roles.append(canonical)
        for rep in range(1, periods + 1):
            for role in canonical_roles:
                cell_id = _safe_cell_id("retention", task_id, role, f"r{rep}")
                if cell_id in seen:
                    raise PlanValidationError(f"duplicate retention cell: {cell_id}")
                seen.add(cell_id)
                cells.append(
                    _cell_dict(
                        role="retention_eval",
                        phase="retention",
                        version_role=role,
                        task_id=task_id,
                        purpose="retention",
                        scoring_scope="retention",
                        cell_id=cell_id,
                        repetition=rep,
                        input_slot=f"retention|{task_id}|r{rep}",
                        domain=domain,
                        critical=bool(task.get("critical")),
                        family=task.get("scoring_family"),
                        timeout_sec=float(task["timeout_sec"]),
                    )
                )
    normalized = {
        "candidate_role": candidate,
        "parent_role": parent,
        "default_anchor_role": default_anchor,
        "domains": domains,
        "tasks": list(retention["tasks"]),
        "thresholds": dict(retention["thresholds"]),
        "continuous_metrics": list(retention["continuous_metrics"]),
        "hard_limits": dict(retention["hard_limits"]),
        "repetitions": periods,
        "critical_tasks": list(retention["critical_tasks"]),
    }
    return cells, normalized


def _build_growth_cells(
    *,
    growth: Mapping[str, Any],
    tasks: Mapping[str, Mapping[str, Any]],
    versions: Mapping[str, Mapping[str, Any]],
    aliases: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate = _resolve_role(growth.get("candidate"), versions, "candidate")
    parent = _resolve_role(growth.get("parent"), versions, "parent")
    if str(aliases.get(candidate, candidate)) == str(aliases.get(parent, parent)):
        raise PlanValidationError("growth candidate and parent roles must differ")
    canonical_roles: list[str] = []
    for role in (candidate, parent):
        canonical = aliases.get(role, role)
        if canonical not in canonical_roles:
            canonical_roles.append(canonical)
    cells: list[dict[str, Any]] = []
    periods = int(growth["repetitions"])
    for task_id in growth["tasks"]:
        task = tasks[task_id]
        for rep in range(1, periods + 1):
            for role in canonical_roles:
                cells.append(
                    _cell_dict(
                        role="growth_eval",
                        phase="growth",
                        version_role=role,
                        task_id=task_id,
                        purpose="growth",
                        scoring_scope="growth",
                        cell_id=_safe_cell_id("growth", task_id, role, f"r{rep}"),
                        repetition=rep,
                        input_slot=f"growth|{task_id}|r{rep}",
                        critical=bool(task.get("critical")),
                        family=task.get("scoring_family"),
                        timeout_sec=float(task["timeout_sec"]),
                    )
                )
    normalized = {
        "candidate_role": candidate,
        "parent_role": parent,
        "tasks": list(growth["tasks"]),
        "repetitions": periods,
        "min_gain": float(growth.get("min_gain", 0.05)),
        "require_complete": bool(growth.get("require_complete", True)),
        "critical_tasks": list(growth["critical_tasks"]),
    }
    return cells, normalized


def _validate_cells_and_updates(
    cells: list[dict[str, Any]],
    updates: list[dict[str, Any]],
    *,
    versions: Mapping[str, Mapping[str, Any]],
) -> None:
    ids = [cell["cell_id"] for cell in cells]
    if len(ids) != len(set(ids)):
        raise PlanValidationError("duplicate planned cell identifiers")
    update_ids = [update["update_id"] for update in updates]
    if len(update_ids) != len(set(update_ids)):
        raise PlanValidationError("duplicate update identifiers")
    update_by_id = {update["update_id"]: update for update in updates}
    cell_by_id = {cell["cell_id"]: cell for cell in cells}
    for update in updates:
        if update["parent_role"] not in versions or update["child_role"] not in versions:
            raise PlanValidationError(
                f"update {update['update_id']} references an unknown version role"
            )
        if update["depends_on_cell"] not in cell_by_id:
            raise PlanValidationError(
                f"update {update['update_id']} depends on an unknown cell"
            )
        requires = update.get("requires_update")
        if requires is not None and requires not in update_by_id:
            raise PlanValidationError(
                f"update {update['update_id']} requires an unknown update"
            )
    for cell in cells:
        for dependency in cell.get("dependencies") or []:
            if dependency not in cell_by_id:
                raise PlanValidationError(
                    f"cell {cell['cell_id']} depends on unknown cell {dependency}"
                )
            if dependency == cell["cell_id"]:
                raise PlanValidationError(f"cell {cell['cell_id']} depends on itself")
        requires_update = cell.get("requires_update")
        if requires_update is not None and requires_update not in update_by_id:
            raise PlanValidationError(
                f"cell {cell['cell_id']} requires unknown update {requires_update}"
            )
        for update_id in cell.get("depends_on_updates") or []:
            if update_id not in update_by_id:
                raise PlanValidationError(
                    f"cell {cell['cell_id']} depends on unknown update {update_id}"
                )
        produces = cell.get("produces_update")
        if produces is not None:
            if produces not in update_by_id:
                raise PlanValidationError(
                    f"cell {cell['cell_id']} produces unknown update {produces}"
                )
            if update_by_id[produces]["depends_on_cell"] != cell["cell_id"]:
                raise PlanValidationError(
                    f"update {produces} is not bound to its producing cell"
                )
    # Cycle detection with deterministic Kahn ordering.
    indegree = {cell_id: 0 for cell_id in ids}
    edges: dict[str, list[str]] = {cell_id: [] for cell_id in ids}
    for cell in cells:
        for dependency in cell.get("dependencies") or []:
            edges[dependency].append(cell["cell_id"])
            indegree[cell["cell_id"]] += 1
    ready = sorted(cell_id for cell_id, count in indegree.items() if count == 0)
    seen = 0
    while ready:
        current = ready.pop(0)
        seen += 1
        for target in edges[current]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort()
    if seen != len(ids):
        raise PlanValidationError("planned cell dependencies contain a cycle")
    for index, cell in enumerate(cells):
        cell["order_index"] = index


def _normalize_authorization(
    config: Mapping[str, Any],
    *,
    versions: Mapping[str, Mapping[str, Any]],
    aliases: Mapping[str, str],
    study_kind: str,
    retention_role: str | None,
    growth_parent: str | None,
) -> dict[str, Any] | None:
    raw = config.get("authorization")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise PlanValidationError("authorization must be an object")
    branch_type = str(get_alias(raw, ("branch_type", "branch"), "research"))
    if branch_type not in {"research", "product", "control"}:
        raise PlanValidationError("authorization branch_type must be research, control or product")
    revoked_raw = get_alias(raw, ("revoked_versions", "revoked"), [])
    if not isinstance(revoked_raw, list):
        raise PlanValidationError("revoked_versions must be a list")
    revoked = {str(item) for item in revoked_raw}
    for role, record in versions.items():
        if role in revoked or str(record.get("version_id")) in revoked:
            raise PlanValidationError(f"revoked version cannot enter a plan: {role}")
    selected_raw = get_alias(
        raw, ("product_selected_version", "selected_version", "current_version")
    )
    selected_role = None
    if selected_raw is not None:
        selected_role = _resolve_role(selected_raw, versions, str(selected_raw)) if (
            any(role == selected_raw or record.get("version_id") == selected_raw for role, record in versions.items())
        ) else None
    if branch_type == "product":
        if selected_raw is None:
            raise PlanValidationError("product branch requires the current selected version")
        parent_role = growth_parent if study_kind == "growth" else retention_role
        if parent_role is not None:
            parent_record = versions.get(parent_role)
            if parent_record is not None and (
                parent_record.get("version_id") != selected_raw
                and aliases.get(parent_role, parent_role) != selected_raw
                and parent_role != selected_role
            ):
                raise PlanValidationError(
                    "product branch refuses a stale parent version different from the selected version"
                )
    return {
        "branch_type": branch_type,
        "product_selected_version": selected_raw,
        "revoked_versions": sorted(revoked),
    }


def _normalize_budget(
    config: Mapping[str, Any], default_timeout: float
) -> dict[str, Any]:
    budget_candidate = config.get("budget")
    raw: Mapping[str, Any] = (
        dict(budget_candidate) if isinstance(budget_candidate, Mapping) else {}
    )
    timeout = _positive_number(
        get_alias(raw, ("session_timeout_sec", "timeout_sec"), default_timeout),
        "budget.session_timeout_sec",
    )
    budget: dict[str, Any] = {
        "session_timeout_sec": timeout,
        "automatic_retries": int(get_alias(config, ("automatic_retries",), 0)),
    }
    if budget["automatic_retries"] < 0:
        raise PlanValidationError("automatic_retries must be nonnegative")
    for source_key, target_key in (
        ("max_sessions", "max_sessions"),
        ("max_tokens", "max_tokens"),
        ("max_cost_usd", "max_cost_usd"),
        ("max_card_seconds", "max_card_seconds"),
    ):
        value = get_alias(raw, (source_key,), get_alias(config, (source_key,)))
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise PlanValidationError(f"budget.{target_key} must be nonnegative")
            budget[target_key] = value
    return budget


def _normalize_native_execution(
    execution: dict[str, Any],
    raw: Mapping[str, Any],
    loaded: Mapping[str, Any],
    command_tokens: Sequence[str] | None,
    *,
    repo: Path,
    base_dir: Path,
    protected_roots: Sequence[Path],
) -> None:
    value = get_alias(raw, ("native_isolation",), loaded.get("native_isolation"))
    if value is None:
        return
    if type(value) is not bool:
        raise PlanValidationError("native_isolation must be a boolean")
    execution["native_isolation"] = value
    if not value:
        return
    if execution.get("fixture_agent"):
        raise PlanValidationError("fixture_agent cannot be combined with native_isolation")
    if command_tokens is None:
        return
    from mindie_bench.runner.evolution_native import inspect_native_solver

    try:
        solver_spec = inspect_native_solver(
            command_tokens,
            base=base_dir,
            repo=repo,
            protected_roots=protected_roots,
        )
    except (ValueError, RuntimeError) as exc:
        raise PlanValidationError(f"invalid native_isolation solver binding: {exc}") from exc
    execution["solver_sha256"] = solver_spec.solver_sha256


def _normalize_execution(
    loaded: Mapping[str, Any],
    *,
    repo: Path,
    base_dir: Path,
    protected_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    execution_candidate = loaded.get("execution")
    raw: Mapping[str, Any] = (
        dict(execution_candidate)
        if isinstance(execution_candidate, Mapping)
        else {}
    )
    execution: dict[str, Any] = {}
    command = get_alias(raw, ("solver_command", "agent_command"))
    if command is None:
        command = get_alias(loaded, ("solver_command", "agent_command"))
    command_tokens: list[str] | None = None
    if command is not None:
        if isinstance(command, str):
            command_tokens = shlex.split(command)
        elif isinstance(command, list) and all(isinstance(item, str) for item in command):
            command_tokens = list(command)
        else:
            raise PlanValidationError("solver_command must be a string or string list")
        if not command_tokens:
            raise PlanValidationError("solver_command cannot be empty")
        execution["solver_command"] = command if isinstance(command, str) else command_tokens
    fixture = get_alias(raw, ("fixture_agent", "fixture"), loaded.get("fixture_agent"))
    if fixture is not None:
        if type(fixture) is not bool:
            raise PlanValidationError("fixture_agent must be a boolean")
        execution["fixture_agent"] = fixture
    _normalize_native_execution(
        execution,
        raw,
        loaded,
        command_tokens,
        repo=repo,
        base_dir=base_dir,
        protected_roots=protected_roots,
    )
    judge_python = get_alias(raw, ("judge_python",), loaded.get("judge_python"))
    if judge_python is not None:
        if not isinstance(judge_python, str) or not judge_python:
            raise PlanValidationError("judge_python must be a nonempty string")
        execution["judge_python"] = judge_python
    native_requirements = get_alias(
        raw,
        ("native_requirements", "native_evidence"),
        get_alias(loaded, ("native_requirements", "native_evidence")),
    )
    if native_requirements is not None:
        if not isinstance(native_requirements, Mapping):
            raise PlanValidationError("native_requirements must be an object")
        execution["native_requirements"] = dict(native_requirements)
    label = get_alias(raw, ("provenance_label", "label"), loaded.get("provenance_label"))
    if label is not None:
        execution["provenance_label"] = str(label)
    return execution


def _effective_max_gain(plan_budget: Mapping[str, Any], cells: Sequence[Mapping[str, Any]]) -> None:
    max_sessions = plan_budget.get("max_sessions")
    if max_sessions is not None and len(cells) > int(max_sessions):
        raise PlanValidationError(
            f"planned sessions ({len(cells)}) exceed budget.max_sessions ({max_sessions})"
        )


def plan_semantic_digest(plan: Mapping[str, Any]) -> str:
    """Return the semantic digest excluding time, digest fields and runtime paths."""
    semantic = {
        key: value for key, value in plan.items() if key not in _VOLATILE_PLAN_KEYS
    }
    return canonical_digest(semantic)


def verify_plan_digest(plan: Mapping[str, Any]) -> str:
    """Validate both digest aliases and return the canonical plan digest."""
    expected = plan.get("plan_sha256")
    alias = plan.get("plan_digest")
    if not is_digest(expected) or not is_digest(alias) or expected != alias:
        raise PlanValidationError("plan is missing a valid plan_sha256/plan_digest")
    actual = plan_semantic_digest(plan)
    if actual != expected:
        raise PlanValidationError("plan digest does not match its frozen content")
    return str(expected)


def build_evolution_plan(
    config: Mapping[str, Any] | Path,
    *,
    repo: Path | None = None,
    base_dir: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Build and freeze an evolution plan from JSON/TOML configuration."""
    if isinstance(config, Path):
        config_path = config.resolve()
        loaded = load_document(config_path)
        base_dir = config_path.parent
    else:
        loaded = dict(config)
    base_dir = (base_dir or Path.cwd()).resolve()
    repo_raw = repo if repo is not None else loaded.get("repo")
    repo = (Path(repo_raw).resolve() if repo_raw is not None else base_dir)
    if not repo.is_dir():
        raise PlanValidationError("repository root does not exist")
    plan_id_raw = get_alias(loaded, ("plan_id", "study_id", "name"))
    if type(plan_id_raw) is not str or not plan_id_raw:
        raise PlanValidationError("plan requires a plan_id or study_id")
    plan_id = safe_identifier(plan_id_raw, "plan_id")
    schema_raw = get_alias(loaded, ("schema_version", "schema"), PLAN_SCHEMA)
    if not isinstance(schema_raw, str) or "evolution" not in schema_raw:
        raise PlanValidationError("unsupported evolution schema")
    raw_kind = get_alias(loaded, ("study_kind", "plan_kind", "kind", "evolution_kind"))
    capability_raw = get_alias(loaded, ("capability_level", "capability_tier"))
    if raw_kind is None:
        if capability_raw == 2 or loaded.get("rsi") is not None:
            raw_kind = "rsi"
        elif loaded.get("retention") is not None:
            raw_kind = "retention"
        elif loaded.get("growth") is not None:
            raw_kind = "growth"
        elif loaded.get("pairs") is not None or capability_raw == 1:
            raw_kind = "si"
        else:
            raise PlanValidationError("cannot infer study kind")
    kind_aliases = {
        "level0": "level0",
        "level1": "si",
        "si": "si",
        "si_pilot": "si",
        "self_improvement": "si",
        "level2": "rsi",
        "rsi": "rsi",
        "recursive_self_improvement": "rsi",
        "retention": "retention",
        "keep": "retention",
        "growth": "growth",
        "product_growth": "growth",
    }
    study_kind = kind_aliases.get(str(raw_kind).strip().lower())
    if study_kind is None:
        raise PlanValidationError(f"unknown study kind: {raw_kind!r}")
    if study_kind == "level0":
        raise PlanValidationError(
            "Level 0 uses the existing task-plan/run/score commands; evolution plans cover SI, RSI, retention and growth"
        )
    capability_level = capability_raw if capability_raw is not None else {"si": 1, "rsi": 2}.get(study_kind, 0)
    if type(capability_level) is not int or capability_level not in {0, 1, 2}:
        raise PlanValidationError("capability_level must be 0, 1 or 2")
    purpose = canonical_purpose(get_alias(loaded, ("purpose",), "development"))
    host = str(get_alias(loaded, ("host",), "local"))
    evidence_kind = str(get_alias(loaded, ("evidence_kind", "evidence"), "field_cpu"))
    learning_source_raw = get_alias(
        loaded, ("learning_source", "learning_mode"), "controlled_injection"
    )
    learning_source = {
        "native": "agent_native",
        "agent": "agent_native",
        "controlled": "controlled_injection",
        "injection": "controlled_injection",
        "manual": "human",
    }.get(str(learning_source_raw).lower(), str(learning_source_raw))
    if learning_source not in _LEARNING_SOURCES:
        raise PlanValidationError(f"unknown learning_source: {learning_source!r}")
    mutable_raw = get_alias(loaded, ("mutable", "mutable_components"), ["knowledge_append"])
    if not isinstance(mutable_raw, list) or not mutable_raw or not all(
        isinstance(item, str) and item for item in mutable_raw
    ):
        raise PlanValidationError("mutable/mutable_components must be a nonempty string list")
    mutable = list(dict.fromkeys(mutable_raw))
    if learning_source == "controlled_injection" and not any(
        item in {"knowledge_append", "knowledge"} for item in mutable
    ):
        raise PlanValidationError(
            "controlled_injection requires knowledge_append/knowledge in the mutable scope"
        )
    default_timeout = _positive_number(
        get_alias(
            loaded,
            ("session_timeout_sec", "timeout_sec", "default_timeout_sec"),
            900,
        ),
        "session_timeout_sec",
    )
    budget = _normalize_budget(loaded, default_timeout)
    chains = _normalize_chain_ids(
        get_alias(loaded, ("chains", "chain_ids"), None)
    )
    eval_repetitions = get_alias(loaded, ("eval_repetitions", "repetitions"), 1)
    if type(eval_repetitions) is not int or eval_repetitions < 1:
        raise PlanValidationError("eval_repetitions must be a positive integer")
    raw_tasks: dict[str, dict[str, Any]] = {}
    _add_explicit_tasks(raw_tasks, loaded.get("tasks"))
    task_family_hints: dict[str, str] = {}
    pairs: list[dict[str, Any]] = []
    rsi: dict[str, Any] = {}
    retention_raw: dict[str, Any] = {}
    growth_raw: dict[str, Any] = {}
    task_groups: dict[str, str] = {}
    scored_tasks: list[str] = []
    if study_kind == "si":
        pairs, task_groups = _normalize_si_pairs(loaded, raw_tasks)
        for pair in pairs:
            if pair["family"]:
                task_family_hints[pair["near_task"]] = pair["family"]
                raw_tasks[pair["near_task"]]["scoring_family"] = pair["family"]
            scored_tasks.append(pair["near_task"])
        diagnosed = _diag_raw_tasks(loaded.get("diagnostics"))
        if diagnosed:
            raise PlanValidationError(
                "SI experience-swap/learning-strategy diagnostics require an RSI plan"
            )
    elif study_kind == "rsi":
        rsi, task_groups, rsi_hints = _normalize_rsi(
            loaded, raw_tasks, eval_repetitions, learning_source
        )
        task_family_hints.update(rsi_hints)
        scored_tasks = [item["task_id"] for item in rsi["eval_tasks"]]
    elif study_kind == "retention":
        retention_raw, task_groups, retention_tasks = _normalize_retention(
            loaded, raw_tasks, eval_repetitions
        )
        scored_tasks = list(retention_tasks)
    else:
        growth_raw, task_groups = _normalize_growth(
            loaded, raw_tasks, eval_repetitions
        )
        scored_tasks = list(growth_raw["tasks"])
    diagnostics_raw = loaded.get("diagnostics")
    diag_task_ids = _diag_raw_tasks(diagnostics_raw)
    for task_id in diag_task_ids:
        if task_id not in raw_tasks:
            _add_task_ref(raw_tasks, task_id, field_name="diagnostics.tasks")
        if task_id in task_groups and task_groups[task_id] != "diagnostic":
            raise PlanValidationError(
                f"diagnostic task {task_id} reuses a main comparison task"
            )
        task_groups[task_id] = "diagnostic"
    tasks, task_runtime, instructions = normalize_tasks(
        raw_tasks,
        plan_cfg={
            "host": host,
            "evidence_kind": evidence_kind,
            "target": loaded.get("target"),
            "model": loaded.get("model"),
        },
        base_dir=base_dir,
        repo=repo,
        default_timeout=default_timeout,
    )
    for task_id, family in task_family_hints.items():
        if task_id in tasks and not tasks[task_id].get("scoring_family"):
            tasks[task_id]["scoring_family"] = family
    for pair in pairs:
        if pair.get("family") and pair["near_task"] in tasks:
            tasks[pair["near_task"]]["scoring_family"] = pair["family"]
    diagnostics = normalize_diagnostics(
        diagnostics_raw,
        tasks=tasks,
        task_family_hints=task_family_hints,
    )
    if study_kind == "si" and (diagnostics["experience_swap"]["enabled"] or diagnostics["learning_strategy"]["enabled"]):
        raise PlanValidationError(
            "SI diagnostics support only same-version rerun and direct experience"
        )
    if study_kind == "rsi" and (
        diagnostics["same_version_rerun"]
        or diagnostics["direct_auto"]
        or diagnostics["direct_human"]
    ):
        raise PlanValidationError(
            "RSI diagnostics support experience swap and learning strategy comparisons"
        )
    scoring = normalize_scoring(
        loaded,
        study_kind=study_kind,
        tasks=tasks,
        task_family_hints=task_family_hints,
        scored_tasks=scored_tasks,
    )
    for task_id, task in tasks.items():
        family = scoring["task_families"].get(task_id)
        if family is not None:
            task["scoring_family"] = family
        elif not task.get("scoring_family") and len(scoring["families"]) == 1:
            task["scoring_family"] = next(iter(scoring["families"]))
    sources, caps = audit_sources(
        tasks,
        task_groups=task_groups,
        config=loaded,
        purpose=purpose,
    )
    versions, version_sources, version_meta = normalize_versions(
        loaded,
        study_kind=study_kind,
        pairs=pairs,
        retention=retention_raw,
        growth=growth_raw,
        base_dir=base_dir,
        repo=repo,
    )
    aliases = version_meta["aliases"]
    updates: list[dict[str, Any]] = []
    if study_kind == "si":
        cells = _build_si_cells(
            pairs=pairs,
            chains=chains,
            repetitions=int(eval_repetitions),
            tasks=tasks,
            versions=versions,
            diagnostics=diagnostics,
            learning_source=learning_source,
            mutable=mutable,
            updates=updates,
        )
    elif study_kind == "rsi":
        cells = _build_rsi_cells(
            rsi=rsi,
            chains=chains,
            tasks=tasks,
            versions=versions,
            diagnostics=diagnostics,
            learning_source=learning_source,
            mutable=mutable,
            updates=updates,
        )
    elif study_kind == "retention":
        cells, retention_norm = _build_retention_cells(
            retention=retention_raw,
            tasks=tasks,
            versions=versions,
            aliases=aliases,
        )
        retention_raw = retention_norm
    else:
        cells, growth_norm = _build_growth_cells(
            growth=growth_raw,
            tasks=tasks,
            versions=versions,
            aliases=aliases,
        )
        growth_raw = growth_norm
    _validate_cells_and_updates(cells, updates, versions=versions)
    for update in updates:
        if update.get("source") != learning_source:
            raise PlanValidationError(
                f"update {update['update_id']} source differs from plan learning_source"
            )
    _effective_max_gain(budget, cells)
    seed_secret = loaded.get("seed_secret")
    if seed_secret is not None and type(seed_secret) is not str:
        raise PlanValidationError("seed_secret must be a string")
    cells, seed_master = assign_input_commitments(
        cells,
        tasks=tasks,
        plan_id=plan_id,
        seed_secret=seed_secret,
    )
    for cell in cells:
        PlannedCell.model_validate(cell)
    exposure_candidate = loaded.get("exposure")
    exposure_raw: Mapping[str, Any] = (
        dict(exposure_candidate) if isinstance(exposure_candidate, Mapping) else {}
    )
    screening_id = safe_identifier(
        str(get_alias(exposure_raw, ("screening_id",), get_alias(loaded, ("screening_id",), plan_id))),
        "screening_id",
    )
    exposure_caps = {source["source_id"]: int(source["exposure_cap"]) for source in sources}
    prior_usage = {
        source["source_id"]: int(source.get("prior_usage", 0)) for source in sources
    }
    ledger_raw = ledger_path or get_alias(
        exposure_raw, ("ledger_path", "ledger"), loaded.get("exposure_ledger")
    )
    if ledger_raw is not None:
        ledger_path = Path(ledger_raw)
        if not ledger_path.is_absolute():
            ledger_path = (base_dir / ledger_path).resolve()
        try:
            validate_exposure(
                ledger_path,
                screening_id,
                exposure_caps,
                prior_usage={
                    group: used for group, used in prior_usage.items() if used
                },
            )
        except (ExposureLimitError, ExposureConflictError) as exc:
            raise PlanValidationError(str(exc)) from exc
    elif any(used >= exposure_caps[group] for group, used in prior_usage.items()):
        raise PlanValidationError("a protected source group is already exhausted")
    authorization = _normalize_authorization(
        loaded,
        versions=versions,
        aliases=aliases,
        study_kind=study_kind,
        retention_role=retention_raw.get("candidate_role") if isinstance(retention_raw, Mapping) else None,
        growth_parent=growth_raw.get("parent_role") if isinstance(growth_raw, Mapping) else None,
    )
    planned = {
        "cells": len(cells),
        "sessions": len(cells),
        "session_seconds": sum(float(cell["timeout_sec"]) for cell in cells),
        "diagnostic_cells": sum(
            1 for cell in cells if str(cell.get("scoring_scope", "")).startswith("diagnostic")
        ),
        "updates": len(updates),
        "phases": _count_by(cells, "phase"),
        "roles": _count_by(cells, "role"),
        "source_groups": sorted(exposure_caps),
    }
    semantic = {
        "schema_version": PLAN_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "plan_id": plan_id,
        "source_schema": str(schema_raw),
        "study_kind": study_kind,
        "capability_level": capability_level,
        "purpose": purpose,
        "host": host,
        "evidence_kind": evidence_kind,
        "learning_source": learning_source,
        "base_knowledge": normalize_base_knowledge(loaded),
        "execution": _normalize_execution(
            loaded,
            repo=repo,
            base_dir=base_dir,
            protected_roots=tuple(
                Path(str(locator["root"])).resolve()
                for locator in task_runtime.values()
                if isinstance(locator, Mapping) and locator.get("root")
            ),
        ),
        "mutable_components": mutable,
        "model": loaded.get("model"),
        "target": loaded.get("target"),
        "arms": loaded.get("arms"),
        "primary_metric": loaded.get("primary_metric"),
        "budget": budget,
        "chains": chains,
        "eval_repetitions": eval_repetitions,
        "learning_seed_mode": "provided" if seed_secret is not None else "development_derived",
        "tasks": tasks,
        "pairs": pairs,
        "rsi": rsi,
        "retention": retention_raw if study_kind == "retention" else None,
        "growth": growth_raw if study_kind == "growth" else None,
        "diagnostics": diagnostics,
        "sources": sources,
        "exposure": {
            "screening_id": screening_id,
            "caps": exposure_caps,
            "planned_uses": {group: 1 for group in exposure_caps},
            "prior_usage": prior_usage,
        },
        "scoring": scoring,
        "versions": versions,
        "version_aliases": aliases,
        "updates": updates,
        "cells": cells,
        "authorization": authorization,
        "planned_summary": planned,
    }
    digest = canonical_digest(semantic)
    plan = dict(semantic)
    plan["plan_sha256"] = digest
    plan["plan_digest"] = digest
    plan["created_at"] = now_utc()
    plan["runtime"] = {
        "repo": str(repo),
        "base_dir": str(base_dir),
        "task_locations": task_runtime,
        "instructions": instructions,
        "version_sources": version_sources,
        "exposure_ledger_path": str(ledger_path) if ledger_path is not None else None,
        "seed_master": seed_master,
    }
    verify_plan_digest(plan)
    return dict(plan)


def _count_by(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def write_plan(plan: Mapping[str, Any], output: Path) -> Path:
    """Write a frozen plan without overwriting any existing file or directory."""
    verify_plan_digest(plan)
    destination = Path(output)
    if destination.suffix.lower() == ".json":
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"plan output already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, plan, exclusive=True)
        return destination
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"plan output already exists: {destination}")
    ensure_private_directory(destination, exclusive=True)
    plan_path = destination / "plan.json"
    write_json(plan_path, plan, exclusive=True)
    return plan_path


def plan_path(path: Path) -> Path:
    """Resolve a plan file or a directory containing plan.json."""
    path = Path(path)
    if path.is_dir():
        for name in ("plan.json", "evolution_plan.json"):
            candidate = path / name
            if candidate.is_file():
                return candidate
        candidates = sorted(item for item in path.glob("*.json") if item.is_file())
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(f"no unambiguous plan file under {path}")
    if not path.is_file():
        raise FileNotFoundError(f"plan file not found: {path}")
    return path


def load_plan(path: Path) -> dict[str, Any]:
    """Load a plan file or directory and verify its frozen digest."""
    source = plan_path(path)
    plan = read_json(source)
    verify_plan_digest(plan)
    if plan.get("schema_version") != PLAN_SCHEMA:
        raise PlanValidationError("unsupported frozen plan schema")
    return dict(plan)


def load_plan_config(
    config_path: Path,
    *,
    repo: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Build a plan directly from a configuration file."""
    path = Path(config_path).resolve()
    return build_evolution_plan(
        path,
        repo=repo,
        base_dir=path.parent,
        ledger_path=ledger_path,
    )


__all__ = [
    "ISOLATION_SCHEMA",
    "PLAN_SCHEMA",
    "PROTOCOL_VERSION",
    "EvolutionPlan",
    "EvolutionReceipt",
    "PlanValidationError",
    "ResearchSnapshot",
    "StudyReport",
    "TaskBinding",
    "UpdateReceipt",
    "CellBinding",
    "build_evolution_plan",
    "load_plan",
    "load_plan_config",
    "plan_path",
    "plan_semantic_digest",
    "verify_plan_digest",
    "write_plan",
]
