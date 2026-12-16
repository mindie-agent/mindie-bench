"""Recomputable paired-gain arithmetic for SI, RSI and product growth.

[Role] Pure aggregation over valid paired outcomes and four-version quartets.
[Invariants] Zero denominators return ``None``; micro, macro and business
weighted summaries are reported separately and never substituted for each
other; a missing pre-registered family makes the macro main score ``None``.
[Timeouts & Locks] Pure in-memory arithmetic.
[Side-Effect Policy] No I/O, model calls or verdict mutation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    """Return a ratio or ``None`` when the denominator is zero."""
    return numerator / denominator if denominator else None


def pp(value: float | None) -> float | None:
    """Convert a fraction to percentage points for display."""
    return None if value is None else value * 100.0


def outcome_label(baseline_pass: object, candidate_pass: object) -> str:
    """Classify one valid pair into W, L, P or F."""
    if type(baseline_pass) is not bool or type(candidate_pass) is not bool:
        raise ValueError("pair outcomes must be booleans")
    if not baseline_pass and candidate_pass:
        return "W"
    if baseline_pass and not candidate_pass:
        return "L"
    if baseline_pass and candidate_pass:
        return "P"
    return "F"


def pair_counts(pairs: Sequence[Mapping[str, object]]) -> dict[str, Any]:
    """Count W/L/P/F and compute paired rates and micro gain."""
    counts = {"W": 0, "L": 0, "P": 0, "F": 0}
    for row in pairs:
        label = outcome_label(row.get("baseline_pass"), row.get("candidate_pass"))
        counts[label] += 1
    total = sum(counts.values())
    return {
        **counts,
        "N": total,
        "new_pass_rate": ratio(counts["W"], total),
        "regression_rate": ratio(counts["L"], total),
        "micro_gain": ratio(counts["W"] - counts["L"], total),
        "net_passes": counts["W"] - counts["L"],
    }


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("metric values must be finite numbers")
    number = float(value)
    if number != number or abs(number) == float("inf"):
        raise ValueError("metric values must be finite numbers")
    return number


def hierarchy_mean(
    rows: Sequence[Mapping[str, object]],
    families: Mapping[str, float],
) -> dict[str, Any]:
    """Average repetitions within chain-task, tasks within chain, chains in family."""
    filtered = [
        row
        for row in rows
        if row.get("family") is not None
        and isinstance(row.get("value"), (int, float))
        and not isinstance(row.get("value"), bool)
    ]
    family_values: dict[str, float | None] = {}
    missing: list[str] = []
    for family in sorted(families):
        family_rows = [row for row in filtered if row.get("family") == family]
        if not family_rows:
            family_values[family] = None
            missing.append(family)
            continue
        per_chain: list[float] = []
        for chain in sorted({str(row.get("chain_id") or "") for row in family_rows}):
            chain_rows = [
                row for row in family_rows if str(row.get("chain_id") or "") == chain
            ]
            by_task: dict[str, list[float]] = {}
            for row in chain_rows:
                task = str(row["task_id"])
                by_task.setdefault(task, []).append(_number(row["value"]))
            task_means = [mean(values) for _, values in sorted(by_task.items())]
            per_chain.append(mean(task_means))
        family_values[family] = mean(per_chain) if per_chain else None
    values = [family_values[family] for family in sorted(families)]
    typed_values = [value for value in values if value is not None]
    main = (
        mean(typed_values)
        if len(typed_values) == len(values) and typed_values
        else None
    )
    return {
        "value": main,
        "families": family_values,
        "missing_families": missing,
        "family_count": len(families),
    }


def micro_average(rows: Sequence[Mapping[str, object]]) -> float | None:
    values = [
        _number(row["value"])
        for row in rows
        if row.get("value") is not None
        and not isinstance(row.get("value"), bool)
        and isinstance(row.get("value"), (int, float))
    ]
    return mean(values) if values else None


def macro_value(
    rows: Sequence[Mapping[str, object]],
    families: Mapping[str, float],
) -> dict[str, Any]:
    """Return macro mean plus the micro reference over the same rows."""
    hierarchical = hierarchy_mean(rows, families)
    return {
        **hierarchical,
        "micro": micro_average(rows),
    }


def paired_diff_rows(
    pairs: Sequence[Mapping[str, object]],
    *,
    value_key: str = "diff",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in pairs:
        value = row.get(value_key)
        if value is None:
            continue
        rows.append(
            {
                "family": row.get("family"),
                "task_id": row.get("task_id"),
                "chain_id": row.get("chain_id"),
                "repetition": row.get("repetition"),
                "value": value,
            }
        )
    return rows


def product_gain(
    rows: Sequence[Mapping[str, object]],
    family_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Compute task-equal, business-weighted Product Gain from paired values."""
    if not family_weights:
        raise ValueError("product gain requires positive family weights")
    total = sum(float(weight) for weight in family_weights.values())
    if abs(total - 1.0) > 1e-6 or any(float(weight) <= 0 for weight in family_weights.values()):
        raise ValueError("business weights must be positive and sum to 1")
    family_values: dict[str, float | None] = {}
    task_details: dict[str, dict[str, float]] = {}
    missing: list[str] = []
    for family in sorted(family_weights):
        family_rows = [row for row in rows if row.get("family") == family]
        if not family_rows:
            family_values[family] = None
            task_details[family] = {}
            missing.append(family)
            continue
        by_task: dict[str, list[float]] = {}
        for row in family_rows:
            by_task.setdefault(str(row["task_id"]), []).append(_number(row["value"]))
        task_means = {task: mean(values) for task, values in sorted(by_task.items())}
        task_details[family] = task_means
        family_values[family] = mean(task_means.values()) if task_means else None
    weighted: float | None = None
    if all(value is not None for value in family_values.values()):
        weighted = 0.0
        for family in family_weights:
            family_value = family_values[family]
            if family_value is not None:
                weighted += float(family_weights[family]) * family_value
    return {
        "product_gain": weighted,
        "families": family_values,
        "tasks": task_details,
        "missing_families": missing,
        "micro": micro_average(rows),
    }


def compute_si_metrics(
    pairs: Sequence[Mapping[str, object]],
    *,
    families: Mapping[str, float],
) -> dict[str, Any]:
    """Recompute SI paired counts, micro/macro gains and headroom-free rates."""
    records = []
    for row in pairs:
        baseline = row.get("baseline_pass")
        candidate = row.get("candidate_pass")
        if type(baseline) is not bool or type(candidate) is not bool:
            continue
        records.append(
            {
                "family": row.get("family"),
                "task_id": row.get("task_id"),
                "chain_id": row.get("chain_id"),
                "repetition": row.get("repetition"),
                "baseline_pass": baseline,
                "candidate_pass": candidate,
                "diff": float(int(candidate) - int(baseline)),
            }
        )
    counts = pair_counts(records)
    macro = macro_value(paired_diff_rows(records), families)
    paired_with_labels = []
    for row in records:
        label = outcome_label(row["baseline_pass"], row["candidate_pass"])
        paired_with_labels.append(
            {
                "family": row["family"],
                "task_id": row["task_id"],
                "chain_id": row["chain_id"],
                "repetition": row["repetition"],
                "outcome": label,
                "diff": row["diff"],
            }
        )
    return {
        "counts": counts,
        "micro_gain": counts["micro_gain"],
        "macro_gain": macro["value"],
        "families": macro["families"],
        "missing_families": macro["missing_families"],
        "new_pass_rate": counts["new_pass_rate"],
        "regression_rate": counts["regression_rate"],
        "pairs": paired_with_labels,
    }


def compute_rsi_metrics(
    quartets: Sequence[Mapping[str, object]],
    *,
    families: Mapping[str, float],
) -> dict[str, Any]:
    """Recompute four-version gains and headroom from complete quartets."""
    complete: list[dict[str, Any]] = []
    for row in quartets:
        scores = {}
        valid = True
        for role in ("V0", "V1", "V2_exp", "V2_control"):
            value = row.get(role)
            if type(value) is not bool:
                valid = False
                break
            scores[role] = int(value)
        if not valid:
            continue
        delta_1 = scores["V2_exp"] - scores["V1"]
        delta_0 = scores["V2_control"] - scores["V0"]
        first_round = scores["V1"] - scores["V0"]
        complete.append(
            {
                "family": row.get("family"),
                "task_id": row.get("task_id"),
                "chain_id": row.get("chain_id"),
                "repetition": row.get("repetition"),
                "scores": scores,
                "first_round_gain": first_round,
                "delta_1": delta_1,
                "delta_0": delta_0,
                "delta_rsi": delta_1 - delta_0,
            }
        )
    version_means = {}
    for role in ("V0", "V1", "V2_exp", "V2_control"):
        values = [float(row["scores"][role]) for row in complete]
        version_means[role] = mean(values) if values else None
    metrics = {
        "first_round_gain": "first_round_gain",
        "delta_1": "delta_1",
        "delta_0": "delta_0",
        "delta_rsi": "delta_rsi",
    }
    per_metric: dict[str, dict[str, object]] = {}
    for name, key in metrics.items():
        rows = [
            {
                "family": row["family"],
                "task_id": row["task_id"],
                "chain_id": row["chain_id"],
                "repetition": row["repetition"],
                "value": row[key],
            }
            for row in complete
        ]
        macro = macro_value(rows, families)
        per_metric[name] = {
            "macro": macro["value"],
            "micro": macro["micro"],
            "families": macro["families"],
            "missing_families": macro["missing_families"],
        }
    exp_ratios = []
    control_ratios = []
    ratio_diffs = []
    for row in complete:
        scores = row["scores"]
        exp_start = int(scores["V1"])
        control_start = int(scores["V0"])
        exp_ratio = (
            (int(scores["V2_exp"]) - exp_start) / (1 - exp_start)
            if exp_start < 1
            else None
        )
        control_ratio = (
            (int(scores["V2_control"]) - control_start) / (1 - control_start)
            if control_start < 1
            else None
        )
        if exp_ratio is not None:
            exp_ratios.append(exp_ratio)
        if control_ratio is not None:
            control_ratios.append(control_ratio)
        if exp_ratio is not None and control_ratio is not None:
            ratio_diffs.append(exp_ratio - control_ratio)
    return {
        "complete_quartets": len(complete),
        "version_means": version_means,
        "first_round_gain": per_metric["first_round_gain"]["macro"],
        "delta_1": per_metric["delta_1"]["macro"],
        "delta_0": per_metric["delta_0"]["macro"],
        "delta_rsi": per_metric["delta_rsi"]["macro"],
        "micro": {
            "first_round_gain": per_metric["first_round_gain"]["micro"],
            "delta_1": per_metric["delta_1"]["micro"],
            "delta_0": per_metric["delta_0"]["micro"],
            "delta_rsi": per_metric["delta_rsi"]["micro"],
        },
        "macro": per_metric,
        "headroom": {
            "experimental_mean": mean(exp_ratios) if exp_ratios else None,
            "control_mean": mean(control_ratios) if control_ratios else None,
            "difference": mean(ratio_diffs) if ratio_diffs else None,
            "observed_quartets": len(ratio_diffs),
        },
        "quartets": complete,
    }


__all__ = [
    "compute_rsi_metrics",
    "compute_si_metrics",
    "hierarchy_mean",
    "macro_value",
    "micro_average",
    "outcome_label",
    "pair_counts",
    "paired_diff_rows",
    "pp",
    "product_gain",
    "ratio",
]
