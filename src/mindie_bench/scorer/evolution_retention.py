"""Retention and product-growth evidence with explicit adjudication.

[Role] Recompute per-reference retention, per-domain worst cases, continuous
metric regressions and business-weighted Product Gain from qualified cells.
[Invariants] Missing or pending evidence never becomes CLEAR; confirmed
critical/quality/performance losses BLOCK even when net gains are positive;
growth does not offset a retention failure.
[Timeouts & Locks] Pure in-memory arithmetic over caller-loaded evidence.
[Side-Effect Policy] Read-only scoring; no selection mutation or model calls.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean, median
from typing import Any

from mindie_bench.scorer.evolution_evidence import (
    _reconfirmed,
    receipt_metric_value,
)
from mindie_bench.scorer.evolution_metrics import (
    outcome_label,
    pair_counts,
    product_gain,
    ratio,
)


def _canonical_role(plan: Mapping[str, Any], role: str) -> str:
    aliases = plan.get("version_aliases") or {}
    return str(aliases.get(role, role))


def _cell_lookup(plan: Mapping[str, Any]) -> dict[tuple[str, str, int], str]:
    return {
        (cell["task_id"], cell["version_role"], cell["repetition"]): cell["cell_id"]
        for cell in plan["cells"]
    }


def _outcome(
    evidence: Mapping[str, Any],
    lookup: Mapping[tuple[str, str, int], str],
    task_id: str,
    role: str,
    repetition: int,
) -> dict[str, Any]:
    cell_id = lookup.get((task_id, role, repetition))
    if cell_id is None:
        return {
            "present": False,
            "eligible": False,
            "business_pass": None,  # nosec B105 - nullable outcome field, not a secret
            "business_valid": False,
            "terminal_status": None,
            "plan_status": "planned",
            "isolation_status": "pending",
            "receipt": None,
            "reasons": ["planned_cell_missing"],
        }
    info = evidence["cell_infos"][cell_id]
    return {
        "present": info["present"],
        "eligible": info["eligible"],
        "business_pass": info["business_pass"],
        "business_valid": info["business_valid"],
        "terminal_status": info.get("terminal_status"),
        "plan_status": info.get("plan_status"),
        "isolation_status": info.get("isolation_status"),
        "reasons": list(info["reasons"]),
        "revoked": info.get("revoked", False),
        "receipt": info.get("receipt"),
        "cell_id": cell_id,
    }


def _rates(counts: Mapping[str, int], planned_pairs: int) -> dict[str, Any]:
    total = int(counts.get("N", counts["W"] + counts["L"] + counts["P"] + counts["F"]))
    old_success = counts["P"] + counts["L"]
    return {
        "W": counts["W"],
        "L": counts["L"],
        "P": counts["P"],
        "F": counts["F"],
        "counts": {
            "W": counts["W"],
            "L": counts["L"],
            "P": counts["P"],
            "F": counts["F"],
            "N": total,
        },
        "planned_pairs": planned_pairs,
        "N": total,
        "old_success_items": old_success,
        "regression_rate": ratio(counts["L"], total),
        "retention_rate": ratio(counts["P"], old_success),
        "loss_rate": ratio(counts["L"], old_success),
        "comparable_coverage": ratio(total, planned_pairs) if planned_pairs else None,
    }


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return None
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    # Normal quantile approximation sufficient for deterministic review bounds.
    z = math.sqrt(2.0) * _erfinv(confidence)
    phat = successes / total
    denom = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _erfinv(x: float) -> float:
    """Deterministic rational approximation to erf^{-1} for 0 < x < 1."""
    # Winitzki approximation, refined by one Newton step on math.erf.
    a = 0.147
    ln = math.log(1 - x * x)
    term = 2 / (math.pi * a) + ln / 2
    y = math.copysign(math.sqrt(max(0.0, math.sqrt(term * term - ln / a) - term)), x)
    for _ in range(3):
        error = math.erf(y) - x
        derivative = 2 / math.sqrt(math.pi) * math.exp(-y * y)
        if derivative:
            y -= error / derivative
    return y


def _metric_regression(
    reference: float, candidate: float, direction: str
) -> float | None:
    if direction == "higher_better":
        if reference <= 0:
            return None
        return 1.0 - candidate / reference
    if direction == "lower_better":
        if reference <= 0:
            return None
        return candidate / reference - 1.0
    if direction == "absolute_error":
        return candidate - reference
    raise ValueError(f"unknown continuous metric direction: {direction}")


def evaluate_continuous_metric(
    *,
    samples: Sequence[Mapping[str, Any]],
    direction: str,
    tolerance: float,
    aggregation: str = "mean",
    rechecks: int = 1,
) -> dict[str, Any]:
    """Aggregate measured regression values and classify confirmation state."""
    regressions = []
    over_samples = []
    incomparable = 0
    for sample in samples:
        reference = sample.get("reference")
        candidate = sample.get("candidate")
        if (
            isinstance(reference, (int, float))
            and not isinstance(reference, bool)
            and isinstance(candidate, (int, float))
            and not isinstance(candidate, bool)
        ):
            regression = _metric_regression(float(reference), float(candidate), direction)
            if regression is None:
                incomparable += 1
            else:
                regressions.append(regression)
                if regression > tolerance:
                    over_samples.append(bool(sample.get("reconfirmed")))
        else:
            incomparable += 1
    if not regressions:
        return {
            "observed": 0,
            "incomparable": incomparable,
            "value": None,
            "over_limit": False,
            "confirmed": False,
            "status": "incomplete",
            "reason": "continuous_metric_missing",
        }
    value = median(regressions) if aggregation == "median" else mean(regressions)
    over_limit = value > tolerance
    confirmed_all = bool(over_samples) and all(over_samples)
    confirmed = over_limit and confirmed_all
    if not over_limit:
        status = "pass"
        reason = None
    elif confirmed or rechecks <= 0:
        status = "block"
        reason = "continuous_regression_confirmed"
    else:
        status = "hold"
        reason = "continuous_regression_awaiting_recheck"
    return {
        "observed": len(regressions),
        "incomparable": incomparable,
        "value": value,
        "over_limit": over_limit,
        "confirmed": confirmed,
        "status": status,
        "reason": reason,
        "samples": [float(item) for item in regressions],
    }


def _receipt_continuous_flags(
    receipt: Mapping[str, Any], metric_name: str
) -> bool:
    if _reconfirmed(receipt):
        return True
    flags = receipt.get("metric_rechecks")
    if isinstance(flags, Mapping):
        if flags.get(metric_name) is True:
            return True
    return False


def _evaluate_reference(
    *,
    plan: Mapping[str, Any],
    evidence: Mapping[str, Any],
    lookup: Mapping[tuple[str, str, int], str],
    domain: str,
    tasks: Sequence[str],
    repetitions: int,
    candidate_role: str,
    reference_role: str,
    reference_name: str,
    metrics_spec: Sequence[Mapping[str, Any]],
    global_rechecks: int,
) -> dict[str, Any]:
    counts = {"W": 0, "L": 0, "P": 0, "F": 0}
    unverified: list[dict[str, Any]] = []
    missing_reasons: dict[str, int] = {}
    metric_samples: dict[str, list[dict[str, Any]]] = {
        str(spec["metric"]): [] for spec in metrics_spec
    }
    loss_receipts: list[Mapping[str, Any]] = []
    planned = len(tasks) * repetitions
    for task_id in tasks:
        for rep in range(1, repetitions + 1):
            candidate = _outcome(evidence, lookup, task_id, candidate_role, rep)
            reference = _outcome(evidence, lookup, task_id, reference_role, rep)
            if candidate["eligible"] and reference["eligible"]:
                label = outcome_label(reference["business_pass"], candidate["business_pass"])
                counts[label] += 1
                if label == "L" and isinstance(candidate.get("receipt"), Mapping):
                    loss_receipts.append(candidate["receipt"])
                candidate_receipt = candidate.get("receipt")
                reference_receipt = reference.get("receipt")
                if isinstance(candidate_receipt, Mapping) and isinstance(reference_receipt, Mapping):
                    for spec in metrics_spec:
                        name = str(spec["metric"])
                        metric_samples[name].append(
                            {
                                "reference": receipt_metric_value(reference_receipt, name),
                                "candidate": receipt_metric_value(candidate_receipt, name),
                                "reconfirmed": _receipt_continuous_flags(candidate_receipt, name),
                                "task_id": task_id,
                                "repetition": rep,
                            }
                        )
            else:
                reason = "candidate:" + ",".join(candidate["reasons"][:2] or ["unavailable"])
                if not candidate["present"]:
                    reason = "candidate:missing"
                if not reference["eligible"]:
                    reason += "|reference:" + ",".join(reference["reasons"][:2] or ["unavailable"])
                missing_reasons[reason] = missing_reasons.get(reason, 0) + 1
                if (
                    reference["eligible"]
                    and reference["business_pass"] is True
                    and not (
                        candidate["eligible"] and candidate["business_pass"] is False
                    )
                ):
                    unverified.append(
                        {
                            "task_id": task_id,
                            "repetition": rep,
                            "reason": ",".join(candidate["reasons"]) or "unavailable",
                        }
                    )
    rates = _rates(counts, planned)
    loss_reconfirmed = bool(loss_receipts) and all(
        _reconfirmed(receipt) for receipt in loss_receipts
    )
    continuous: dict[str, Any] = {}
    for spec in metrics_spec:
        name = str(spec["metric"])
        samples = metric_samples[name]
        result = evaluate_continuous_metric(
            samples=samples,
            direction=str(spec["direction"]),
            tolerance=float(spec["tolerance"]),
            aggregation=str(spec.get("aggregation", "mean")),
            rechecks=int(spec.get("rechecks", min(global_rechecks, 1))),
        )
        expected = planned
        result["expected"] = expected
        result["missing"] = max(0, expected - int(result["observed"]))
        result["unit"] = spec.get("unit")
        result["tolerance"] = spec["tolerance"]
        result["direction"] = spec["direction"]
        result["aggregation"] = spec.get("aggregation", "mean")
        if result["observed"] == 0 and expected > 0:
            result["status"] = "hold"
            result["reason"] = "continuous_metric_missing"
        elif result["status"] == "pass" and (
            result["observed"] < expected or int(result["incomparable"]) > 0
        ):
            result["status"] = "hold"
            result["reason"] = "continuous_metric_incomplete"
        continuous[name] = result
    return {
        "reference": reference_name,
        "reference_role": reference_role,
        **rates,
        "missing_reasons": missing_reasons,
        "unverified_original_successes": unverified,
        "unverified_original_success_count": len(unverified),
        "loss_reconfirmed": loss_reconfirmed,
        "continuous": continuous,
    }


def _combine_reference_results(
    results: Sequence[Mapping[str, Any]], planned_pairs: int
) -> dict[str, Any]:
    total = {"W": 0, "L": 0, "P": 0, "F": 0}
    for result in results:
        for key in total:
            total[key] += int(result["counts"][key])
    combined = _rates(total, planned_pairs)
    combined["domains"] = {
        str(result.get("domain")): {
            "counts": result["counts"],
            "N": result["N"],
            "old_success_items": result["old_success_items"],
            "regression_rate": result["regression_rate"],
            "retention_rate": result["retention_rate"],
            "loss_rate": result["loss_rate"],
            "comparable_coverage": result["comparable_coverage"],
            "planned_pairs": result["planned_pairs"],
        }
        for result in results
    }
    combined["unverified_original_successes"] = [
        item
        for result in results
        for item in result["unverified_original_successes"]
    ]
    combined["unverified_original_success_count"] = len(
        combined["unverified_original_successes"]
    )
    loss_domains = [result for result in results if result["L"] > 0]
    combined["loss_reconfirmed"] = bool(loss_domains) and all(
        bool(result.get("loss_reconfirmed")) for result in loss_domains
    )
    return combined


def evaluate_retention(
    plan: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Adjudicate candidate retention against parent and domain anchors."""
    retention = plan.get("retention") or {}
    thresholds = retention.get("thresholds") or {}
    domains = retention.get("domains") or {}
    tasks = retention.get("tasks") or []
    repetitions = int(retention.get("repetitions") or 1)
    candidate_role = _canonical_role(plan, str(retention.get("candidate_role")))
    parent_role = _canonical_role(plan, str(retention.get("parent_role")))
    if candidate_role == parent_role:
        raise ValueError("retention candidate and parent roles must differ")
    metrics_spec = list(retention.get("continuous_metrics") or [])
    global_rechecks = int(thresholds.get("rechecks", 1))
    lookup = _cell_lookup(plan)
    block_reasons: list[str] = []
    hold_reasons: list[str] = []
    warnings: list[str] = []
    domain_task_map: dict[str, str] = {}
    for domain, spec in sorted(domains.items()):
        domain_tasks = list(spec.get("tasks") or [])
        if not domain_tasks:
            raise ValueError(f"retention domain has no planned tasks: {domain}")
        anchor_role = _canonical_role(plan, str(spec.get("anchor_role")))
        if not spec.get("absolute_only") and anchor_role == candidate_role:
            raise ValueError("retention candidate and anchor roles must differ")
        for task_id in domain_tasks:
            if task_id in domain_task_map:
                raise ValueError(f"retention task belongs to multiple domains: {task_id}")
            domain_task_map[task_id] = domain
            task_meta = plan["tasks"].get(task_id)
            if not isinstance(task_meta, Mapping):
                raise ValueError(f"retention task is missing from plan: {task_id}")
            declared_domain = task_meta.get("domain")
            if declared_domain is not None and str(declared_domain) != domain:
                raise ValueError(f"retention task domain differs from plan: {task_id}")
    for task_id in tasks:
        if task_id not in domain_task_map:
            raise ValueError(f"retention task has no domain assignment: {task_id}")

    # Isolation and revocation are independent of business outcomes.
    for cell in plan["cells"]:
        if cell.get("scoring_scope") != "retention":
            continue
        info = evidence["cell_infos"][cell["cell_id"]]
        if info.get("revoked"):
            block_reasons.append(f"revoked_evidence:{cell['cell_id']}")
        if info.get("isolation_status") == "invalid":
            block_reasons.append(f"isolation_invalid:{cell['cell_id']}")
        elif info.get("isolation_status") == "pending" and info["present"]:
            hold_reasons.append(f"isolation_pending:{cell['cell_id']}")
        if info["present"] and info.get("terminal_status") in {"infra_failed", "unknown"}:
            hold_reasons.append(f"infrastructure_or_unknown:{cell['cell_id']}")

    by_reference: dict[str, list[dict[str, Any]]] = {"parent": [], "anchor": []}
    by_domain: dict[str, dict[str, Any]] = {}
    absolute_domains: dict[str, Any] = {}
    anchor_domain_results: list[dict[str, Any]] = []
    parent_domain_results: list[dict[str, Any]] = []
    overall_unverified: list[dict[str, Any]] = []
    parent_planned_total = 0
    anchor_planned_total = 0
    for domain, spec in sorted(domains.items()):
        domain_tasks = list(spec.get("tasks") or [])
        if not domain_tasks:
            continue
        anchor_role = _canonical_role(plan, str(spec.get("anchor_role")))
        absolute_only = bool(spec.get("absolute_only"))
        domain_reports: dict[str, Any] = {
            "candidate_role": candidate_role,
            "parent_role": parent_role,
            "anchor_role": anchor_role,
            "absolute_only": absolute_only,
            "tasks": domain_tasks,
        }
        if absolute_only:
            standard = spec.get("absolute_standard") or {}
            min_pass_rate = standard.get("min_pass_rate")
            if min_pass_rate is None:
                min_pass_rate = standard.get("pass_rate", 1.0)
            if isinstance(min_pass_rate, bool) or not isinstance(min_pass_rate, (int, float)):
                raise ValueError("absolute standard min_pass_rate must be numeric")
            expected_cells = len(domain_tasks) * repetitions
            valid_outcomes = []
            missing = 0
            for task_id in domain_tasks:
                for rep in range(1, repetitions + 1):
                    outcome = _outcome(evidence, lookup, task_id, candidate_role, rep)
                    if outcome["eligible"]:
                        valid_outcomes.append(bool(outcome["business_pass"]))
                    else:
                        missing += 1
            pass_count = sum(valid_outcomes)
            observed = len(valid_outcomes)
            pass_rate = ratio(pass_count, observed) if observed else None
            if observed < expected_cells or observed == 0:
                status = "hold"
                hold_reasons.append(f"absolute_domain_incomplete:{domain}")
            elif pass_rate is not None and pass_rate < float(min_pass_rate):
                status = "block"
                block_reasons.append(f"absolute_domain_failed:{domain}")
            else:
                status = "clear"
            absolute_domains[domain] = {
                "status": status,
                "expected": expected_cells,
                "observed": observed,
                "missing": missing,
                "pass_count": pass_count,
                "pass_rate": pass_rate,
                "min_pass_rate": float(min_pass_rate),
                "standard": dict(standard),
                "introduced_version": spec.get("introduced_version"),
                "approved": spec.get("approved"),
            }
            domain_reports["absolute"] = absolute_domains[domain]
            by_domain[domain] = domain_reports
            continue
        parent_result = _evaluate_reference(
            plan=plan,
            evidence=evidence,
            lookup=lookup,
            domain=domain,
            tasks=domain_tasks,
            repetitions=repetitions,
            candidate_role=candidate_role,
            reference_role=parent_role,
            reference_name="parent",
            metrics_spec=metrics_spec,
            global_rechecks=global_rechecks,
        )
        parent_result["domain"] = domain
        parent_domain_results.append(parent_result)
        parent_planned_total += parent_result["planned_pairs"]
        by_reference["parent"].append(parent_result)
        domain_reports["parent"] = parent_result
        anchor_result = _evaluate_reference(
            plan=plan,
            evidence=evidence,
            lookup=lookup,
            domain=domain,
            tasks=domain_tasks,
            repetitions=repetitions,
            candidate_role=candidate_role,
            reference_role=anchor_role,
            reference_name="anchor",
            metrics_spec=metrics_spec,
            global_rechecks=global_rechecks,
        )
        anchor_result["domain"] = domain
        anchor_domain_results.append(anchor_result)
        anchor_planned_total += anchor_result["planned_pairs"]
        by_reference["anchor"].append(anchor_result)
        domain_reports["anchor"] = anchor_result
        by_domain[domain] = domain_reports
    parent_overall = _combine_reference_results(by_reference["parent"], parent_planned_total)
    anchor_overall = _combine_reference_results(by_reference["anchor"], anchor_planned_total)
    for ref_name, overall in (("parent", parent_overall), ("anchor", anchor_overall)):
        if not overall["unverified_original_successes"]:
            continue
        for item in overall["unverified_original_successes"]:
            overall_unverified.append({**item, "reference": ref_name})
    overall = {
        "parent": parent_overall,
        "anchor": anchor_overall,
        "anchor_excludes_absolute_only_domains": True,
    }
    worst_domain = None
    for domain, report in sorted(by_domain.items()):
        for ref_name in ("parent", "anchor"):
            result = report.get(ref_name)
            if not isinstance(result, Mapping):
                continue
            loss = result.get("loss_rate")
            if loss is None:
                continue
            candidate = {
                "domain": domain,
                "reference": ref_name,
                "loss_rate": loss,
                "retention_rate": result.get("retention_rate"),
                "sample_size": result.get("old_success_items", 0),
                "N": result.get("N", 0),
            }
            if worst_domain is None or float(loss) > float(worst_domain["loss_rate"]):
                worst_domain = candidate

    max_loss = float(thresholds.get("max_loss_rate", 0.0))
    max_regression = float(thresholds.get("max_regression_rate", max_loss))
    min_retention = float(thresholds.get("min_retention_rate", 1.0))
    min_coverage = float(thresholds.get("min_coverage", 1.0))
    min_sample = int(thresholds.get("min_sample", 1))
    require_all = bool(thresholds.get("require_all_comparable", True))
    enforce_bounds = bool(thresholds.get("enforce_confidence_bounds", False))
    confidence = float(thresholds.get("confidence", 0.95))

    def check_reference(name: str, result: dict[str, Any]) -> None:
        if result["N"] == 0:
            hold_reasons.append(f"zero_valid_pairs:{name}")
        if result["old_success_items"] == 0:
            hold_reasons.append(f"no_reference_successes:{name}")
        else:
            if result["old_success_items"] < min_sample:
                hold_reasons.append(f"sample_below_min:{name}")
            loss_rate = result["loss_rate"]
            regression_rate = result["regression_rate"]
            exceed_loss = loss_rate is not None and loss_rate > max_loss
            exceed_regression = regression_rate is not None and regression_rate > max_regression
            confirmed = bool(result.get("loss_reconfirmed"))
            loss_recorded = False
            if enforce_bounds and result["old_success_items"] > 0:
                interval = wilson_interval(result["L"], result["old_success_items"], confidence)
                if interval is not None:
                    lower, upper = interval
                    result["loss_interval"] = {
                        "low": lower,
                        "high": upper,
                        "confidence": confidence,
                    }
                    if upper <= max_loss and not exceed_regression:
                        exceed_loss = exceed_regression = False
                    elif lower > max_loss:
                        if confirmed:
                            block_reasons.append(f"loss_over_threshold_confirmed:{name}")
                        else:
                            hold_reasons.append(f"loss_over_threshold_awaiting_recheck:{name}")
                        loss_recorded = True
                    elif exceed_loss or exceed_regression:
                        hold_reasons.append(f"loss_interval_crosses_threshold:{name}")
                        loss_recorded = True
            if (exceed_loss or exceed_regression) and not loss_recorded:
                if confirmed:
                    block_reasons.append(f"loss_over_threshold_confirmed:{name}")
                else:
                    hold_reasons.append(f"loss_over_threshold_awaiting_recheck:{name}")
            retention_rate = result["retention_rate"]
            if retention_rate is not None and retention_rate < min_retention:
                if confirmed:
                    block_reasons.append(f"retention_below_threshold_confirmed:{name}")
                else:
                    hold_reasons.append(f"retention_below_threshold:{name}")
        coverage = result["comparable_coverage"]
        if coverage is not None and coverage < min_coverage:
            hold_reasons.append(f"coverage_below_required:{name}")
        if require_all and result["N"] < result["planned_pairs"]:
            hold_reasons.append(f"incomplete_comparability:{name}")
        if result["unverified_original_successes"]:
            hold_reasons.append(f"original_success_unverified:{name}")
        for metric_name, metric in sorted((result.get("continuous") or {}).items()):
            status = metric.get("status")
            if status == "block":
                block_reasons.append(f"continuous_regression_confirmed:{name}:{metric_name}")
            elif status == "hold":
                hold_reasons.append(
                    f"{metric.get('reason') or 'continuous_regression_hold'}:{name}:{metric_name}"
                )
            elif status == "incomplete":
                hold_reasons.append(f"continuous_metric_missing:{name}:{metric_name}")

    for result in by_reference["parent"]:
        check_reference(f"parent:{result['domain']}", result)
    for result in by_reference["anchor"]:
        check_reference(f"anchor:{result['domain']}", result)
    # Overall checks focus on combined reference/sample loss constraints.
    if parent_overall["old_success_items"] > 0:
        if parent_overall["loss_rate"] is not None and parent_overall["loss_rate"] > max_loss:
            if parent_overall.get("loss_reconfirmed"):
                block_reasons.append("loss_over_threshold_confirmed:parent_overall")
            else:
                hold_reasons.append("loss_over_threshold_awaiting_recheck:parent_overall")
        retention_rate = parent_overall.get("retention_rate")
        if retention_rate is not None and retention_rate < min_retention:
            if parent_overall.get("loss_reconfirmed"):
                block_reasons.append("retention_below_threshold_confirmed:parent_overall")
            else:
                hold_reasons.append("retention_below_threshold:parent_overall")
    if anchor_overall["old_success_items"] > 0:
        if anchor_overall["loss_rate"] is not None and anchor_overall["loss_rate"] > max_loss:
            if anchor_overall.get("loss_reconfirmed"):
                block_reasons.append("loss_over_threshold_confirmed:anchor_overall")
            else:
                hold_reasons.append("loss_over_threshold_awaiting_recheck:anchor_overall")
        retention_rate = anchor_overall.get("retention_rate")
        if retention_rate is not None and retention_rate < min_retention:
            if anchor_overall.get("loss_reconfirmed"):
                block_reasons.append("retention_below_threshold_confirmed:anchor_overall")
            else:
                hold_reasons.append("retention_below_threshold:anchor_overall")

    # Critical task confirmed failures and hard floors.
    critical_tasks = set(str(item) for item in (retention.get("critical_tasks") or []))
    for task_id, task in plan["tasks"].items():
        if task.get("critical"):
            critical_tasks.add(task_id)
    for domain, spec in (retention.get("domains") or {}).items():
        if spec.get("critical"):
            critical_tasks.update(spec.get("tasks") or [])
    critical_failures: list[dict[str, Any]] = []
    capability_gaps: list[str] = []
    for task_id in sorted(critical_tasks):
        if task_id not in tasks:
            continue
        for rep in range(1, repetitions + 1):
            candidate = _outcome(evidence, lookup, task_id, candidate_role, rep)
            parent_outcome = _outcome(evidence, lookup, task_id, parent_role, rep)
            if (
                candidate["business_valid"]
                and candidate["business_pass"] is False
                and candidate["isolation_status"] == "valid"
            ):
                gap = parent_outcome["business_valid"] and parent_outcome["business_pass"] is False
                critical_failures.append(
                    {
                        "task_id": task_id,
                        "repetition": rep,
                        "capability_gap": bool(gap),
                        "reason": candidate["reasons"],
                    }
                )
                if gap:
                    capability_gaps.append(task_id)
                block_reasons.append(f"critical_task_failed:{task_id}")
            elif not candidate["eligible"] or candidate["business_pass"] is None:
                hold_reasons.append(f"critical_task_unverified:{task_id}")
    hard_limits = retention.get("hard_limits") or {}
    hard_violations: list[str] = []
    for task_id in tasks:
        for rep in range(1, repetitions + 1):
            for role in {candidate_role}:
                outcome = _outcome(evidence, lookup, task_id, role, rep)
                receipt = outcome.get("receipt")
                if not isinstance(receipt, Mapping):
                    continue
                for key in (
                    "hard_budget_violated",
                    "quality_floor_violated",
                    "violates_hard_budget",
                    "violates_quality_floor",
                ):
                    if receipt.get(key) is True:
                        hard_violations.append(f"{task_id}:{key}")
                        block_reasons.append(f"hard_floor_violated:{task_id}:{key}")
                if isinstance(receipt.get("quality_ok"), bool) and receipt["quality_ok"] is False:
                    hard_violations.append(f"{task_id}:quality_ok")
                    block_reasons.append(f"quality_floor_violated:{task_id}:quality_ok")
                cost_raw = receipt.get("cost")
                cost: Mapping[str, Any] = (
                    dict(cost_raw) if isinstance(cost_raw, Mapping) else {}
                )
                for limit_key, cost_key in (
                    ("max_cost_usd", "cost_usd"),
                    ("max_wall_seconds", "wall_seconds"),
                    ("max_card_seconds", "card_seconds"),
                    ("max_tokens", "tokens"),
                ):
                    limit = hard_limits.get(limit_key)
                    value = cost.get(cost_key)
                    if (
                        isinstance(limit, (int, float))
                        and not isinstance(limit, bool)
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and value > limit
                    ):
                        hard_violations.append(f"{task_id}:{limit_key}")
                        block_reasons.append(f"hard_limit_exceeded:{task_id}:{limit_key}")
    if critical_failures and capability_gaps:
        hold_reasons = list(dict.fromkeys(hold_reasons))
    block_reasons = sorted(set(block_reasons))
    hold_reasons = sorted(set(hold_reasons))
    verdict = "BLOCK" if block_reasons else ("HOLD" if hold_reasons else "CLEAR")
    return {
        "verdict": verdict,
        "reasons": block_reasons if block_reasons else hold_reasons,
        "block_reasons": block_reasons,
        "hold_reasons": hold_reasons,
        "references": {
            "parent": parent_overall,
            "anchor": anchor_overall,
        },
        "by_reference": by_reference,
        "domains": by_domain,
        "absolute_domains": absolute_domains,
        "overall": overall,
        "worst_domain": worst_domain,
        "unverified_original_successes": overall_unverified,
        "critical": {
            "tasks": sorted(critical_tasks),
            "failures": critical_failures,
            "capability_gaps": sorted(set(capability_gaps)),
        },
        "hard_violations": sorted(set(hard_violations)),
        "thresholds": dict(thresholds),
        "candidate_role": candidate_role,
        "parent_role": parent_role,
        "warnings": warnings,
    }


def evaluate_growth(
    plan: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Evaluate business-weighted Product Gain on an independent growth set."""
    growth = plan.get("growth") or {}
    thresholds = (plan.get("scoring") or {}).get("thresholds") or {}
    scoring_families = (plan.get("scoring") or {}).get("families") or {}
    task_families = (plan.get("scoring") or {}).get("task_families") or {}
    min_gain = float(growth.get("min_gain", thresholds.get("min_gain", 0.05)))
    require_complete = bool(growth.get("require_complete", True))
    tasks = list(growth.get("tasks") or [])
    repetitions = int(growth.get("repetitions") or 1)
    candidate_role = _canonical_role(plan, str(growth.get("candidate_role")))
    parent_role = _canonical_role(plan, str(growth.get("parent_role")))
    if candidate_role == parent_role:
        raise ValueError("growth candidate and parent roles must differ")
    lookup = _cell_lookup(plan)
    pairs: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    planned_pairs = len(tasks) * repetitions
    rows: list[dict[str, Any]] = []
    for task_id in tasks:
        family = task_families.get(task_id) or plan["tasks"][task_id].get("scoring_family")
        for rep in range(1, repetitions + 1):
            candidate = _outcome(evidence, lookup, task_id, candidate_role, rep)
            parent = _outcome(evidence, lookup, task_id, parent_role, rep)
            if candidate["eligible"] and parent["eligible"]:
                label = outcome_label(parent["business_pass"], candidate["business_pass"])
                diff = float(int(candidate["business_pass"]) - int(parent["business_pass"]))
                pairs.append(
                    {
                        "family": family,
                        "task_id": task_id,
                        "chain_id": "default",
                        "repetition": rep,
                        "baseline_pass": parent["business_pass"],
                        "candidate_pass": candidate["business_pass"],
                        "outcome": label,
                        "diff": diff,
                    }
                )
                rows.append(
                    {
                        "family": family,
                        "task_id": task_id,
                        "chain_id": "default",
                        "repetition": rep,
                        "value": diff,
                    }
                )
            else:
                missing.append(
                    {
                        "task_id": task_id,
                        "repetition": rep,
                        "candidate": candidate["reasons"],
                        "parent": parent["reasons"],
                    }
                )
    counts = pair_counts(pairs)
    weighted = product_gain(rows, scoring_families)
    critical_tasks = set(growth.get("critical_tasks") or [])
    for task_id, task in plan["tasks"].items():
        if task.get("critical") and task_id in tasks:
            critical_tasks.add(task_id)
    critical_failures = []
    for task_id in sorted(critical_tasks):
        for rep in range(1, repetitions + 1):
            candidate = _outcome(evidence, lookup, task_id, candidate_role, rep)
            if candidate["business_valid"] and candidate["business_pass"] is False:
                critical_failures.append(
                    {"task_id": task_id, "repetition": rep, "reasons": candidate["reasons"]}
                )
    block_reasons: list[str] = []
    hold_reasons: list[str] = []
    if missing and require_complete:
        hold_reasons.append(f"incomplete_growth_pairs:{len(missing)}/{planned_pairs}")
    if weighted["product_gain"] is None:
        hold_reasons.append("missing_scoring_family_for_growth")
    if critical_failures:
        block_reasons.append("critical_task_failed")
    product = weighted["product_gain"]
    if not missing and not block_reasons and product is not None:
        if float(product) >= min_gain:
            status = "pass"
            passed = True
        else:
            status = "fail"
            passed = False
            block_reasons.append("below_min_gain")
    elif block_reasons:
        status = "fail"
        passed = False
    else:
        status = "hold"
        passed = False
    return {
        "status": status,
        "passed": passed,
        "product_gain": product,
        "product_gain_pp": None if product is None else float(product) * 100.0,
        "min_gain": min_gain,
        "min_gain_pp": min_gain * 100.0,
        "micro_gain": counts["micro_gain"],
        "counts": counts,
        "families": weighted["families"],
        "tasks": weighted["tasks"],
        "family_weights": dict(sorted(scoring_families.items())),
        "planned_pairs": planned_pairs,
        "valid_pairs": counts["N"],
        "coverage": ratio(int(counts["N"]), planned_pairs) if planned_pairs else None,
        "missing": missing,
        "critical_failures": critical_failures,
        "reasons": sorted(set(block_reasons + hold_reasons)),
        "block_reasons": sorted(set(block_reasons)),
        "hold_reasons": sorted(set(hold_reasons)),
        "candidate_role": candidate_role,
        "parent_role": parent_role,
        "require_complete": require_complete,
    }


def joint_retention_verdict(
    reports: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    required_benchmarks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Combine mandatory benchmark retention verdicts without averaging."""
    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(reports, Mapping):
        for benchmark_id, report in reports.items():
            if not isinstance(report, Mapping):
                raise ValueError("retention report must be an object")
            normalized_id = str(benchmark_id)
            if not normalized_id:
                raise ValueError("retention report needs benchmark_id")
            for key in ("benchmark_id", "benchmark"):
                declared = report.get(key)
                if declared is not None and str(declared) != normalized_id:
                    raise ValueError("retention report benchmark identity mismatch")
            by_id[normalized_id] = dict(report)
    else:
        for report in reports:
            if not isinstance(report, Mapping):
                raise ValueError("retention report must be an object")
            benchmark_id = str(report.get("benchmark_id") or report.get("benchmark") or "")
            if not benchmark_id:
                raise ValueError("retention report needs benchmark_id")
            if benchmark_id in by_id:
                raise ValueError(
                    f"duplicate retention report for benchmark: {benchmark_id}"
                )
            by_id[benchmark_id] = dict(report)
    required = (
        list(required_benchmarks)
        if required_benchmarks is not None
        else sorted(
            benchmark_id
            for benchmark_id, report in by_id.items()
            if report.get("required", True)
        )
    )
    missing = [benchmark_id for benchmark_id in required if benchmark_id not in by_id]
    statuses: dict[str, str | None] = {}
    for benchmark_id, report in sorted(by_id.items()):
        verdict = report.get("verdict") or (
            report.get("retention", {}).get("verdict")
            if isinstance(report.get("retention"), Mapping)
            else None
        )
        statuses[benchmark_id] = str(verdict).upper() if verdict is not None else None
    block = [benchmark_id for benchmark_id, verdict in statuses.items() if verdict == "BLOCK"]
    hold = [benchmark_id for benchmark_id, verdict in statuses.items() if verdict == "HOLD"]
    invalid = [
        benchmark_id
        for benchmark_id, verdict in statuses.items()
        if benchmark_id in required and verdict not in {"CLEAR", "BLOCK", "HOLD"}
    ]
    if block:
        verdict = "BLOCK"
        reasons = [f"benchmark_block:{benchmark_id}" for benchmark_id in block]
    elif missing or hold or invalid:
        verdict = "HOLD"
        reasons = (
            [f"missing_required_benchmark:{benchmark_id}" for benchmark_id in missing]
            + [f"benchmark_hold:{benchmark_id}" for benchmark_id in hold]
            + [f"missing_verdict:{benchmark_id}" for benchmark_id in invalid]
        )
    else:
        verdict = "CLEAR"
        reasons = []
    return {
        "verdict": verdict,
        "reasons": reasons,
        "benchmark_verdicts": statuses,
        "required_benchmarks": required,
        "missing_benchmarks": missing,
    }


__all__ = [
    "evaluate_continuous_metric",
    "evaluate_growth",
    "evaluate_retention",
    "joint_retention_verdict",
    "wilson_interval",
]
