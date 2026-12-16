"""Normalisation helpers for frozen evolution plans.

[Role] Turn declarative JSON/TOML study configuration into deterministic task,
source, scoring and version bindings without dispatching any work.
[Invariants] Absolute workspace paths, timestamps and output locations never
enter the semantic plan digest. Unresolved sources and cross-purpose overlap
fail closed.
[Timeouts & Locks] Bounded local reads; no model, network or hardware calls.
[Side-Effect Policy] Read-only; the caller writes plan artifacts exclusively.
"""

from __future__ import annotations

import hashlib
import math
import re
import shlex
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from mindie_bench.evaluation.evolution_protocol import (
    canonical_digest,
    is_digest,
    load_document,
    manifest_digest,
    normalize_experience,
    normalize_manifest,
    safe_identifier,
    sha256_bytes,
    snapshot_payload,
)
from mindie_bench.io import digest, sha256_file

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_TASK_REL = re.compile(r"^(performance|optimization|transfer|field)/[a-z][a-z0-9-]+$")
_PURPOSE_ALIASES = {
    "dev": "development",
    "development": "development",
    "pilot": "development",
    "research": "research",
    "exploratory": "research",
    "confirmatory": "confirmatory",
    "production": "production",
    "product": "production",
    "release": "release",
    "product_growth": "product_growth",
    "retention": "retention",
}
_SOURCE_PURPOSE_ALIASES = {
    "seed": "learn",
    "learn": "learn",
    "learning": "learn",
    "train": "learn",
    "training": "learn",
    "selftest": "learn",
    "self_retest": "learn",
    "retest": "learn",
    "migration": "migration",
    "near": "migration",
    "validation": "migration",
    "eval": "migration",
    "blind": "migration",
    "heldout": "migration",
    "rsi_d1": "rsi_d1",
    "d1": "rsi_d1",
    "rsi_d2": "rsi_d2",
    "d2": "rsi_d2",
    "rsi_eval": "rsi_eval",
    "t_eval": "rsi_eval",
    "final_eval": "rsi_eval",
    "retention": "retention",
    "keep": "retention",
    "growth": "growth",
    "publish": "publish_holdout",
    "publish_holdout": "publish_holdout",
    "release_holdout": "publish_holdout",
    "diagnostic": "diagnostic",
    "diagnostics": "diagnostic",
}
_INTERVAL_CALIBRATION_ALIASES = ("interval_calibrated", "calibrated", "calibration")

IntervalCalibration = Literal["calibrated", "uncalibrated", "conflict", "invalid"]


class PlanValidationError(ValueError):
    """Raised when a study configuration cannot be frozen safely."""


def get_alias(data: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    """Return the first present, non-None alias value."""
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return default


def interval_calibration_state(*scopes: Mapping[str, object]) -> IntervalCalibration:
    """Classify the interval-calibration declaration of a study plan.

    A missing, ``null`` or empty-object declaration states nothing, so the plan
    is uncalibrated (RFC 8.1). Only a stated boolean ``true`` declares a
    calibrated interval, and every stated alias must agree.

    Args:
        scopes: Mappings searched in order for the ``interval_calibrated``,
            ``calibrated`` and ``calibration`` aliases.

    Returns:
        ``calibrated`` when all stated aliases are ``true``; ``uncalibrated``
        when nothing is stated or all stated aliases are ``false``; ``conflict``
        when stated aliases disagree; ``invalid`` when a stated value is neither
        a boolean nor an object with a boolean ``calibrated`` entry.
    """
    stated: set[bool] = set()
    for scope in scopes:
        for alias in _INTERVAL_CALIBRATION_ALIASES:
            if alias not in scope:
                continue
            value = scope[alias]
            if isinstance(value, Mapping):
                value = value.get("calibrated")
            if value is None:
                continue
            if type(value) is not bool:
                return "invalid"
            stated.add(value)
    if len(stated) > 1:
        return "conflict"
    return "calibrated" if True in stated else "uncalibrated"


def diagnostic_enabled(value: object) -> bool:
    """Return whether one diagnostics entry is enabled."""
    if isinstance(value, Mapping):
        if not value:
            return False
        return bool(value.get("enabled", True))
    return bool(value)


def canonical_purpose(value: object, default: str = "development") -> str:
    """Normalise a study purpose label."""
    text = str(value or default).strip().lower()
    return _PURPOSE_ALIASES.get(text, text)


def canonical_source_purpose(value: object) -> str:
    """Normalise a source usage purpose to the isolation group."""
    text = str(value).strip().lower()
    if text not in _SOURCE_PURPOSE_ALIASES:
        raise PlanValidationError(f"unknown source purpose: {value!r}")
    return _SOURCE_PURPOSE_ALIASES[text]


def safe_task_id(value: object) -> str:
    """Validate a task identifier."""
    if type(value) is not str or not _TASK_ID.fullmatch(value):
        raise PlanValidationError(f"invalid task identifier: {value!r}")
    return value


def _normalize_chain_ids(raw: object) -> list[str]:
    if raw is None:
        return ["chain-01"]
    if type(raw) is int:
        if raw < 1 or raw > 1000:
            raise PlanValidationError("chain count must be between 1 and 1000")
        return [f"chain-{index:02d}" for index in range(1, raw + 1)]
    if not isinstance(raw, list) or not raw:
        raise PlanValidationError("chains must be a positive count or nonempty list")
    result: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            chain_id = get_alias(item, ("chain_id", "id", "name"))
        else:
            chain_id = item
        if type(chain_id) is not str or not chain_id:
            raise PlanValidationError("each chain needs a nonempty identifier")
        if chain_id in result:
            raise PlanValidationError(f"duplicate chain identifier: {chain_id}")
        result.append(safe_identifier(chain_id, "chain_id"))
    return result


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlanValidationError(f"{name} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise PlanValidationError(f"{name} must be a positive finite number")
    return number


def _first_number(values: Sequence[object], default: float) -> float:
    for value in values:
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PlanValidationError("expected a numeric scoring threshold")
            return float(value)
    return default


def _resolve_path(raw: str | Path, *, base_dir: Path, repo: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve()
    repo_candidate = (repo / candidate).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return (base_dir / candidate).resolve()


def _normalize_command(
    raw: object, *, repo: Path, base_dir: Path, task_root: Path
) -> tuple[list[str], list[str]]:
    if isinstance(raw, str):
        command = shlex.split(raw)
    elif isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        command = list(raw)
    else:
        raise PlanValidationError("judge_command must be a string or string list")
    if not command:
        raise PlanValidationError("judge_command cannot be empty")

    def logical(token: str) -> str:
        try:
            path = Path(token)
        except (OSError, ValueError):
            return token
        if not path.is_absolute() and not token.startswith("-"):
            for root in (repo, base_dir, task_root):
                candidate = root / path
                if candidate.exists():
                    path = candidate.resolve()
                    break
        if path.is_absolute():
            resolved = path.resolve()
            for prefix, marker in (
                (task_root.resolve(), "<task>"),
                (repo.resolve(), "<repo>"),
                (base_dir.resolve(), "<config>"),
            ):
                if resolved.is_relative_to(prefix):
                    return marker + "/" + resolved.relative_to(prefix).as_posix()
        return token

    return command, [logical(token) for token in command]


def _public_files(public_dir: Path) -> tuple[dict[str, str], dict[str, bytes]]:
    if not public_dir.is_dir():
        raise PlanValidationError(f"task public directory is missing: {public_dir.name}")
    hashes: dict[str, str] = {}
    bodies: dict[str, bytes] = {}
    for entry in sorted(public_dir.iterdir(), key=lambda path: path.name):
        if entry.name == "SERVER_NOTES.md" or entry.name.startswith("."):
            continue
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise PlanValidationError(f"public task file cannot be a symlink: {entry.name}")
        if not stat.S_ISREG(info.st_mode):
            continue
        raw = entry.read_bytes()
        if len(raw) > 1 << 20:
            raise PlanValidationError(f"public task file exceeds 1 MiB: {entry.name}")
        hashes[entry.name] = sha256_bytes(raw)
        bodies[entry.name] = raw
    if not hashes:
        raise PlanValidationError("task public directory contains no regular files")
    return hashes, bodies


def _relative_task_path(root: Path, repo: Path, kind: str) -> str | None:
    if kind != "cpu_engineering":
        return None
    engineering = (repo / "benchmarks/engineering").resolve()
    try:
        relative = root.resolve().relative_to(engineering).as_posix()
    except ValueError as exc:
        raise PlanValidationError(
            "cpu_engineering task must live under benchmarks/engineering"
        ) from exc
    if not _TASK_REL.fullmatch(relative):
        raise PlanValidationError(f"invalid engineering task locator: {relative}")
    return relative


def resolve_task(
    task_id: str,
    raw: Mapping[str, Any],
    *,
    plan_cfg: Mapping[str, Any],
    base_dir: Path,
    repo: Path,
    default_timeout: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the semantic task binding and its private runtime locator."""
    raw = dict(raw)
    explicit_path = get_alias(raw, ("locator", "path", "root", "task_root"))
    if explicit_path is None:
        candidate = repo / "benchmarks/engineering/field" / task_id
        if candidate.is_dir():
            explicit_path = f"benchmarks/engineering/field/{task_id}"
    if explicit_path is None:
        raise PlanValidationError(f"task {task_id!r} has no locator and is not a field task")
    if type(explicit_path) is not str:
        raise PlanValidationError(f"task {task_id!r} locator must be a string")
    root = _resolve_path(explicit_path, base_dir=base_dir, repo=repo)
    if not root.is_dir():
        raise PlanValidationError(f"task directory does not exist: {task_id}")
    public_dir = root / "public" if (root / "public").is_dir() else root
    public_hashes, public_bodies = _public_files(public_dir)
    public_digest = digest(public_hashes)
    declared_public = raw.get("public_digest")
    if declared_public is not None and declared_public != public_digest:
        raise PlanValidationError(f"public_digest differs from task files: {task_id}")
    instruction_raw = public_bodies.get("instruction.md")
    instructions = (
        raw.get("instructions")
        if raw.get("instructions") is not None
        else (instruction_raw.decode("utf-8") if instruction_raw is not None else "")
    )
    if not isinstance(instructions, str) or not instructions.strip():
        raise PlanValidationError(f"task {task_id!r} requires a public instruction")
    instructions_sha256 = sha256_bytes(instructions.strip().encode("utf-8"))
    judge_dir = root / "judge.py"
    has_judge = judge_dir.is_file() and not judge_dir.is_symlink()
    judge_kind = raw.get("judge_kind")
    if judge_kind is None and raw.get("kind") in {
        "field_cpu",
        "engineering_cpu",
        "cpu_engineering",
        "command",
        "external_command",
        "auto",
    }:
        judge_kind = raw.get("kind")
    if judge_kind is None:
        judge_kind = "auto"
    if judge_kind in {"field_cpu", "engineering_cpu", "cpu_engineering"}:
        judge_kind = "cpu_engineering"
    elif judge_kind in {"command", "external_command"}:
        judge_kind = "command"
    elif judge_kind == "auto":
        if raw.get("judge_command") is not None:
            judge_kind = "command"
        else:
            judge_kind = "cpu_engineering"
    else:
        raise PlanValidationError(f"unknown judge_kind for {task_id}: {judge_kind}")
    judge_command: list[str] = []
    judge_command_spec: list[str] = []
    oracle_digest = raw.get("oracle_digest")
    judge_digest = raw.get("judge_digest")
    judge_task: str | None = None
    if judge_kind == "cpu_engineering":
        if not has_judge:
            raise PlanValidationError(f"cpu_engineering task lacks judge.py: {task_id}")
        oracle_digest = sha256_file(judge_dir)
        cpu_judge = repo / "tasks/cpu_challenges/judge.py"
        if not cpu_judge.is_file():
            raise PlanValidationError("repository is missing tasks/cpu_challenges/judge.py")
        judge_digest = sha256_file(cpu_judge)
        judge_task = _relative_task_path(root, repo, judge_kind)
    else:
        command_raw = raw.get("judge_command")
        if command_raw is None:
            raise PlanValidationError(f"command judge requires judge_command: {task_id}")
        judge_command, judge_command_spec = _normalize_command(
            command_raw, repo=repo, base_dir=base_dir, task_root=root
        )
        if has_judge:
            oracle_digest = sha256_file(judge_dir)
        elif oracle_digest is None:
            oracle_digest = canonical_digest(
                {"kind": "command_judge", "command": judge_command_spec, "task_id": task_id}
            )
        if judge_digest is None:
            judge_digest = canonical_digest(
                {
                    "kind": "command_judge",
                    "oracle_digest": oracle_digest,
                    "command": judge_command_spec,
                }
            )
    if not is_digest(oracle_digest):
        raise PlanValidationError(f"task {task_id} oracle_digest must be SHA-256")
    if not is_digest(judge_digest):
        raise PlanValidationError(f"task {task_id} judge_digest must be SHA-256")
    timeout = _positive_number(
        get_alias(raw, ("timeout_sec", "timeout", "budget_seconds"), default_timeout),
        f"{task_id}.timeout_sec",
    )
    required_raw = raw.get("required_metrics") or [["reward", "ratio"]]
    if not isinstance(required_raw, list) or not required_raw:
        raise PlanValidationError(f"task {task_id} required_metrics must be a nonempty list")
    required_metrics: list[list[str]] = []
    metric_names: set[str] = set()
    for row in required_raw:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 2
            or not all(isinstance(item, str) and item.strip() for item in row)
        ):
            raise PlanValidationError("required_metrics entries must be [name, unit]")
        if row[0] in metric_names:
            raise PlanValidationError(f"duplicate required metric in {task_id}: {row[0]}")
        metric_names.add(row[0])
        required_metrics.append([row[0], row[1]])
    source_group = get_alias(raw, ("source_group", "source_id", "source_family_id", "source_family"))
    if source_group is not None and (type(source_group) is not str or not source_group.strip()):
        raise PlanValidationError(f"invalid source group for task {task_id}")
    task_digest = canonical_digest(
        {
            "public_files": public_hashes,
            "oracle_digest": oracle_digest,
            "judge_digest": judge_digest,
            "task_id": task_id,
        }
    )
    provenance = raw.get("provenance") or {}
    if not isinstance(provenance, Mapping):
        raise PlanValidationError(f"task {task_id} provenance must be an object")
    semantic = {
        "task_id": task_id,
        "kind": judge_kind,
        "source_group": source_group,
        "source_family_id": get_alias(
            raw, ("source_family_id", "source_family"), source_group
        ),
        "public_digest": public_digest,
        "oracle_digest": oracle_digest,
        "judge_digest": judge_digest,
        "task_digest": task_digest,
        "provenance_digest": canonical_digest(
            {
                "source_group": source_group,
                "public_digest": public_digest,
                "oracle_digest": oracle_digest,
                "judge_digest": judge_digest,
                "provenance": dict(provenance),
            }
        ),
        "instructions_sha256": instructions_sha256,
        "timeout_sec": timeout,
        "required_metrics": required_metrics,
        "judge_task": judge_task,
        "judge_command_spec": judge_command_spec,
        "scoring_family": get_alias(raw, ("scoring_family", "family", "score_family")),
        "domain": get_alias(raw, ("domain", "domain_category", "retention_domain")),
        "critical": bool(raw.get("critical", False)),
        "evidence_kind": raw.get("evidence_kind") or plan_cfg.get("evidence_kind"),
        "provenance": dict(provenance),
        "declared_purpose": (
            canonical_source_purpose(raw["purpose"]) if raw.get("purpose") is not None else None
        ),
    }
    runtime = {
        "root": str(root),
        "public_dir": str(public_dir),
        "judge_kind": judge_kind,
        "judge_command": judge_command,
        "judge_task": judge_task,
        "judge_python": raw.get("judge_python"),
    }
    return semantic, runtime


def normalize_tasks(
    raw_tasks: Mapping[str, Mapping[str, Any]],
    *,
    plan_cfg: Mapping[str, Any],
    base_dir: Path,
    repo: Path,
    default_timeout: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Resolve all tasks and return semantic bindings, runtime locators and instructions."""
    tasks: dict[str, dict[str, Any]] = {}
    runtime: dict[str, dict[str, Any]] = {}
    instructions: dict[str, str] = {}
    for task_id, raw in sorted(raw_tasks.items()):
        task_id = safe_task_id(task_id)
        semantic, locator = resolve_task(
            task_id,
            raw,
            plan_cfg=plan_cfg,
            base_dir=base_dir,
            repo=repo,
            default_timeout=default_timeout,
        )
        tasks[task_id] = semantic
        runtime[task_id] = locator
        public_dir = Path(locator["public_dir"])
        body = public_dir / "instruction.md"
        if body.is_file():
            instructions[task_id] = body.read_text(encoding="utf-8")
        else:
            instructions[task_id] = str(raw.get("instructions") or "")
    return tasks, runtime, instructions


def _parse_families(raw: object) -> tuple[dict[str, float], dict[str, str]] | None:
    if raw is None:
        return None
    weights: dict[str, float] = {}
    explicit: dict[str, str] = {}
    if isinstance(raw, Mapping):
        items: list[tuple[str, object]] = [(str(key), value) for key, value in raw.items()]
    elif isinstance(raw, list):
        items = []
        for row in raw:
            if not isinstance(row, Mapping):
                raise PlanValidationError("family entries must be objects")
            name = get_alias(row, ("family", "name", "id"))
            if not isinstance(name, str) or not name:
                raise PlanValidationError("family entry needs a name")
            items.append((name, row))
    else:
        raise PlanValidationError("scoring families must be an object or list")
    for name, value in items:
        if not name.strip():
            raise PlanValidationError("family name cannot be empty")
        tasks: Sequence[object] = []
        if isinstance(value, Mapping):
            weight = get_alias(value, ("weight", "business_weight", "share"))
            if weight is None:
                raise PlanValidationError(f"family {name!r} is missing a weight")
            tasks_value = get_alias(value, ("tasks", "task_ids", "members"), [])
            if not isinstance(tasks_value, list):
                raise PlanValidationError("family tasks must be a list")
            tasks = tasks_value
        else:
            weight = value
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise PlanValidationError(f"family {name!r} weight must be numeric")
        number = float(weight)
        if not math.isfinite(number) or number <= 0:
            raise PlanValidationError(f"family {name!r} weight must be positive")
        if name in weights:
            raise PlanValidationError(f"duplicate family weight: {name}")
        weights[name] = number
        for task_id in tasks:
            if type(task_id) is not str:
                raise PlanValidationError("family task identifiers must be strings")
            if task_id in explicit and explicit[task_id] != name:
                raise PlanValidationError(f"task {task_id} assigned to multiple families")
            explicit[task_id] = name
    if not weights:
        raise PlanValidationError("scoring requires at least one family with positive weight")
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise PlanValidationError(f"family weights must sum to 1, got {total:.12g}")
    return weights, explicit


def normalize_scoring(
    config: Mapping[str, Any],
    *,
    study_kind: str,
    tasks: dict[str, dict[str, Any]],
    task_family_hints: Mapping[str, str],
    scored_tasks: Sequence[str],
) -> dict[str, Any]:
    """Freeze family weights and scoring thresholds."""
    scoring_raw = config.get("scoring") or {}
    if not isinstance(scoring_raw, Mapping):
        raise PlanValidationError("scoring must be an object")
    raw_families = (
        get_alias(scoring_raw, ("families", "family_weights", "weights"))
        or get_alias(config, ("families", "family_weights", "weights"))
    )
    growth_raw = config.get("growth")
    growth: Mapping[str, Any] = (
        dict(growth_raw) if isinstance(growth_raw, Mapping) else {}
    )
    if raw_families is None and isinstance(growth, Mapping):
        raw_families = get_alias(growth, ("families", "family_weights", "weights"))
    parsed = _parse_families(raw_families)
    if study_kind == "growth" and parsed is None:
        raise PlanValidationError("product growth requires positive family weights summing to 1")
    hints: dict[str, str] = {}
    top_task_families = (
        scoring_raw.get("task_families")
        or scoring_raw.get("task_family")
        or config.get("task_families")
    )
    if top_task_families is not None:
        if not isinstance(top_task_families, Mapping):
            raise PlanValidationError("task_families must be an object")
        by_family = False
        for key, value in top_task_families.items():
            if isinstance(value, str) and value in {k for k in (parsed[0] if parsed else {})}:
                by_family = True
                break
        if by_family:
            for family, task_ids in top_task_families.items():
                if not isinstance(task_ids, list):
                    raise PlanValidationError("family task list must be a list")
                for task_id in task_ids:
                    if task_id in hints and hints[task_id] != family:
                        raise PlanValidationError(f"task {task_id} assigned twice")
                    hints[str(task_id)] = str(family)
        else:
            for task_id, family in top_task_families.items():
                if not isinstance(family, str):
                    raise PlanValidationError("task family must be a string")
                hints[str(task_id)] = family
    if parsed is not None:
        weights, explicit = parsed
        for task_id, family in explicit.items():
            if task_id in hints and hints[task_id] != family:
                raise PlanValidationError(f"conflicting family assignment for {task_id}")
            hints[task_id] = family
    else:
        weights = {}
    for task_id in scored_tasks:
        hint = hints.get(task_id) or task_family_hints.get(task_id)
        if not hint:
            hint = str(tasks[task_id].get("scoring_family") or "")
        if parsed is not None:
            if hint:
                if hint not in weights:
                    raise PlanValidationError(
                        f"task {task_id} belongs to undeclared scoring family {hint!r}"
                    )
                hints[task_id] = hint
            elif len(weights) == 1:
                hints[task_id] = next(iter(weights))
            else:
                raise PlanValidationError(
                    f"task {task_id} is not assigned to one of the declared scoring families"
                )
        else:
            if hint:
                hints[task_id] = hint
            elif len(set(hints.values()) | set(task_family_hints.values())) == 1:
                hints[task_id] = next(iter(set(hints.values()) | set(task_family_hints.values())))
            else:
                hints[task_id] = "default"
    if parsed is None:
        observed = sorted({hints[task_id] for task_id in scored_tasks}) or ["default"]
        weights = {family: 1.0 / len(observed) for family in observed}
    for task_id, family in hints.items():
        if task_id in tasks and task_id in scored_tasks and family not in weights:
            raise PlanValidationError(f"task {task_id} family {family!r} has no weight")
    used_families = {hints[task_id] for task_id in scored_tasks if task_id in hints}
    if parsed is not None:
        missing = sorted(set(weights) - used_families)
        if missing:
            raise PlanValidationError(
                "declared scoring family has no planned comparison task: " + ", ".join(missing)
            )
    thresholds: dict[str, Any] = {
        "min_gain": float(
            _first_number(
                [
                    get_alias(scoring_raw, ("min_gain", "product_min_gain", "min_product_gain")),
                    get_alias(growth, ("min_gain", "product_min_gain", "min_product_gain")),
                ],
                0.05,
            )
        ),
        "min_si_gain": float(get_alias(scoring_raw, ("min_si_gain", "min_delta_si"), 0.0)),
        "min_e2e_gain": float(
            get_alias(scoring_raw, ("min_e2e_gain", "min_delta_e2e"), 0.0)
        ),
        "min_rsi_gain": float(get_alias(scoring_raw, ("min_rsi_gain", "min_delta_rsi"), 0.0)),
        "min_strategy_gain": float(
            get_alias(scoring_raw, ("min_strategy_gain",), 0.0)
        ),
        "non_inferiority": None,
        "confidence": float(get_alias(scoring_raw, ("confidence",), 0.95)),
        "coverage_required": float(get_alias(scoring_raw, ("coverage_required",), 1.0)),
        "claim_mode": str(get_alias(scoring_raw, ("claim_mode",), "standard")),
    }
    non_inferiority_raw = get_alias(scoring_raw, ("non_inferiority",))
    if non_inferiority_raw is not None:
        if isinstance(non_inferiority_raw, bool) or not isinstance(
            non_inferiority_raw, (int, float)
        ):
            raise PlanValidationError("scoring.non_inferiority must be a numeric bound")
        non_inferiority = float(non_inferiority_raw)
        if not math.isfinite(non_inferiority) or non_inferiority < 0:
            raise PlanValidationError("scoring.non_inferiority must be nonnegative and finite")
        thresholds["non_inferiority"] = non_inferiority
    for name in ("min_gain", "min_si_gain", "min_e2e_gain", "min_rsi_gain", "min_strategy_gain"):
        value = thresholds[name]
        if not math.isfinite(value) or value < 0:
            raise PlanValidationError(f"scoring.{name} must be a nonnegative finite threshold")
    confidence = thresholds["confidence"]
    if not 0 < confidence < 1:
        raise PlanValidationError("scoring.confidence must be between 0 and 1")
    coverage = thresholds["coverage_required"]
    if not 0 <= coverage <= 1:
        raise PlanValidationError("scoring.coverage_required must be within [0, 1]")
    for task_id in tasks:
        if task_id not in hints and tasks[task_id].get("scoring_family"):
            hints[task_id] = str(tasks[task_id]["scoring_family"])
    calibration = interval_calibration_state(scoring_raw)
    if calibration == "conflict":
        raise PlanValidationError("scoring interval calibration declarations conflict")
    if calibration == "invalid":
        raise PlanValidationError(
            "scoring.interval_calibrated must be a boolean or calibration object"
        )
    return {
        "families": dict(sorted(weights.items())),
        "task_families": dict(sorted(hints.items())),
        "thresholds": thresholds,
        # RFC 8.1: an undeclared plan is uncalibrated; only an explicit true declares.
        "interval_calibrated": calibration == "calibrated",
        "primary_metric": get_alias(
            scoring_raw, ("primary_metric",), config.get("primary_metric")
        ),
    }


def _source_records(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = get_alias(config, ("sources", "source_manifest", "provenance"))
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        if "assets" in raw and isinstance(raw["assets"], list):
            rows = raw["assets"]
        else:
            rows = []
            for key, value in raw.items():
                if not isinstance(value, Mapping):
                    raise PlanValidationError("source records must be objects")
                row = dict(value)
                row.setdefault("source_id", key)
                rows.append(row)
    elif isinstance(raw, list):
        rows = raw
    else:
        raise PlanValidationError("sources must be an object or list")
    if not rows:
        raise PlanValidationError("sources must not be empty when declared")
    normalized = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise PlanValidationError("source records must be objects")
        item = dict(row)
        source_id = get_alias(item, ("source_id", "id", "asset_id", "source_group"))
        if type(source_id) is not str or not source_id.strip():
            raise PlanValidationError("source record needs a nonempty source_id")
        lineage = item.get("lineage_resolved", True)
        if type(lineage) is not bool or not lineage:
            raise PlanValidationError(f"unresolved source lineage cannot be admitted: {source_id}")
        related_raw = get_alias(
            item, ("related_asset_ids", "related_source_ids", "related_sources"), []
        )
        if related_raw is None:
            related_raw = []
        if not isinstance(related_raw, list) or not all(
            isinstance(value, str) and value for value in related_raw
        ):
            raise PlanValidationError("related_asset_ids must be a string list")
        content = item.get("content_sha256")
        if content is not None and not is_digest(content):
            raise PlanValidationError("source content_sha256 must be SHA-256")
        task_ids_raw = get_alias(item, ("task_ids", "tasks"))
        task_id = item.get("task_id")
        task_ids: list[str] = []
        if task_ids_raw is not None:
            if not isinstance(task_ids_raw, list):
                raise PlanValidationError("source task_ids must be a list")
            task_ids.extend(str(value) for value in task_ids_raw)
        if task_id is not None:
            task_ids.append(str(task_id))
        purpose = item.get("purpose") or item.get("split")
        purpose_group = canonical_source_purpose(purpose) if purpose is not None else None
        cap = get_alias(item, ("exposure_cap", "max_exposures", "max_uses", "limit"))
        if cap is not None and (type(cap) is not int or cap < 1):
            raise PlanValidationError(f"invalid exposure cap for source {source_id}")
        media_source = get_alias(item, ("media_source_id", "media_source"))
        media_derived = get_alias(item, ("media_derived_from", "derived_from"), [])
        if media_derived is None:
            media_derived = []
        if not isinstance(media_derived, list):
            media_derived = [media_derived]
        media_derived = [str(value) for value in media_derived]
        related = list(dict.fromkeys(related_raw + media_derived))
        normalized.append(
            {
                "source_id": source_id,
                "task_family": str(
                    get_alias(item, ("task_family", "source_family"), source_id)
                ),
                "purpose_group": purpose_group,
                "lineage_resolved": True,
                "related_asset_ids": related,
                "content_sha256": content,
                "media_source_id": str(media_source) if media_source is not None else None,
                "task_ids": sorted(set(task_ids)),
                "exposure_cap": cap,
                "implicit": False,
            }
        )
    return normalized


class _UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def audit_sources(
    tasks: dict[str, dict[str, Any]],
    *,
    task_groups: Mapping[str, str],
    config: Mapping[str, Any],
    purpose: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Validate provenance isolation and return sources plus per-group caps."""
    records = _source_records(config)
    explicit = bool(records)
    if not explicit:
        if purpose in {"confirmatory", "production", "release", "product_growth"}:
            raise PlanValidationError("formal evaluation requires an explicit source audit")
        grouped: dict[str, list[str]] = {}
        for task_id, task in tasks.items():
            source_id = task.get("source_group") or task_id
            grouped.setdefault(str(source_id), []).append(task_id)
        records = [
            {
                "source_id": source_id,
                "task_family": source_id,
                "purpose_group": None,
                "lineage_resolved": True,
                "related_asset_ids": [],
                "content_sha256": None,
                "media_source_id": None,
                "task_ids": sorted(grouped[source_id]),
                "exposure_cap": None,
                "implicit": True,
            }
            for source_id in sorted(grouped)
        ]
        for source in records:
            for task_id in source["task_ids"]:
                tasks[task_id]["source_group"] = source["source_id"]
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        source_id = record["source_id"]
        if source_id in by_id:
            raise PlanValidationError(f"duplicate source identifier: {source_id}")
        by_id[source_id] = record
    for record in records:
        for related in record["related_asset_ids"]:
            if related not in by_id:
                raise PlanValidationError(
                    f"source {record['source_id']} references unresolved related asset {related}"
                )
    task_link: dict[str, str] = {}
    for source_id, record in by_id.items():
        for task_id in record["task_ids"]:
            if task_id not in tasks:
                raise PlanValidationError(
                    f"source {source_id} references unregistered task {task_id}"
                )
            if task_id in task_link and task_link[task_id] != source_id:
                raise PlanValidationError(f"task {task_id} belongs to multiple source groups")
            task_link[task_id] = source_id
    for task_id, task in tasks.items():
        source_id = task.get("source_group")
        if explicit:
            if source_id is None:
                source_id = task_link.get(task_id)
            if source_id is None:
                raise PlanValidationError(f"task {task_id} has no registered source provenance")
            if source_id not in by_id:
                matches = [
                    record_id
                    for record_id, record in by_id.items()
                    if record["task_family"] == source_id
                ]
                if len(matches) == 1:
                    source_id = matches[0]
            if source_id not in by_id:
                raise PlanValidationError(f"task {task_id} references unknown source {source_id}")
            if task_id in task_link and task_link[task_id] != source_id:
                raise PlanValidationError(
                    f"task {task_id} source conflicts with source record link"
                )
            task["source_group"] = source_id
        else:
            if source_id not in by_id:
                raise PlanValidationError(f"task {task_id} has unknown source group")
        task["source_family_id"] = by_id[source_id]["task_family"]
    content_owner: dict[str, str] = {}
    for task_id, task in sorted(tasks.items()):
        group = task_groups.get(task_id, "")
        for key in ("public_digest", "task_digest"):
            value = str(task.get(key))
            previous = content_owner.get(value)
            if previous is not None and task_groups.get(previous, "") != group:
                raise PlanValidationError(
                    f"same task material reused across purposes: {previous} and {task_id}"
                )
            content_owner.setdefault(value, task_id)
    for source_id, record in by_id.items():
        groups = set()
        if record["purpose_group"] is not None:
            groups.add(record["purpose_group"])
        for task_id in record["task_ids"]:
            if task_id in task_groups:
                groups.add(task_groups[task_id])
        for task_id, task in tasks.items():
            if task.get("source_group") == source_id:
                if task.get("declared_purpose") is not None:
                    groups.add(task["declared_purpose"])
                if task_id in task_groups:
                    groups.add(task_groups[task_id])
        if len(groups) > 1:
            raise PlanValidationError(
                f"cross-purpose source contamination in {source_id}: {sorted(groups)}"
            )
        record["purpose_groups"] = sorted(groups)
    union = _UnionFind(list(by_id))
    for source_id, record in by_id.items():
        for related in record["related_asset_ids"]:
            union.union(source_id, related)
    components: dict[str, list[str]] = {}
    for source_id in by_id:
        components.setdefault(union.find(source_id), []).append(source_id)
    for members in components.values():
        component_groups = sorted(
            {group for member in members for group in by_id[member]["purpose_groups"]}
        )
        if len(component_groups) > 1:
            raise PlanValidationError(
                "related sources cross evaluation purposes: "
                + ", ".join(component_groups)
            )
    for field, key_name in (
        ("content_sha256", "content digest"),
        ("media_source_id", "media source"),
        ("task_family", "source family"),
    ):
        seen: dict[str, str] = {}
        for source_id, record in sorted(by_id.items()):
            identity_value = record.get(field)
            if not isinstance(identity_value, str):
                continue
            group_set = set(record["purpose_groups"])
            if identity_value in seen:
                prior_source = by_id[seen[identity_value]]
                previous_groups = set(prior_source["purpose_groups"])
                if group_set and previous_groups and group_set != previous_groups:
                    raise PlanValidationError(
                        f"cross-purpose {key_name} overlap: {source_id} and {seen[identity_value]}"
                    )
            else:
                seen[identity_value] = source_id
    exposure_candidate = config.get("exposure")
    exposure_raw: Mapping[str, Any] = (
        dict(exposure_candidate)
        if isinstance(exposure_candidate, Mapping)
        else {}
    )
    caps_raw = (
        exposure_raw.get("caps")
        or exposure_raw.get("limits")
        or config.get("exposure_caps")
        or config.get("source_exposure_caps")
        or {}
    )
    if not isinstance(caps_raw, Mapping):
        raise PlanValidationError("exposure caps must be an object")
    caps: dict[str, dict[str, Any]] = {}
    default_cap = get_alias(
        exposure_raw, ("default_cap", "default"), config.get("default_exposure_cap")
    )
    if default_cap is not None and (type(default_cap) is not int or default_cap < 1):
        raise PlanValidationError("default exposure cap must be a positive integer")
    used_raw = (
        exposure_raw.get("used")
        or exposure_raw.get("current_usage")
        or exposure_raw.get("prior_usage")
        or config.get("exposure_used")
        or config.get("source_usage")
        or {}
    )
    if not isinstance(used_raw, Mapping):
        raise PlanValidationError("exposure prior usage must be an object")
    normalized_sources = []
    for source_id, record in sorted(by_id.items()):
        linked_tasks = [
            task_id for task_id, task in tasks.items() if task.get("source_group") == source_id
        ]
        candidates = [source_id, record["task_family"], *linked_tasks]
        cap_values = {
            caps_raw[key]
            for key in candidates
            if key in caps_raw and caps_raw[key] is not None
        }
        if len(cap_values) > 1:
            raise PlanValidationError(f"conflicting exposure caps for source {source_id}")
        cap = next(iter(cap_values), record["exposure_cap"])
        if cap is None and default_cap is not None:
            cap = default_cap
        if cap is None:
            if purpose in {"confirmatory", "production", "release", "product_growth"}:
                raise PlanValidationError(
                    f"formal evaluation requires an exposure cap for {source_id}"
                )
            cap = 1
        if type(cap) is not int or cap < 1:
            raise PlanValidationError(f"exposure cap for {source_id} must be positive")
        if record["exposure_cap"] is not None and record["exposure_cap"] != cap:
            raise PlanValidationError(f"conflicting exposure cap for source {source_id}")
        used_values = {
            used_raw[key]
            for key in candidates
            if key in used_raw and used_raw[key] is not None
        }
        if len(used_values) > 1:
            raise PlanValidationError(f"conflicting prior exposure usage for source {source_id}")
        used = next(iter(used_values), 0)
        if type(used) is not int or used < 0:
            raise PlanValidationError(f"prior exposure usage for {source_id} is invalid")
        if used >= cap or used + 1 > cap:
            raise PlanValidationError(
                f"source group {source_id!r} is exhausted: {used}/{cap} exposures already used"
            )
        record["purpose_groups"] = record.get("purpose_groups") or []
        normalized_sources.append(
            {
                "source_id": source_id,
                "task_family": record["task_family"],
                "purpose_groups": record["purpose_groups"],
                "lineage_resolved": True,
                "related_asset_ids": sorted(record["related_asset_ids"]),
                "content_sha256": record["content_sha256"],
                "media_source_id": record["media_source_id"],
                "task_ids": sorted(linked_tasks),
                "exposure_cap": cap,
                "prior_usage": used,
                "implicit": record["implicit"],
            }
        )
        caps[source_id] = {"cap": cap, "prior_usage": used, "task_ids": sorted(linked_tasks)}
    return normalized_sources, caps


def _version_manifest_defaults(config: Mapping[str, Any], plan_cfg: Mapping[str, Any]) -> dict[str, Any]:
    raw_model = config.get("model")
    if isinstance(raw_model, str):
        model: Any = {"name": raw_model}
    elif isinstance(raw_model, Mapping):
        model = dict(raw_model)
    else:
        model = {}
    defaults: dict[str, Any] = {
        "host": str(config.get("host") or "local"),
        "model": model,
        "harness": dict(config.get("harness") or {}),
        "tools": dict(config.get("tools") or {}),
        "skills": config.get("skills") or {},
        "permissions": dict(config.get("permissions") or {}),
        "learning_strategy": dict(config.get("learning_strategy") or {}),
    }
    defaults.update(
        {
            key: value
            for key, value in plan_cfg.items()
            if key in {"host", "model", "target"}
        }
    )
    return defaults


def _base_knowledge_defaults(
    config: Mapping[str, Any],
) -> tuple[str, str]:
    payload = snapshot_payload(normalize_base_knowledge(config))
    return str(payload["knowledge_digest"]), str(payload["index_digest"])


def normalize_base_knowledge(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalise the frozen K0 entries from a study configuration."""
    entries = get_alias(config, ("base_knowledge", "initial_knowledge"))
    if entries is None:
        entries = []
    if isinstance(entries, Mapping):
        entries = entries.get("entries", [])
    if not isinstance(entries, list):
        raise PlanValidationError("base_knowledge must be a list of experience entries")
    return [normalize_experience(entry) for entry in entries]


def normalize_versions(
    config: Mapping[str, Any],
    *,
    study_kind: str,
    pairs: Sequence[Mapping[str, Any]],
    retention: Mapping[str, Any],
    growth: Mapping[str, Any],
    base_dir: Path,
    repo: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Normalise version records, parent edges and alias groups."""
    raw_versions_value = config.get("versions")
    raw_versions: dict[str, dict[str, Any]] = {}
    if raw_versions_value is not None:
        if isinstance(raw_versions_value, Mapping):
            for role, spec in raw_versions_value.items():
                if not isinstance(spec, Mapping):
                    raise PlanValidationError(f"version {role} must be an object")
                raw_versions[str(role)] = dict(spec)
        elif isinstance(raw_versions_value, list):
            for spec in raw_versions_value:
                if not isinstance(spec, Mapping):
                    raise PlanValidationError("version entries must be objects")
                role = get_alias(spec, ("role", "version_role", "name"))
                if not isinstance(role, str) or not role:
                    raise PlanValidationError("version entry needs a role")
                raw_versions[role] = dict(spec)
        else:
            raise PlanValidationError("versions must be an object or list")
    aliases = {
        "V2¹": "V2_exp",
        "V2^1": "V2_exp",
        "V2_1": "V2_exp",
        "R2_1": "V2_exp",
        "R2¹": "V2_exp",
        "V2⁰": "V2_control",
        "V2^0": "V2_control",
        "V2_0": "V2_control",
        "R2_0": "V2_control",
        "R2⁰": "V2_control",
        "V_candidate": "candidate",
        "V_parent": "parent",
        "V_anchor": "anchor",
    }
    normalised_raw: dict[str, dict[str, Any]] = {}
    for role, spec in raw_versions.items():
        canonical = aliases.get(role, role)
        if canonical in normalised_raw:
            raise PlanValidationError(f"duplicate version role after alias: {canonical}")
        normalised_raw[canonical] = spec
    raw_versions = normalised_raw
    defaults = _version_manifest_defaults(config, {})
    base_k, base_i = _base_knowledge_defaults(config)
    plan_mutable = get_alias(config, ("mutable", "mutable_components"), ["knowledge_append"])
    if not isinstance(plan_mutable, list) or not all(
        isinstance(item, str) and item for item in plan_mutable
    ):
        raise PlanValidationError("mutable_components must be a nonempty string list")
    plan_mutable = list(dict.fromkeys(plan_mutable))
    roles: dict[str, dict[str, Any]] = {}
    version_sources: dict[str, str] = {}

    def setup_roles() -> dict[str, tuple[str | None, bool]]:
        if study_kind == "si":
            mapping: dict[str, tuple[str | None, bool]] = {"V0": (None, False)}
            for pair in pairs:
                role = str(pair.get("candidate_version") or "V1")
                if len(pairs) > 1 and not pair.get("candidate_version") and "V1" not in raw_versions:
                    role = f"V1__{pair['pair_id']}"
                mapping[role] = ("V0", True)
            return mapping
        if study_kind == "rsi":
            return {
                "V0": (None, False),
                "V1": ("V0", True),
                "V2_exp": ("V1", True),
                "V2_control": ("V0", True),
            }
        if study_kind == "retention":
            candidate = _resolve_role_reference(
                get_alias(retention, ("candidate", "candidate_role", "candidate_version")),
                raw_versions,
                ("candidate",),
            )
            parent = _resolve_role_reference(
                get_alias(retention, ("parent", "parent_role", "parent_version")),
                raw_versions,
                ("parent",),
            )
            anchor_value = get_alias(
                retention, ("anchor", "anchor_role", "anchor_version")
            )
            if anchor_value is None and raw_versions and "anchor" not in raw_versions:
                anchor = parent
            else:
                anchor = _resolve_role_reference(
                    anchor_value, raw_versions, ("anchor",)
                )
            mapping = {candidate: (parent if candidate != parent else None, False),
                       parent: (None, False), anchor: (None, False)}
            for domain, spec in _retention_domains_raw(retention).items():
                if isinstance(spec, Mapping) and spec.get("anchor") is not None:
                    role = _resolve_role_reference(
                        spec["anchor"], raw_versions, (str(spec["anchor"]),)
                    )
                    mapping.setdefault(role, (None, False))
            return mapping
        candidate = _resolve_role_reference(
            get_alias(growth, ("candidate", "candidate_role", "candidate_version")),
            raw_versions,
            ("candidate",),
        )
        parent = _resolve_role_reference(
            get_alias(growth, ("parent", "parent_role", "parent_version")),
            raw_versions,
            ("parent",),
        )
        return {candidate: (parent, False), parent: (None, False)}

    role_map = setup_roles()
    if raw_versions:
        for role in raw_versions:
            if role not in role_map:
                if study_kind in {"si", "rsi"}:
                    raise PlanValidationError(f"unexpected version role for {study_kind}: {role}")
                role_map[role] = (None, False)
    version_ids = {
        role: str(raw_versions.get(role, {}).get("version_id") or role)
        for role in role_map
    }
    for role, (default_parent, generated_default) in role_map.items():
        spec = dict(raw_versions.get(role, {}))
        explicit_parent = get_alias(spec, ("parent_role", "parent_version_role"))
        parent_role = explicit_parent or default_parent
        version_id = version_ids[role]
        parent_version_id = None
        if parent_role is not None:
            if parent_role not in role_map:
                raise PlanValidationError(
                    f"version {role} references unknown parent role {parent_role}"
                )
            parent_version_id = version_ids[parent_role]
        raw_manifest: Mapping[str, Any] | None = None
        source_locator: str | None = None
        manifest_path = get_alias(spec, ("manifest_path", "manifest_file"))
        if manifest_path is not None:
            if type(manifest_path) is not str:
                raise PlanValidationError("manifest_path must be a string")
            path = _resolve_path(manifest_path, base_dir=base_dir, repo=repo)
            if not path.is_file():
                raise PlanValidationError(f"version {role} manifest file is missing")
            raw_manifest = load_document(path)
            source_locator = str(path)
        elif isinstance(spec.get("manifest"), Mapping):
            raw_manifest = dict(spec["manifest"])
        manifest_fields = {
            key: value
            for key, value in spec.items()
            if key
            not in {
                "manifest",
                "manifest_path",
                "manifest_file",
                "version_id",
                "role",
                "generated",
                "frozen",
                "parent",
                "parent_role",
                "parent_version",
                "parent_version_role",
                "mutable",
                "mutable_components",
                "source_locator",
                "knowledge_entries",
                "knowledge",
            }
        }
        if raw_manifest is None and manifest_fields:
            raw_manifest = manifest_fields
        if raw_manifest is None and not generated_default:
            raw_manifest = {}
        generated = spec.get("generated")
        if type(generated) is not bool:
            generated = generated_default and raw_manifest is None
        if spec.get("frozen") is True:
            generated = False
        if study_kind in {"si", "rsi"} and generated_default and not generated:
            raise PlanValidationError(
                f"{study_kind} learning version {role} must be generated from an update receipt"
            )
        mutable = get_alias(spec, ("mutable_components", "mutable"), plan_mutable)
        if not isinstance(mutable, list) or not all(
            isinstance(item, str) and item for item in mutable
        ):
            raise PlanValidationError(f"mutable_components for {role} must be a string list")
        if generated:
            template_raw = dict(raw_manifest or {})
            template_raw.setdefault("version_id", version_id)
            template_raw["parent"] = parent_version_id
            template = normalize_manifest(
                template_raw,
                version_id=version_id,
                parent=parent_version_id,
                defaults=defaults,
            )
            roles[role] = {
                "role": role,
                "version_id": version_id,
                "parent_role": parent_role,
                "parent_version_id": parent_version_id,
                "generated": True,
                "manifest_template": template,
                "manifest_digest": None,
                "mutable_components": list(mutable),
                "learning_policy_digest": spec.get("learning_policy_digest"),
                "knowledge_entries": None,
            }
        else:
            manifest_source = dict(raw_manifest or {})
            manifest_source.setdefault("version_id", version_id)
            manifest_source["parent"] = parent_version_id
            explicit_entries = spec.get("knowledge_entries")
            if explicit_entries is None and isinstance(spec.get("knowledge"), list):
                explicit_entries = spec["knowledge"]
            entries: list[dict[str, Any]] | None = None
            if explicit_entries is not None:
                if not isinstance(explicit_entries, list):
                    raise PlanValidationError("version knowledge_entries must be a list")
                entries = [normalize_experience(item) for item in explicit_entries]
                payload = snapshot_payload(entries)
                if "knowledge_digest" in manifest_source and (
                    manifest_source["knowledge_digest"] != payload["knowledge_digest"]
                    or manifest_source.get("index_digest") != payload["index_digest"]
                ):
                    raise PlanValidationError(
                        f"version {role} knowledge entries differ from declared digests"
                    )
                manifest_source.setdefault("knowledge_digest", payload["knowledge_digest"])
                manifest_source.setdefault("index_digest", payload["index_digest"])
            manifest = normalize_manifest(
                manifest_source,
                version_id=version_id,
                parent=parent_version_id,
                defaults=defaults,
            )
            if not is_digest(manifest.get("knowledge_digest")) or not is_digest(
                manifest.get("index_digest")
            ):
                raise PlanValidationError("frozen version manifest has invalid digests")
            if "knowledge_digest" not in manifest_source:
                manifest["knowledge_digest"] = (
                    snapshot_payload(entries)["knowledge_digest"]
                    if entries is not None
                    else base_k
                )
            if "index_digest" not in manifest_source:
                manifest["index_digest"] = (
                    snapshot_payload(entries)["index_digest"]
                    if entries is not None
                    else base_i
                )
            digest = manifest_digest(manifest)
            explicit_digest = get_alias(
                spec, ("manifest_digest", "manifest_sha256")
            ) or get_alias(manifest_source, ("manifest_digest", "manifest_sha256"))
            if explicit_digest is not None:
                if not is_digest(explicit_digest) or explicit_digest != digest:
                    raise PlanValidationError(
                        f"version {role} manifest digest does not match its content"
                    )
            roles[role] = {
                "role": role,
                "version_id": version_id,
                "parent_role": parent_role,
                "parent_version_id": parent_version_id,
                "generated": False,
                "manifest": manifest,
                "manifest_digest": digest,
                "mutable_components": list(mutable),
                "knowledge_digest": manifest["knowledge_digest"],
                "index_digest": manifest["index_digest"],
                "learning_revision": manifest["learning_revision"],
                "knowledge_entries": entries if entries is not None else None,
            }
        if source_locator is not None:
            version_sources[role] = source_locator
    version_aliases: dict[str, str] = {}
    if study_kind in {"retention", "growth"}:
        by_digest: dict[str, list[str]] = {}
        for role, record in roles.items():
            if record.get("manifest_digest"):
                by_digest.setdefault(record["manifest_digest"], []).append(role)
        priority = (
            [
                role
                for role in roles
                if role in {str(retention.get("candidate") or "candidate"),
                            str(growth.get("candidate") or "candidate")}
            ]
            + list(roles)
        )
        seen_priority: list[str] = []
        for role in priority:
            if role not in seen_priority:
                seen_priority.append(role)
        for members in by_digest.values():
            canonical = next(role for role in seen_priority if role in members)
            for member in members:
                if member != canonical:
                    version_aliases[member] = canonical
    parent_map = {
        role: record.get("parent_role") for role, record in roles.items()
    }
    return roles, version_sources, {
        "aliases": version_aliases,
        "parents": parent_map,
    }


def _retention_domains_raw(retention: Mapping[str, Any]) -> dict[str, Any]:
    domains = retention.get("domains")
    if domains is None:
        return {}
    if isinstance(domains, Mapping):
        return {str(key): value for key, value in domains.items()}
    if isinstance(domains, list):
        result: dict[str, Any] = {}
        for row in domains:
            if not isinstance(row, Mapping):
                raise PlanValidationError("retention domain entries must be objects")
            name = get_alias(row, ("domain", "name", "id"))
            if not isinstance(name, str) or not name:
                raise PlanValidationError("retention domain entry needs a name")
            result[name] = dict(row)
        return result
    raise PlanValidationError("retention.domains must be an object or list")


def _resolve_role_reference(
    value: object,
    raw_versions: Mapping[str, Any],
    defaults: Sequence[str],
) -> str:
    if isinstance(value, str) and value:
        if value in raw_versions:
            return value
        for role, spec in raw_versions.items():
            if isinstance(spec, Mapping) and spec.get("version_id") == value:
                return role
        if not raw_versions:
            return value
        raise PlanValidationError(f"unknown version reference: {value}")
    for candidate in defaults:
        if candidate in raw_versions or not raw_versions:
            return candidate
    if len(raw_versions) == 1:
        return next(iter(raw_versions))
    raise PlanValidationError(f"version role is required; available: {sorted(raw_versions)}")


def assign_input_commitments(
    cells: list[dict[str, Any]],
    *,
    tasks: Mapping[str, Mapping[str, Any]],
    plan_id: str,
    seed_secret: str | None,
) -> tuple[list[dict[str, Any]], str]:
    """Assign shared input slots and deterministic private seed commitments."""
    if seed_secret is None:
        master = hashlib.sha256(
            f"mindie-bench-development-seed:{plan_id}".encode("utf-8")
        ).hexdigest()
    else:
        master = hashlib.sha256(seed_secret.encode("utf-8")).hexdigest()
    for cell in cells:
        task = tasks[cell["task_id"]]
        slot = str(cell["input_slot"])
        seed_bytes = hashlib.sha256(f"{master}:{slot}".encode("utf-8")).digest()
        commitment = hashlib.sha256(seed_bytes).hexdigest()
        cell["seed_commitment"] = commitment
        cell["input_digest"] = canonical_digest(
            {
                "task_digest": task["task_digest"],
                "slot": slot,
                "seed_commitment": commitment,
                "repetition": cell["repetition"],
            }
        )
        cell["source_group"] = task.get("source_group")
    return cells, master


def normalize_diagnostics(
    raw: object,
    *,
    tasks: Mapping[str, Mapping[str, Any]],
    task_family_hints: dict[str, str],
) -> dict[str, Any]:
    """Normalise optional SI/RSI diagnostics without letting them affect main scores."""
    if raw is None or raw is False:
        return {
            "same_version_rerun": False,
            "direct_auto": False,
            "direct_human": False,
            "human_experience": {},
            "experience_swap": {"enabled": False},
            "learning_strategy": {"enabled": False},
            "declared": [],
        }
    if raw is True:
        config: dict[str, Any] = {
            "same_version_rerun": True,
            "direct_auto": True,
            "direct_human": True,
        }
    elif isinstance(raw, list):
        enabled = [str(item) for item in raw]
        config = {
            "same_version_rerun": any(item in enabled for item in ("same_version_rerun", "rerun")),
            "direct_auto": any(item in enabled for item in ("direct_auto", "auto", "direct")),
            "direct_human": any(item in enabled for item in ("direct_human", "human")),
        }
    elif isinstance(raw, Mapping):
        config = dict(raw)
    else:
        raise PlanValidationError("diagnostics must be a boolean, list or object")
    enabled_list = config.get("enabled")
    if isinstance(enabled_list, list):
        enabled_set = {str(item) for item in enabled_list}
        for key, names in (
            ("same_version_rerun", {"same_version_rerun", "rerun", "same_version"}),
            ("direct_auto", {"direct_auto", "auto"}),
            ("direct_human", {"direct_human", "human"}),
        ):
            if enabled_set & names:
                config[key] = True
    flags = {
        "same_version_rerun": diagnostic_enabled(
            get_alias(config, ("same_version_rerun", "rerun", "same_version"), False)
        ),
        "direct_auto": diagnostic_enabled(get_alias(config, ("direct_auto", "auto_direct"), False)),
        "direct_human": diagnostic_enabled(get_alias(config, ("direct_human", "human_direct"), False)),
    }
    human_raw = get_alias(config, ("human_experience", "human_experiences"), {})
    human: dict[str, dict[str, Any]] = {}
    if isinstance(human_raw, str):
        human["*"] = normalize_experience(
            {"title": "human-experience", "body": human_raw, "conditions": {}}
        )
    elif isinstance(human_raw, Mapping):
        for scope, entry in human_raw.items():
            if isinstance(entry, str):
                entry = {"title": "human-experience", "body": entry, "conditions": {}}
            if not isinstance(entry, Mapping):
                raise PlanValidationError("human experience entries must be objects")
            human[str(scope)] = normalize_experience(entry)
    elif human_raw is not None:
        raise PlanValidationError("human_experience must be a string or object")
    swap_raw = get_alias(config, ("experience_swap", "swap"), False)
    swap_config = dict(swap_raw) if isinstance(swap_raw, Mapping) else {}
    swap_enabled = diagnostic_enabled(swap_raw)
    swap_tasks = get_alias(
        swap_config if swap_config else {},
        ("tasks", "task_ids", "diagnostic_tasks"),
        get_alias(config, ("diagnostic_tasks", "swap_tasks"), []),
    )
    if swap_enabled:
        if not isinstance(swap_tasks, list) or not swap_tasks:
            raise PlanValidationError("experience_swap requires independent diagnostic tasks")
        for task_id in swap_tasks:
            if task_id not in tasks:
                raise PlanValidationError(f"unknown swap diagnostic task: {task_id}")
    receivers = get_alias(swap_config, ("receivers",), ["V0", "V1"])
    if not isinstance(receivers, list) or not receivers:
        raise PlanValidationError("experience_swap receivers must be a nonempty list")
    strategy_raw = get_alias(config, ("learning_strategy", "strategy"), False)
    strategy_config = dict(strategy_raw) if isinstance(strategy_raw, Mapping) else {}
    strategy_enabled = diagnostic_enabled(strategy_raw)
    strategy_tasks = get_alias(
        strategy_config if strategy_config else {},
        ("tasks", "task_ids", "diagnostic_tasks"),
        get_alias(config, ("strategy_tasks", "diagnostic_tasks"), []),
    )
    if strategy_enabled:
        if not isinstance(strategy_tasks, list) or not strategy_tasks:
            raise PlanValidationError(
                "learning_strategy diagnostics require independent diagnostic tasks"
            )
        for task_id in strategy_tasks:
            if task_id not in tasks:
                raise PlanValidationError(f"unknown strategy diagnostic task: {task_id}")
    groups = get_alias(strategy_config, ("groups",), ["initial", "old_rule", "new_rule"])
    if not isinstance(groups, list) or len(set(groups)) != 3 or any(
        not isinstance(group, str) or not group for group in groups
    ):
        raise PlanValidationError(
            "learning_strategy groups must contain three distinct identifiers"
        )
    strategy_knowledge_raw = get_alias(strategy_config, ("knowledge", "strategy_knowledge"), {})
    strategy_knowledge: dict[str, list[dict[str, Any]]] = {}
    if isinstance(strategy_knowledge_raw, Mapping):
        for group, entries in strategy_knowledge_raw.items():
            if not isinstance(entries, list):
                raise PlanValidationError("strategy knowledge entries must be lists")
            strategy_knowledge[str(group)] = [
                normalize_experience(entry) for entry in entries
            ]
    declared = [name for name, value in flags.items() if value]
    if swap_enabled:
        declared.append("experience_swap")
    if strategy_enabled:
        declared.append("learning_strategy")
    return {
        **flags,
        "human_experience": human,
        "experience_swap": {
            "enabled": swap_enabled,
            "tasks": list(swap_tasks) if swap_enabled else [],
            "receivers": list(receivers) if swap_enabled else [],
        },
        "learning_strategy": {
            "enabled": strategy_enabled,
            "tasks": list(strategy_tasks) if strategy_enabled else [],
            "groups": list(groups) if strategy_enabled else [],
            "knowledge": strategy_knowledge if strategy_enabled else {},
        },
        "declared": sorted(set(declared)),
    }
