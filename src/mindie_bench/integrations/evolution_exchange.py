"""Offline JSON exchange records for MindIE-Bench's evolution protocol.

[Role] Build, validate, digest and serialise the public benchmark manifest,
submission and verdict documents exchanged with an external host.

[Protocol provenance] Wire shapes and canonical ``mindie-ascend-*`` digest
domains interoperate with the public JSON exchange contract used by the
MindIE-Agent benchmark adapter, as exercised by Bench exchange fixtures.
This Bench-side implementation was written independently from that public
format and Bench call sites; it imports no Agent module, copies no Agent source
and does not mirror Agent-internal contract types. The dataclasses below are
only Bench's public API containers for this wire format.

[Invariants] Canonical JSON is sorted, compact and finite-only; digests are
domain-separated SHA-256 values; non-delivered work cannot claim passed
metrics; verdicts bind evaluator, case and submission identities; JSON parsing
is size-bounded and rejects duplicate keys and non-finite constants.

[Timeouts & Locks] Pure in-memory conversion with bounded documents.
[Side-Effect Policy] File I/O is limited to ``write_exchange_json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

_MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_MAX_RECORD_BYTES = 1024 * 1024
_HEX_DIGITS = frozenset("0123456789abcdef")
_ASCII_ALNUM = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_ID_CHARS = _ASCII_ALNUM | frozenset("._-")
_SPLITS = ("train", "validation", "holdout")
_SUBMISSION_STATUSES = ("delivered", "no_delivery", "timed_out", "failed")
_VERDICT_STATUSES = ("passed", "failed", "evaluator_error")
_DIGEST_FIELDS = ("observation_id", "version_id", "environment_digest", "case_digest", "source_digest")
_MANIFEST_KEYS = frozenset({"benchmark", "assignments"})
_REPORT_KEYS = frozenset({"evaluator_digest", "verdict"})


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    """Immutable benchmark identity and trusted evaluator digest."""

    benchmark_id: str
    revision: str
    dataset_digest: str
    evaluator_digest: str

    def validate(self) -> None:
        """Validate the benchmark identity fields in place."""
        _checked_identifier(self.benchmark_id, "benchmark_id")
        _checked_text(self.revision, "revision", 128)
        require_digest(self.dataset_digest, "dataset_digest")
        require_digest(self.evaluator_digest, "evaluator_digest")


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """Public case description without host-only grouping metadata."""

    task_id: str
    dataset_digest: str
    source_digest: str
    scenario: str
    instructions: str
    required_metrics: tuple[tuple[str, str], ...] = ()

    def validate(self) -> str:
        """Validate the case fields and return its canonical digest."""
        return case_digest(self)


@dataclass(frozen=True, slots=True)
class CaseAssignment:
    """Host grouping and split assignment for one public case."""

    case: CaseSpec
    group_id: str
    split: Literal["train", "validation", "holdout"]
    critical: bool = False


@dataclass(frozen=True, slots=True)
class Submission:
    """Normalised submission identity and delivery status."""

    observation_id: str
    attempt_id: int
    version_id: str
    environment_digest: str
    case_digest: str
    source_digest: str
    status: Literal["delivered", "no_delivery", "timed_out", "failed"]
    artifact_digest: str | None


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    """Measured resource consumption of one independent evaluation."""

    wall_seconds: float
    card_seconds: float
    tokens: int


@dataclass(frozen=True, slots=True)
class CaseVerdict:
    """Independent verdict bound to one submission and evaluator."""

    submission_digest: str
    status: Literal["passed", "failed", "evaluator_error"]
    metrics: tuple[tuple[str, str, float | int], ...]
    evaluation_cost: ResourceUsage | None
    evidence_digest: str


_SPEC_FIELDS = frozenset(item.name for item in fields(BenchmarkSpec))
_CASE_FIELDS = frozenset(item.name for item in fields(CaseSpec))
_ASSIGNMENT_FIELDS = frozenset(item.name for item in fields(CaseAssignment))
_SUBMISSION_FIELDS = frozenset(item.name for item in fields(Submission))
_USAGE_FIELDS = frozenset(item.name for item in fields(ResourceUsage))
_VERDICT_FIELDS = frozenset(item.name for item in fields(CaseVerdict))


def canonical_bytes(value: object) -> bytes:
    """Encode a value as canonical ASCII JSON.

    Raises:
        TypeError: If the value is not JSON-serialisable.
        ValueError: If the value contains a non-finite number.
    """
    text = json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return text.encode("ascii", "strict")


def canonical_digest(domain: str, value: object) -> str:
    """Return a domain-separated SHA-256 digest over canonical JSON."""
    return hashlib.sha256(canonical_bytes((domain, value))).hexdigest()


def require_digest(value: object, name: str) -> str:
    """Validate and return a lowercase 64-character SHA-256 hex digest."""
    if type(value) is not str or len(value) != 64 or any(char not in _HEX_DIGITS for char in value):
        raise ValueError(f"{name} must be 64 lowercase hex characters")
    return value


def _checked_identifier(value: object, name: str) -> str:
    if (
        type(value) is not str
        or not 1 <= len(value) <= 128
        or value[0] not in _ASCII_ALNUM
        or any(char not in _ID_CHARS for char in value[1:])
    ):
        raise ValueError(f"{name} must be a 1-128 character ASCII identifier")
    return value


def _checked_text(value: object, name: str, limit: int) -> str:
    if type(value) is not str or not value or value != value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be non-empty trimmed text without NUL")
    if len(value) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    return value


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError as exc:
        raise ValueError("numeric value must be finite") from exc


def _check_usage(cost: ResourceUsage) -> None:
    wall, card, tokens = cost.wall_seconds, cost.card_seconds, cost.tokens
    if not _finite_number(wall) or wall < 0 or not _finite_number(card) or card < 0:
        raise ValueError("evaluation_cost wall_seconds and card_seconds must be finite and non-negative")
    if type(tokens) is not int or tokens < 0:
        raise ValueError("evaluation_cost tokens must be a non-negative integer")


def _usage_from_json(value: object) -> ResourceUsage | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != _USAGE_FIELDS:
        raise ValueError("evaluation_cost must contain exactly wall_seconds, card_seconds and tokens")
    raw = ResourceUsage(value["wall_seconds"], value["card_seconds"], value["tokens"])
    _check_usage(raw)
    return ResourceUsage(float(raw.wall_seconds), float(raw.card_seconds), raw.tokens)


def _metric_from_json(row: object) -> tuple[str, str, float | int]:
    if isinstance(row, list) and len(row) == 3:
        name, unit, value = row
        if type(name) is str and type(unit) is str and _finite_number(value):
            return name, unit, value
    raise ValueError("verdict metrics entries must be [name, unit, finite value] arrays")


def _json_metric_pair(row: object) -> tuple[str, str]:
    if isinstance(row, list) and len(row) == 2:
        name, unit = row
        if type(name) is str and type(unit) is str:
            return name, unit
    raise ValueError("required_metrics entries must be [name, unit] arrays")


def _validate_case(case: CaseSpec) -> None:
    if type(case) is not CaseSpec:
        raise ValueError("case must be a CaseSpec value")
    _checked_identifier(case.task_id, "task_id")
    _checked_identifier(case.scenario, "scenario")
    require_digest(case.dataset_digest, "dataset_digest")
    require_digest(case.source_digest, "source_digest")
    _checked_text(case.instructions, "instructions", 65536)
    if type(case.required_metrics) is not tuple:
        raise ValueError("required_metrics must be a tuple")
    seen: set[str] = set()
    for entry in case.required_metrics:
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("required_metrics entries must be 2-tuples")
        name = _checked_text(entry[0], "metric name", 128)
        _checked_text(entry[1], "metric unit", 128)
        if name in seen:
            raise ValueError(f"duplicate required metric: {name}")
        seen.add(name)


def case_digest(case: CaseSpec) -> str:
    """Validate a case and return its domain-separated canonical digest."""
    _validate_case(case)
    return canonical_digest("mindie-ascend-case/1", asdict(case))


def case_body_digest(case: CaseSpec) -> str:
    """Return the case body digest; required metric order is immaterial."""
    _validate_case(case)
    body = (case.source_digest, case.scenario, case.instructions, tuple(sorted(case.required_metrics)))
    return canonical_digest("mindie-ascend-case-body/1", body)


def _check_assignment_entry(item: object) -> None:
    if type(item) is not CaseAssignment:
        raise ValueError("suite entries must be CaseAssignment values")
    if type(item.critical) is not bool:
        raise ValueError("suite entries must have a boolean critical flag")
    if type(item.split) is not str or item.split not in _SPLITS:
        raise ValueError("unsupported benchmark split")
    _checked_identifier(item.group_id, "group_id")
    case_digest(item.case)


def _check_suite_uniqueness(assignments: tuple[CaseAssignment, ...]) -> None:
    if len({item.case.dataset_digest for item in assignments}) != 1:
        raise ValueError("all cases must use the same dataset_digest")
    task_ids = [item.case.task_id for item in assignments]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("duplicate task_id in suite")
    group_splits: dict[str, str] = {}
    for item in assignments:
        if group_splits.setdefault(item.group_id, item.split) != item.split:
            raise ValueError("group_id maps to multiple splits")
    bodies = [case_body_digest(item.case) for item in assignments]
    if len(set(bodies)) != len(bodies):
        raise ValueError("duplicate case content across assignments")


def suite_digest(assignments: tuple[CaseAssignment, ...]) -> str:
    """Validate suite invariants and return the canonical suite digest."""
    if type(assignments) is not tuple or not assignments:
        raise ValueError("suite assignments must be a non-empty tuple")
    for item in assignments:
        _check_assignment_entry(item)
    _check_suite_uniqueness(assignments)
    return canonical_digest("mindie-ascend-suite/1", [asdict(item) for item in assignments])


def _check_submission_delivery(submission: Submission) -> None:
    if type(submission.status) is not str or submission.status not in _SUBMISSION_STATUSES:
        raise ValueError("unsupported submission status")
    if submission.status == "delivered":
        require_digest(submission.artifact_digest, "artifact_digest")
    elif submission.artifact_digest is not None:
        raise ValueError("artifact_digest is only allowed for delivered submissions")


def submission_digest(case: CaseSpec, submission: Submission) -> str:
    """Validate a submission against its case and return its digest."""
    expected_case = case_digest(case)
    if type(submission) is not Submission:
        raise ValueError("submission must be Submission")
    for field_name in _DIGEST_FIELDS:
        require_digest(getattr(submission, field_name), field_name)
    if type(submission.attempt_id) is not int or submission.attempt_id < 1:
        raise ValueError("attempt_id must be a positive int")
    if submission.case_digest != expected_case or submission.source_digest != case.source_digest:
        raise ValueError("submission digests do not match the case")
    _check_submission_delivery(submission)
    return canonical_digest("mindie-ascend-submission/1", asdict(submission))


def decode_verdict(data: object) -> CaseVerdict:
    """Decode a JSON verdict object into Bench's CaseVerdict container."""
    if not isinstance(data, dict) or set(data) != _VERDICT_FIELDS:
        raise ValueError("verdict must be an object with exactly the verdict fields")
    rows = data["metrics"]
    if not isinstance(rows, list):
        raise ValueError("verdict metrics must be an array")
    verdict = CaseVerdict(
        submission_digest=data["submission_digest"],
        status=data["status"],
        metrics=tuple(_metric_from_json(row) for row in rows),
        evaluation_cost=_usage_from_json(data["evaluation_cost"]),
        evidence_digest=data["evidence_digest"],
    )
    if verdict.status not in _VERDICT_STATUSES:
        raise ValueError(f"unsupported verdict status: {verdict.status!r}")
    require_digest(verdict.submission_digest, "submission_digest")
    require_digest(verdict.evidence_digest, "evidence_digest")
    return verdict


def _valid_metric_entry(entry: object, required: tuple[tuple[str, str], ...]) -> bool:
    if type(entry) is not tuple or len(entry) != 3:
        return False
    name, unit, value = entry
    if type(name) is not str or type(unit) is not str or not _finite_number(value):
        return False
    return (name, unit) in required


def _check_verdict_metrics(required: tuple[tuple[str, str], ...], verdict: CaseVerdict) -> None:
    metrics = verdict.metrics
    if type(metrics) is not tuple:
        raise ValueError("verdict metrics must be triples of required name, unit and finite value")
    names: list[str] = []
    for entry in metrics:
        if not _valid_metric_entry(entry, required):
            raise ValueError("verdict metrics must be triples of required name, unit and finite value")
        names.append(entry[0])
    if len(set(names)) != len(names):
        raise ValueError("duplicate metric name in verdict")
    if verdict.status == "passed" and set(names) != {name for name, _ in required}:
        raise ValueError("metrics must cover all required metrics exactly")


def _check_verdict_cost(verdict: CaseVerdict) -> None:
    cost = verdict.evaluation_cost
    if cost is None:
        if verdict.status != "evaluator_error":
            raise ValueError("evaluation_cost is required")
        return
    if type(cost) is not ResourceUsage:
        raise ValueError("evaluation_cost must be ResourceUsage or None")
    _check_usage(cost)


def verify_verdict(case: CaseSpec, submission: Submission, verdict: CaseVerdict) -> bool | None:
    """Validate verdict bindings and return pass, fail or evaluator_error=None."""
    if type(verdict) is not CaseVerdict or verdict.status not in _VERDICT_STATUSES:
        raise ValueError("verdict must be CaseVerdict with a valid status")
    if submission_digest(case, submission) != verdict.submission_digest:
        raise ValueError("submission digest mismatch")
    require_digest(verdict.evidence_digest, "evidence_digest")
    _check_verdict_cost(verdict)
    _check_verdict_metrics(case.required_metrics, verdict)
    if submission.status != "delivered":
        if verdict.metrics:
            raise ValueError("undelivered submission cannot include metrics")
        if verdict.status == "passed":
            raise ValueError("undelivered submission cannot be passed")
    return None if verdict.status == "evaluator_error" else verdict.status == "passed"


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeated JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_non_finite(token: str) -> object:
    raise ValueError(f"non-finite JSON constant: {token}")


def load_json_bytes(raw: bytes, *, max_bytes: int) -> object:
    """Parse bounded UTF-8 JSON without duplicate keys or non-finite values."""
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("JSON input must be bytes")
    if len(raw) > max_bytes:
        raise ValueError("JSON payload exceeds its byte bound")
    try:
        parsed: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("invalid benchmark JSON") from exc
    return parsed


def _decode_assignment(row: object) -> CaseAssignment:
    if not isinstance(row, dict):
        raise ValueError("assignment must be a JSON object")
    if not {"case", "group_id", "split"} <= set(row) or not set(row) <= _ASSIGNMENT_FIELDS:
        raise ValueError("invalid benchmark manifest fields")
    public = row["case"]
    if not isinstance(public, dict) or set(public) != _CASE_FIELDS:
        raise ValueError("invalid benchmark manifest fields")
    raw_metrics = public["required_metrics"]
    if not isinstance(raw_metrics, list):
        raise ValueError("required_metrics must be an array of [name, unit] pairs")
    metrics = tuple(_json_metric_pair(item) for item in raw_metrics)
    case_data = {key: value for key, value in public.items() if key != "required_metrics"}
    return CaseAssignment(
        case=CaseSpec(required_metrics=metrics, **case_data),
        group_id=row["group_id"],
        split=row["split"],
        critical=row.get("critical", False),
    )


def validate_exchange_manifest(spec: BenchmarkSpec, manifest: bytes) -> tuple[CaseAssignment, ...]:
    """Validate a JSON manifest against the exact benchmark identity."""
    spec.validate()
    data = load_json_bytes(manifest, max_bytes=_MAX_MANIFEST_BYTES)
    if not isinstance(data, dict) or set(data) != _MANIFEST_KEYS:
        raise ValueError("manifest must contain benchmark and assignments")
    benchmark = data["benchmark"]
    if not isinstance(benchmark, dict) or set(benchmark) != _SPEC_FIELDS:
        raise ValueError("benchmark field must be an object with exact benchmark fields")
    if BenchmarkSpec(**benchmark) != spec:
        raise ValueError("manifest does not match the benchmark")
    rows = data["assignments"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("assignments must be a non-empty JSON array")
    assignments = tuple(_decode_assignment(row) for row in rows)
    suite_digest(assignments)
    if assignments[0].case.dataset_digest != spec.dataset_digest:
        raise ValueError("case dataset_digest differs from the benchmark")
    return assignments


def validate_exchange_submission(case: CaseSpec, artifact: bytes) -> Submission:
    """Decode a submission artifact and verify its bindings to ``case``."""
    data = load_json_bytes(artifact, max_bytes=_MAX_RECORD_BYTES)
    if not isinstance(data, dict) or set(data) != _SUBMISSION_FIELDS:
        raise ValueError("invalid benchmark submission fields")
    submission = Submission(**data)
    submission_digest(case, submission)
    return submission


def validate_exchange_report(
    spec: BenchmarkSpec, case: CaseSpec, submission: Submission, report: bytes
) -> CaseVerdict:
    """Validate an evaluator report and return the verified verdict."""
    spec.validate()
    if case.dataset_digest != spec.dataset_digest:
        raise ValueError("case dataset_digest differs from the benchmark")
    data = load_json_bytes(report, max_bytes=_MAX_RECORD_BYTES)
    if not isinstance(data, dict) or set(data) != _REPORT_KEYS:
        raise ValueError("report must contain evaluator_digest and verdict")
    if data["evaluator_digest"] != spec.evaluator_digest:
        raise ValueError("report evaluator does not match the benchmark")
    verdict = decode_verdict(data["verdict"])
    verify_verdict(case, submission, verdict)
    return verdict


def manifest_document(spec: BenchmarkSpec, assignments: tuple[CaseAssignment, ...]) -> dict[str, Any]:
    """Validate and serialise assignments into a JSON-ready manifest."""
    spec.validate()
    suite_digest(assignments)
    if assignments[0].case.dataset_digest != spec.dataset_digest:
        raise ValueError("case dataset_digest differs from the benchmark")
    rows: list[dict[str, Any]] = []
    for item in assignments:
        row = asdict(item)
        case_wire = row["case"]
        case_wire["required_metrics"] = [[name, unit] for name, unit in item.case.required_metrics]
        rows.append(row)
    return {"benchmark": asdict(spec), "assignments": rows}


def submission_document(case: CaseSpec, submission: Submission) -> dict[str, Any]:
    """Validate and serialise one submission record."""
    submission_digest(case, submission)
    return asdict(submission)


def verdict_document(
    spec: BenchmarkSpec, case: CaseSpec, submission: Submission, verdict: CaseVerdict
) -> dict[str, Any]:
    """Validate and serialise one independent verdict report."""
    spec.validate()
    if case.dataset_digest != spec.dataset_digest:
        raise ValueError("case dataset_digest differs from the benchmark")
    verify_verdict(case, submission, verdict)
    body = asdict(verdict)
    body["metrics"] = [list(row) for row in verdict.metrics]
    return {"evaluator_digest": spec.evaluator_digest, "verdict": body}


def write_exchange_json(path: Path, document: dict[str, Any]) -> None:
    """Write deterministic pretty JSON through a private temporary sibling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "BenchmarkSpec",
    "CaseAssignment",
    "CaseSpec",
    "CaseVerdict",
    "ResourceUsage",
    "Submission",
    "canonical_bytes",
    "canonical_digest",
    "case_body_digest",
    "case_digest",
    "decode_verdict",
    "load_json_bytes",
    "manifest_document",
    "require_digest",
    "submission_digest",
    "submission_document",
    "suite_digest",
    "validate_exchange_manifest",
    "validate_exchange_report",
    "validate_exchange_submission",
    "verdict_document",
    "verify_verdict",
    "write_exchange_json",
]
