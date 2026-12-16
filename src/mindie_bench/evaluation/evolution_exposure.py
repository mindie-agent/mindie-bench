"""Atomic cross-plan source exposure reservations.

[Role] Register per-source caps and reserve one screening use per protected
source group before any task is dispatched.
[Invariants] Retries with the same screening ID are idempotent; a full group
rejects the whole reservation without partial decrements; concurrent writers
serialise through a lock file.
[Timeouts & Locks] Short local file lock in the ledger directory; no network.
[Side-Effect Policy] Writes only the explicitly configured ledger path.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from mindie_bench.evaluation.evolution_protocol import canonical_digest, safe_identifier

EXPOSURE_SCHEMA = "mindie-bench/exposure-ledger/1"
_PROCESS_LOCK = threading.Lock()


class ExposureLimitError(ValueError):
    """Raised before dispatch when a protected source has no remaining quota."""


class ExposureConflictError(ValueError):
    """Raised when one screening ID is reused with conflicting caps or groups."""


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with _PROCESS_LOCK:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX)
            except ImportError:  # pragma: no cover - Windows fallback is best effort
                pass
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_UN)
            except ImportError:
                pass
            os.close(descriptor)


def _empty() -> dict[str, Any]:
    return {"schema_version": EXPOSURE_SCHEMA, "groups": {}}


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _empty()
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != EXPOSURE_SCHEMA
        or not isinstance(document.get("groups"), dict)
    ):
        raise ValueError("invalid exposure ledger")
    expected_digest = canonical_digest(
        {key: value for key, value in document.items() if key != "ledger_digest"}
    )
    if document.get("ledger_digest") != expected_digest:
        raise ValueError("invalid exposure ledger digest")
    for group, record in document["groups"].items():
        if (
            not isinstance(group, str)
            or not group
            or not isinstance(record, dict)
            or type(record.get("cap")) is not int
            or record["cap"] < 1
            or not isinstance(record.get("screenings"), list)
            or not all(isinstance(item, str) and item for item in record["screenings"])
        ):
            raise ValueError(f"invalid exposure group record: {group!r}")
    return document


def _save(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = canonical_digest(document)
    payload = dict(document)
    payload["ledger_digest"] = digest
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _normalize_caps(caps: Mapping[str, int]) -> dict[str, int]:
    normalized: dict[str, int] = {}
    if not caps:
        raise ValueError("exposure reservation requires at least one protected source group")
    for group, cap in caps.items():
        if type(group) is not str or not group:
            raise ValueError("source group names must be nonempty strings")
        if type(cap) is not int or cap < 1:
            raise ValueError("exposure caps must be positive integers")
        normalized[group] = cap
    return normalized


def _already_reserved(document: dict[str, Any], screening_id: str, caps: Mapping[str, int]) -> bool:
    expected_groups = set(caps)
    reserved_groups = {
        group
        for group, record in document["groups"].items()
        if screening_id in record.get("screenings", [])
    }
    if reserved_groups and reserved_groups != expected_groups:
        raise ExposureConflictError(
            "screening ID is already reserved for a different source group set"
        )
    return bool(reserved_groups)


def validate_exposure(
    path: Path | None,
    screening_id: str,
    caps: Mapping[str, int],
    *,
    prior_usage: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Check that every planned source group can be reserved without mutating."""
    safe_identifier(screening_id, "screening_id")
    normalized = _normalize_caps(caps)
    prior = {str(key): int(value) for key, value in (prior_usage or {}).items()}
    if path is not None and path.exists():
        with _locked(path):
            document = _load(path)
            return _validate_document(
                document, screening_id, normalized, prior_usage=prior
            )
    remaining: dict[str, int] = {}
    for group, cap in normalized.items():
        used = prior.get(group, 0)
        if used < 0:
            raise ValueError("prior exposure usage cannot be negative")
        if used >= cap:
            raise ExposureLimitError(
                f"source group {group!r} is exhausted: {used}/{cap} exposures already used"
            )
        remaining[group] = cap - used
    return {
        "ok": True,
        "screening_id": screening_id,
        "caps": normalized,
        "remaining": remaining,
        "ledger": str(path) if path is not None else None,
    }


def _validate_document(
    document: dict[str, Any],
    screening_id: str,
    caps: Mapping[str, int],
    *,
    prior_usage: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    prior = dict(prior_usage or {})
    if any(value < 0 for value in prior.values()):
        raise ValueError("prior exposure usage cannot be negative")
    for group, cap in caps.items():
        record = document["groups"].get(group)
        if record is not None and record["cap"] != cap:
            raise ExposureConflictError(
                f"exposure cap for {group!r} changed from {record['cap']} to {cap}"
            )
    if _already_reserved(document, screening_id, caps):
        return {
            "ok": True,
            "screening_id": screening_id,
            "caps": dict(caps),
            "already_reserved": True,
            "remaining": {
                group: document["groups"][group]["cap"]
                - len(document["groups"][group]["screenings"])
                for group in caps
            },
        }
    remaining: dict[str, int] = {}
    for group, cap in caps.items():
        record = document["groups"].get(group)
        if record is not None:
            used = len(record["screenings"]) + prior.get(group, 0)
        else:
            used = prior.get(group, 0)
        if used >= cap:
            raise ExposureLimitError(
                f"source group {group!r} is exhausted: {used}/{cap} exposures already used"
            )
        remaining[group] = cap - used
    return {
        "ok": True,
        "screening_id": screening_id,
        "caps": dict(caps),
        "remaining": remaining,
    }


def reserve_exposure(
    path: Path,
    screening_id: str,
    caps: Mapping[str, int],
) -> dict[str, Any]:
    """Atomically reserve one use of every source group for a screening ID."""
    safe_identifier(screening_id, "screening_id")
    normalized = _normalize_caps(caps)
    with _locked(path):
        document = _load(path)
        result = _validate_document(document, screening_id, normalized)
        if result.get("already_reserved"):
            return result
        for group, cap in normalized.items():
            record = document["groups"].setdefault(
                group, {"cap": cap, "screenings": []}
            )
            record["screenings"].append(screening_id)
        _save(path, document)
        return {
            "ok": True,
            "screening_id": screening_id,
            "caps": normalized,
            "already_reserved": False,
            "remaining": {
                group: document["groups"][group]["cap"]
                - len(document["groups"][group]["screenings"])
                for group in normalized
            },
        }


def ledger_usage(path: Path | None) -> dict[str, dict[str, Any]]:
    """Return a read-only summary of each source group's usage."""
    if path is None or not path.exists():
        return {}
    with _locked(path):
        document = _load(path)
    return {
        group: {
            "cap": record["cap"],
            "used": len(record["screenings"]),
            "screenings": list(record["screenings"]),
        }
        for group, record in sorted(document["groups"].items())
    }


__all__ = [
    "EXPOSURE_SCHEMA",
    "ExposureConflictError",
    "ExposureLimitError",
    "ledger_usage",
    "reserve_exposure",
    "validate_exposure",
]
