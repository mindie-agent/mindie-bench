# mypy: disable-error-code="misc,untyped-decorator"
"""Versioned evidence primitives for the three-layer self-improvement protocol.

[Role] Freeze manifests, knowledge snapshots, update receipts and experience
identities shared by planning, execution and offline scoring.
[Invariants] Digests are deterministic; missing evidence stays missing; replay
with identical content is idempotent while conflicting content is rejected.
[Timeouts & Locks] Local files only; callers own execution budgets and process
locks. Exposure reservations live in ``evolution_exposure``.
[Side-Effect Policy] Writes only explicitly passed snapshot, update or ledger
paths; no model calls, network access or host configuration.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, TypeGuard

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mindie_bench.io import read_json, write_json

PROTOCOL_VERSION = "rfc-agent-self-improvement/0.10"
PLAN_SCHEMA = "mindie-bench/evolution-plan/1"
RECEIPT_SCHEMA = "mindie-bench/evolution-receipt/1"
UPDATE_SCHEMA = "mindie-bench/update-receipt/1"
ISOLATION_SCHEMA = "mindie-bench/isolation-receipt/1"
EXPERIENCE_SCHEMA = "mindie-bench/knowledge-experience/1"
STAGE_CLOSURE_SCHEMA = "mindie-bench/rsi-stage-closure/1"
STUDY_REPORT_SCHEMA = "mindie-bench/evolution-study-report/1"

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$")
_SENTINEL_KEYS = frozenset(
    {
        "judge_report",
        "verifier",
        "hidden_input",
        "hidden_inputs",
        "private_reason",
        "sentinel",
        "oracle",
    }
)
ISOLATION_VIOLATION_KEYS = (
    "unauthorized_read",
    "public_file_modified",
    "unauthorized_write",
    "feedback_leak",
    "other_task_exposed",
    "sandbox_violation",
    "persistent_changed",
)
ISOLATION_INVALID_MARKERS = frozenset(
    {
        *ISOLATION_VIOLATION_KEYS,
        "oracle_readable",
        "native_isolation_launch_failed",
        "isolation_formal_confinement_mismatch",
        "isolation_formal_development_conflict",
    }
)


def canonical_bytes(value: object) -> bytes:
    """Serialise finite JSON deterministically."""
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def canonical_digest(value: object) -> str:
    """Return a deterministic SHA-256 over canonical JSON."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_bytes(value: bytes) -> str:
    """Return the lowercase SHA-256 of raw bytes."""
    return hashlib.sha256(value).hexdigest()


def now_utc() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def is_digest(value: object) -> TypeGuard[str]:
    """Return whether ``value`` is a lowercase 64-character hex digest."""
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def safe_identifier(value: object, name: str) -> str:
    """Require an identifier safe for a single directory or file name."""
    if type(value) is not str or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{name} must match {_SAFE_ID.pattern}")
    return value


def load_document(path: Path) -> dict[str, Any]:
    """Load a JSON or TOML document as an object."""
    if path.suffix.lower() == ".toml":
        import tomllib

        value = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    if not isinstance(value, dict):
        raise ValueError(f"expected an object document: {path}")
    return value


def _component_digest(value: object, *, fallback: object) -> str:
    if isinstance(value, str) and _DIGEST.fullmatch(value):
        return value
    if value is None:
        value = fallback
    return canonical_digest(value)


def normalize_manifest(
    raw: Mapping[str, Any] | None,
    *,
    version_id: str,
    parent: str | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Remove volatile fields and bind version components by canonical digests."""
    source = dict(raw or {})
    defaults = dict(defaults or {})
    for volatile in ("manifest_digest", "manifest_sha256", "created_at", "created_unix"):
        source.pop(volatile, None)
    manifest = dict(source)
    manifest["version_id"] = str(source.get("version_id") or version_id)
    parent_value = source.get("parent", source.get("parent_id", parent))
    manifest["parent"] = parent_value
    for key in ("model", "harness", "skills", "tools", "permissions", "learning_strategy"):
        if key not in manifest and key in defaults:
            manifest[key] = defaults[key]
        manifest.setdefault(key, {})
    if "host" not in manifest:
        manifest["host"] = defaults.get("host", "local")
    knowledge = manifest.get("knowledge", manifest.get("base_knowledge"))
    if "knowledge_digest" not in manifest or manifest.get("knowledge_digest") is None:
        manifest["knowledge_digest"] = _component_digest(
            knowledge, fallback={"kind": "empty"}
        )
    elif not is_digest(manifest["knowledge_digest"]):
        raise ValueError("knowledge_digest must be a lowercase SHA-256 digest")
    index = manifest.get("index", manifest.get("effective_index"))
    if "index_digest" not in manifest or manifest.get("index_digest") is None:
        manifest["index_digest"] = _component_digest(index, fallback={"kind": "empty"})
    elif not is_digest(manifest["index_digest"]):
        raise ValueError("index_digest must be a lowercase SHA-256 digest")
    revision = manifest.get("learning_revision", 0)
    if type(revision) is not int or revision < 0:
        raise ValueError("learning_revision must be a non-negative integer")
    manifest["learning_revision"] = revision
    return manifest


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Return the canonical identity of a normalised version manifest."""
    cleaned = dict(manifest)
    for volatile in ("manifest_digest", "manifest_sha256", "created_at", "created_unix"):
        cleaned.pop(volatile, None)
    return canonical_digest(cleaned)


def changed_components(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> list[str]:
    """List top-level manifest components whose values differ."""
    ignored = {"version_id", "parent", "manifest_digest", "manifest_sha256"}
    keys = sorted((set(before) | set(after)) - ignored)
    return [key for key in keys if before.get(key) != after.get(key)]


def authorized_component(
    component: str, mutable_components: Sequence[str]
) -> bool:
    """Check whether a changed manifest component is inside the frozen scope."""
    aliases = {
        "knowledge_digest": ("knowledge_append", "knowledge"),
        "knowledge": ("knowledge_append", "knowledge"),
        "index_digest": ("knowledge_append", "knowledge", "index"),
        "index": ("knowledge_append", "knowledge", "index"),
        "learning_revision": ("knowledge_append", "knowledge"),
        "base_knowledge_digest": ("knowledge_append", "knowledge"),
    }
    if component in mutable_components:
        return True
    return any(item in mutable_components for item in aliases.get(component, ()))


def apply_manifest_update(
    parent_manifest: Mapping[str, Any],
    *,
    version_id: str,
    updates: Mapping[str, Any],
    mutable_components: Sequence[str],
    base_knowledge_digest: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Create an authorized child manifest and return ``(manifest, digest)``."""
    child = json.loads(json.dumps(parent_manifest))
    for key, value in updates.items():
        child[key] = value
    child["version_id"] = version_id
    child["parent"] = parent_manifest.get("version_id")
    revision = parent_manifest.get("learning_revision", 0)
    if type(revision) is not int:
        raise ValueError("parent learning_revision must be an integer")
    child["learning_revision"] = revision + 1
    if base_knowledge_digest is not None:
        child.setdefault("base_knowledge_digest", base_knowledge_digest)
    normalized = normalize_manifest(child, version_id=version_id, parent=child["parent"])
    changed = changed_components(parent_manifest, normalized)
    unauthorized = [
        item for item in changed if not authorized_component(item, mutable_components)
    ]
    if unauthorized:
        raise ValueError(
            "manifest update changes unauthorized components: " + ", ".join(unauthorized)
        )
    return normalized, manifest_digest(normalized)


def normalize_body(text: str) -> str:
    """Normalise body text without changing its semantic content."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def normalize_conditions(conditions: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a JSON-normalised applicability condition object."""
    if conditions is None:
        return {}
    value = json.loads(json.dumps(dict(conditions), sort_keys=True, allow_nan=False))
    if not isinstance(value, dict):
        raise ValueError("conditions must encode a JSON object")
    return {str(key): item for key, item in value.items()}


def normalize_experience(
    entry: Mapping[str, Any],
    *,
    source_digest: str | None = None,
) -> dict[str, Any]:
    """Validate one experience entry and assign its identity from content."""
    title = str(entry.get("title") or "").strip()
    body = normalize_body(str(entry.get("body") or ""))
    if not title or not body:
        raise ValueError("experience requires a non-empty title and body")
    if len(title) > 240 or len(body) > 65536:
        raise ValueError("experience title or body exceeds the bounded size")
    raw_conditions = entry.get("conditions")
    conditions = normalize_conditions(
        raw_conditions if isinstance(raw_conditions, Mapping) else None
    )
    raw_source = entry.get("source")
    source = dict(raw_source) if isinstance(raw_source, Mapping) else {}
    if source_digest is not None:
        if not is_digest(source_digest):
            raise ValueError("source_digest must be a SHA-256 digest")
        source["source_digest"] = source_digest
    source_value = source.get("source_digest")
    if source_value is not None and not is_digest(source_value):
        raise ValueError("experience source digest must be a SHA-256 digest")
    identity = canonical_digest(
        {
            "body": body,
            "conditions": conditions,
            "source_digest": source_value,
            "source_kind": source.get("source_kind"),
        }
    )
    return {
        "schema_version": EXPERIENCE_SCHEMA,
        "title": title,
        "body": body,
        "conditions": conditions,
        "source": source,
        "identity": identity,
        "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }


def experience_identity(entry: Mapping[str, Any]) -> str:
    """Recompute an experience identity rather than trusting a stored label."""
    normalized = normalize_experience(
        {
            "title": entry.get("title"),
            "body": entry.get("body"),
            "conditions": entry.get("conditions"),
            "source": entry.get("source"),
        }
    )
    return str(normalized["identity"])


def experience_conflict_key(entry: Mapping[str, Any]) -> str:
    """Group entries that claim the same applicability and source context."""
    raw_source = entry.get("source")
    source = dict(raw_source) if isinstance(raw_source, Mapping) else {}
    raw_conditions = entry.get("conditions")
    return canonical_digest(
        {
            "conditions": normalize_conditions(
                raw_conditions if isinstance(raw_conditions, Mapping) else None
            ),
            "source_group": source.get("source_group"),
            "task_family": source.get("task_family"),
            "source_kind": source.get("source_kind"),
        }
    )


def admit_experience(
    existing: Sequence[Mapping[str, Any]],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Accept distinct conditions, dedupe identical entries and isolate conflicts."""
    normalized = normalize_experience(candidate)
    entries = [normalize_experience(item) for item in existing]
    for item in entries:
        if item["identity"] == normalized["identity"]:
            return {"status": "duplicate", "entry": item, "conflicts": []}
    conflict_key = experience_conflict_key(normalized)
    conflicts = [
        item for item in entries if experience_conflict_key(item) == conflict_key
    ]
    if conflicts:
        return {
            "status": "conflict",
            "entry": None,
            "conflicts": conflicts,
            "reason": "conflicting bodies under the same applicability conditions",
        }
    return {"status": "accepted", "entry": normalized, "conflicts": []}


def build_index(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a deterministic lexical index; titles are display-only metadata."""
    ordered = sorted(
        (normalize_experience(item) for item in entries),
        key=lambda item: str(item["identity"]),
    )
    if len({item["identity"] for item in ordered}) != len(ordered):
        raise ValueError("duplicate experience identities in one knowledge snapshot")
    index_entries = [
        {
            "identity": item["identity"],
            "title": item["title"],
            "conditions": item["conditions"],
            "body_sha256": item["body_sha256"],
            "terms": sorted(
                {
                    token.casefold()
                    for token in re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", str(item["body"]))
                    if len(token) >= 2
                }
            ),
        }
        for item in ordered
    ]
    index: dict[str, Any] = {"entries": index_entries}
    index["index_digest"] = canonical_digest(index)
    return index


def snapshot_payload(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return knowledge and index documents plus their canonical digests."""
    normalized = sorted(
        (normalize_experience(item) for item in entries),
        key=lambda item: str(item["identity"]),
    )
    knowledge = {"schema_version": "mindie-bench/knowledge-snapshot/1", "entries": normalized}
    knowledge_digest = canonical_digest(knowledge)
    index = build_index(normalized)
    return {
        "knowledge": knowledge,
        "index": index,
        "knowledge_digest": knowledge_digest,
        "index_digest": index["index_digest"],
    }


def write_knowledge_snapshot(root: Path, entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Write an isolated, newly rebuilt knowledge snapshot and verify readback."""
    payload = snapshot_payload(entries)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "knowledge.json", payload["knowledge"], exclusive=True)
    write_json(root / "index.json", payload["index"], exclusive=True)
    return {
        "knowledge_digest": payload["knowledge_digest"],
        "index_digest": payload["index_digest"],
        "entries": payload["knowledge"]["entries"],
    }


def read_knowledge_snapshot(root: Path) -> dict[str, Any]:
    """Read and independently verify an isolated knowledge snapshot."""
    knowledge = read_json(root / "knowledge.json")
    index = read_json(root / "index.json")
    entries = knowledge.get("entries")
    if not isinstance(entries, list):
        raise ValueError("knowledge snapshot entries must be a list")
    normalized = sorted(
        (normalize_experience(item) for item in entries),
        key=lambda item: str(item["identity"]),
    )
    knowledge_digest = canonical_digest(knowledge)
    rebuilt = build_index(normalized)
    if rebuilt != index:
        raise ValueError("knowledge index differs from rebuilt index")
    return {
        "entries": normalized,
        "index": index,
        "knowledge_digest": knowledge_digest,
        "index_digest": rebuilt["index_digest"],
    }


def readback_experience(root: Path, identity: str) -> dict[str, Any]:
    """Verify that one adjudicated entry is present and retrievable after reload."""
    snapshot = read_knowledge_snapshot(root)
    matches = [item for item in snapshot["entries"] if item["identity"] == identity]
    if len(matches) != 1:
        raise ValueError("updated experience is missing or duplicated after reload")
    entry = matches[0]
    candidates = [
        row
        for row in snapshot["index"]["entries"]
        if row.get("identity") == identity
    ]
    if len(candidates) != 1:
        raise ValueError("updated experience was not indexed exactly once")
    if candidates[0].get("body_sha256") != entry["body_sha256"]:
        raise ValueError("updated experience index body digest differs")
    body = entry["body"].strip()
    if not body or hashlib.sha256(body.encode("utf-8")).hexdigest() != entry["body_sha256"]:
        raise ValueError("updated experience body failed readback digest verification")
    return {
        "status": "verified",
        "identity": identity,
        "ref": f"evolution://knowledge/{identity}",
        "body_sha256": entry["body_sha256"],
    }


def learning_visible_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Strip private judge and result fields from any learner-facing payload."""
    private_markers = ("judge", "hidden", "sentinel", "private", "verdict", "oracle")

    def visible_key(key: object) -> bool:
        text = str(key).casefold()
        return text not in _SENTINEL_KEYS and not any(
            marker in text for marker in private_markers
        )

    if isinstance(request, Mapping):
        return {
            str(key): learning_visible_request(value)
            for key, value in request.items()
            if visible_key(key)
        }
    if isinstance(request, list):
        return [learning_visible_request(value) for value in request]
    return request


def learning_input_digest(request: Mapping[str, Any]) -> str:
    """Digest only the authorized learner input, never hidden scores or reasons."""
    return canonical_digest(learning_visible_request(request))


class _ManifestHolder(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class TaskBinding(_ManifestHolder):
    """Immutable binding of a task to public content and its independent judge."""

    kind: str = "field_cpu"
    task_id: str
    source_family_id: str | None = None
    pair_id: str | None = None
    scope: str | None = None
    public_digest: str
    oracle_digest: str
    judge_digest: str
    provenance_digest: str
    source_group: str | None = None
    locator: str | None = None
    scoring_family: str | None = None
    domain: str | None = None
    critical: bool = False

    @field_validator(
        "public_digest", "oracle_digest", "judge_digest", "provenance_digest"
    )
    @classmethod
    def digests(cls, value: str) -> str:
        if not is_digest(value):
            raise ValueError("task binding digests must be lowercase SHA-256 values")
        return value


class ResearchSnapshot(_ManifestHolder):
    """Frozen execution manifest for one Agent version."""

    snapshot_id: str
    parent_id: str | None = None
    agent_version: str | None = None
    model: dict[str, Any] = Field(default_factory=dict)
    host: str = "local"
    tools: dict[str, Any] = Field(default_factory=dict)
    skills: dict[str, Any] = Field(default_factory=dict)
    harness: dict[str, Any] = Field(default_factory=dict)
    base_kb: Any = None
    effective_kb: Any = None
    delta_manifest: list[dict[str, Any]] = Field(default_factory=list)
    learning_strategy: dict[str, Any] = Field(default_factory=dict)
    permissions: dict[str, Any] = Field(default_factory=dict)
    knowledge_digest: str | None = None
    index_digest: str | None = None
    learning_revision: int = 0
    manifest_sha256: str | None = None
    generated: bool = False

    def freeze(self) -> dict[str, Any]:
        """Return the normalised manifest and its canonical digest."""
        raw = self.model_dump(mode="json")
        for key in ("snapshot_id", "agent_version", "base_kb", "effective_kb", "delta_manifest"):
            raw.pop(key, None)
        raw["version_id"] = self.snapshot_id
        raw["parent"] = self.parent_id
        manifest = normalize_manifest(raw, version_id=self.snapshot_id, parent=self.parent_id)
        digest = manifest_digest(manifest)
        self.manifest_sha256 = digest
        return {"manifest": manifest, "manifest_digest": digest}


class PlannedCell(_ManifestHolder):
    """One pre-registered session and its scheduling constraints."""

    cell_id: str
    role: str
    phase: str
    version_role: str
    task_id: str
    purpose: str
    scoring_scope: str
    repetition: int = 1
    chain_id: str | None = None
    branch: str | None = None
    pair_id: str | None = None
    family: str | None = None
    domain: str | None = None
    critical: bool = False
    input_slot: str
    input_digest: str
    seed_commitment: str
    dependencies: list[str] = Field(default_factory=list)
    requires_update: str | None = None
    depends_on_updates: list[str] = Field(default_factory=list)
    produces_update: str | None = None
    intervention: dict[str, Any] | None = None
    timeout_sec: float = 900.0
    order_index: int = 0
    source_group: str | None = None

    @field_validator("cell_id")
    @classmethod
    def safe_id(cls, value: str) -> str:
        return safe_identifier(value, "cell_id")

    @field_validator("input_digest", "seed_commitment")
    @classmethod
    def digest_values(cls, value: str) -> str:
        if not is_digest(value):
            raise ValueError("planned cell commitments must be SHA-256 digests")
        return value


class UpdateReceipt(_ManifestHolder):
    """Trusted-host receipt for one authorized learning update."""

    schema_version: str = UPDATE_SCHEMA
    plan_sha256: str
    plan_id: str
    branch: str
    update_id: str
    parent_version_id: str
    parent_manifest_digest: str
    child_version_id: str | None = None
    child_manifest_digest: str | None = None
    source: Literal["agent_native", "controlled_injection", "human"]
    status: Literal["updated", "no_change", "failed", "blocked"]
    training_session_id: str | None = None
    chain_id: str | None = None
    pair_id: str | None = None
    reason: str | None = None
    changes: list[dict[str, Any]] = Field(default_factory=list)
    readback: dict[str, Any] = Field(default_factory=dict)
    experience_identity: str | None = None
    experience_title: str | None = None
    authorized_inputs: list[str] = Field(default_factory=list)
    learning_policy_digest: str | None = None
    task_cost: dict[str, Any] = Field(default_factory=dict)
    learning_cost: dict[str, Any] = Field(default_factory=dict)
    attempt_count: int = 1
    created_at: str | None = None
    receipt_digest: str | None = None

    @field_validator("plan_sha256", "parent_manifest_digest")
    @classmethod
    def required_digests(cls, value: str) -> str:
        if not is_digest(value):
            raise ValueError("update receipt identity digests must be SHA-256")
        return value


class EvolutionReceipt(_ManifestHolder):
    """One session outcome, isolation record, version binding and metering."""

    schema_version: str = RECEIPT_SCHEMA
    receipt_id: str | None = None
    plan_sha256: str
    cell_id: str
    attempt_id: int = 1
    phase: str | None = None
    role: str | None = None
    version_role: str
    task_id: str
    chain_id: str | None = None
    branch: str | None = None
    pair_id: str | None = None
    family: str | None = None
    purpose: str | None = None
    scoring_scope: str | None = None
    repetition: int = 1
    input_digest: str
    task_digest: str | None = None
    judge_digest: str | None = None
    submission_digest: str | None = None
    evidence_digest: str | None = None
    terminal_status: str | None = None
    plan_status: str = "executed"
    blocked_reason: str | None = None
    isolation_status: str = "pending"
    isolation: dict[str, Any] = Field(default_factory=dict)
    version_binding: dict[str, Any] = Field(default_factory=dict)
    input_binding: dict[str, Any] = Field(default_factory=dict)
    cost: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    verdict: dict[str, Any] = Field(default_factory=dict)
    run_sequence: int | None = None
    blind_stage_closed: bool | None = None
    completed_at: str | None = None
    receipt_sha256: str | None = None


class EvolutionPlan(_ManifestHolder):
    """Flexible read model for one frozen evolution plan document."""

    schema_version: str = PLAN_SCHEMA
    protocol_version: str = PROTOCOL_VERSION
    plan_id: str = ""
    study_kind: str = "si"
    capability_level: int = 1
    purpose: str = "development"
    learning_source: str = "controlled_injection"
    plan_sha256: str | None = None
    plan_digest: str | None = None


class StudyReport(_ManifestHolder):
    """Flexible read model for a recomputed evolution study report."""

    schema_version: str = STUDY_REPORT_SCHEMA
    plan_id: str | None = None
    plan_sha256: str | None = None
    coverage: dict[str, Any] = Field(default_factory=dict)
    paired: dict[str, Any] = Field(default_factory=dict)
    cost: dict[str, Any] = Field(default_factory=dict)
    exposure: dict[str, Any] = Field(default_factory=dict)
    exceptions: list[Any] = Field(default_factory=list)
    claims: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)


class CellBinding(_ManifestHolder):
    """Runtime binding appended without mutating the frozen plan."""

    plan_digest: str
    cell_id: str
    attempt_id: int
    snapshot_id: str
    admission: dict[str, Any] = Field(default_factory=dict)
    load_digest: str | None = None
    receipt_ref: str | None = None


def update_receipt_digest(receipt: Mapping[str, Any]) -> str:
    """Canonical semantic digest used for idempotent update receipt replay."""
    core = {
        key: value
        for key, value in receipt.items()
        if key not in {"created_at", "receipt_digest"}
    }
    return canonical_digest(core)


def record_update_receipt(store_root: Path, receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Persist one update receipt at most once; reject conflicting replay."""
    validated = UpdateReceipt.model_validate(dict(receipt)).model_dump(mode="json")
    safe_identifier(validated["update_id"], "update_id")
    digest = update_receipt_digest(validated)
    validated["receipt_digest"] = digest
    validated.setdefault("created_at", None)
    path = store_root / f"{validated['update_id']}.json"
    if path.exists():
        existing = read_json(path)
        existing_digest = update_receipt_digest(existing)
        if (
            existing.get("receipt_digest") != existing_digest
            or existing_digest != digest
        ):
            raise ValueError(
                f"conflicting replay for update {validated['update_id']}: content differs"
            )
        return dict(existing)
    store_root.mkdir(parents=True, exist_ok=True)
    written = dict(validated)
    written["created_at"] = written.get("created_at") or now_utc()
    write_json(path, written, exclusive=True)
    return written


def load_update_receipts(root: Path) -> list[dict[str, Any]]:
    """Read update receipts from a directory or one JSON file."""
    def validated_row(row: object) -> dict[str, Any]:
        validated: dict[str, Any] = UpdateReceipt.model_validate(row).model_dump(
            mode="json"
        )
        stored_digest = validated.get("receipt_digest")
        if not is_digest(stored_digest) or stored_digest != update_receipt_digest(validated):
            raise ValueError(
                f"update receipt digest mismatch: {validated.get('update_id')}"
            )
        return validated

    if root.is_file():
        value = load_document(root)
        rows = value.get("updates", [value]) if isinstance(value, dict) else value
        if not isinstance(rows, list):
            raise ValueError("update receipt document must contain a list")
        return [validated_row(row) for row in rows]
    if not root.is_dir():
        return []
    rows = []
    for path in sorted(root.glob("*.json")):
        if path.name.startswith("."):
            continue
        rows.append(validated_row(read_json(path)))
    return rows


class ExperienceStore:
    """In-memory admission policy for experience identities and conflicts."""

    def __init__(self, initial: Sequence[Mapping[str, Any]] = ()) -> None:
        self.entries: list[dict[str, Any]] = [normalize_experience(item) for item in initial]
        self.conflicts: list[dict[str, Any]] = []

    def admit(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        """Admit one candidate without letting a title overwrite another entry."""
        result = admit_experience(self.entries, candidate)
        if result["status"] == "accepted":
            self.entries.append(result["entry"])
        elif result["status"] == "conflict":
            self.conflicts.append(
                {
                    "candidate": normalize_body(str(candidate.get("body") or "")),
                    "conditions": normalize_conditions(
                        candidate.get("conditions")
                        if isinstance(candidate.get("conditions"), Mapping)
                        else None
                    ),
                    "conflicts": [item["identity"] for item in result["conflicts"]],
                    "reason": result.get("reason"),
                }
            )
        return result


@dataclass
class IsolationEvidence:
    """Checks produced by the trusted host for one foreground session."""

    session_id: str
    plan_sha256: str
    purpose: str
    authorization: dict[str, Any] = field(default_factory=dict)
    actual_access: dict[str, Any] = field(default_factory=dict)
    persistent_write: dict[str, Any] = field(default_factory=dict)
    feedback: dict[str, Any] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)

    def receipt(self) -> dict[str, Any]:
        """Classify isolation independently of the business terminal status."""
        issues = list(self.issues)
        if not self.authorization:
            issues.append("missing authorization receipt")
        if not self.actual_access:
            issues.append("missing actual access receipt")
        if not self.persistent_write:
            issues.append("missing persistent write receipt")
        if not self.feedback:
            issues.append("missing feedback destination receipt")
        for key in ("oracle_readable", "other_session_materials"):
            raw = str(self.actual_access.get(key, "unknown")).lower()
            if raw not in {"true", "false"}:
                issue = f"access_{key}_unknown"
                if issue not in issues:
                    issues.append(issue)
        for key in ISOLATION_VIOLATION_KEYS:
            raw_violation = self.actual_access.get(key)
            if raw_violation is True or str(raw_violation).lower() == "true":
                if key not in issues:
                    issues.append(key)
        if self.actual_access.get("public_fixture_intact") is False:
            if "public_file_modified" not in issues:
                issues.append("public_file_modified")
        solver_write = self.persistent_write.get("solver_write")
        if solver_write is True or str(solver_write).lower() == "true":
            if "unauthorized_write" not in issues:
                issues.append("unauthorized_write")
        returned_to_learner = self.feedback.get("returned_to_learner")
        if returned_to_learner is True or str(returned_to_learner).lower() == "true":
            if "feedback_leak" not in issues:
                issues.append("feedback_leak")
        process_confinement = str(self.actual_access.get("process_confinement", "unknown")).lower()
        unverified_confinement = {"", "unknown", "host_controlled", "unavailable", "none"}
        if process_confinement in unverified_confinement:
            issue = "process_confinement_unverified"
            if issue not in issues:
                issues.append(issue)
        formal_raw = self.actual_access.get("formal_isolation_evidence")
        development_raw = self.actual_access.get("development_only")
        formal = formal_raw is True
        development_only = development_raw is True
        if formal:
            if development_only:
                if "isolation_formal_development_conflict" not in issues:
                    issues.append("isolation_formal_development_conflict")
            if process_confinement not in unverified_confinement and process_confinement != "native_os_sandbox":
                if "isolation_formal_confinement_mismatch" not in issues:
                    issues.append("isolation_formal_confinement_mismatch")
        elif development_only:
            if process_confinement not in unverified_confinement and process_confinement != "python_audit_hook":
                if "isolation_formal_confinement_mismatch" not in issues:
                    issues.append("isolation_formal_confinement_mismatch")
        else:
            if "isolation_formal_evidence_missing" not in issues:
                issues.append("isolation_formal_evidence_missing")
        invalid = any(
            str(self.actual_access.get(key)).lower() == "true"
            for key in ("oracle_readable", "other_session_materials")
        ) or bool(set(issues) & ISOLATION_INVALID_MARKERS)
        status = "invalid" if invalid else ("pending" if issues else "valid")
        return {
            "schema_version": ISOLATION_SCHEMA,
            "session_id": self.session_id,
            "plan_sha256": self.plan_sha256,
            "purpose": self.purpose,
            "authorization": self.authorization,
            "actual_access": self.actual_access,
            "persistent_write": self.persistent_write,
            "feedback": self.feedback,
            "issues": issues,
            "status": status,
            "formal_isolation_evidence": formal,
            "development_only": development_only,
        }


class KnowledgeBackend(Protocol):
    """Public host adapter; Bench never imports Agent-private knowledge modules."""

    def freeze_snapshot(
        self, root: Path, entries: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]: ...

    def readback(self, root: Path, identity: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class LocalKnowledgeBackend:
    """Development backend with an isolated copy and deterministic rebuilt index."""

    def freeze_snapshot(
        self, root: Path, entries: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        return write_knowledge_snapshot(root, entries)

    def readback(self, root: Path, identity: str) -> dict[str, Any]:
        return readback_experience(root, identity)


def file_digest(path: Path) -> str:
    """Hash one regular file without following a symlink."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_private_directory(path: Path, *, exclusive: bool = True) -> None:
    """Create a directory with owner-only permissions."""
    path.mkdir(parents=True, exist_ok=not exclusive, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


__all__ = [
    "CellBinding",
    "EvolutionPlan",
    "EvolutionReceipt",
    "ExperienceStore",
    "IsolationEvidence",
    "KnowledgeBackend",
    "LocalKnowledgeBackend",
    "PlannedCell",
    "PROTOCOL_VERSION",
    "PLAN_SCHEMA",
    "RECEIPT_SCHEMA",
    "ISOLATION_SCHEMA",
    "ISOLATION_INVALID_MARKERS",
    "ISOLATION_VIOLATION_KEYS",
    "STUDY_REPORT_SCHEMA",
    "STAGE_CLOSURE_SCHEMA",
    "UPDATE_SCHEMA",
    "UpdateReceipt",
    "ResearchSnapshot",
    "StudyReport",
    "TaskBinding",
    "admit_experience",
    "apply_manifest_update",
    "authorized_component",
    "build_index",
    "canonical_bytes",
    "canonical_digest",
    "changed_components",
    "ensure_private_directory",
    "experience_conflict_key",
    "experience_identity",
    "file_digest",
    "is_digest",
    "learning_input_digest",
    "learning_visible_request",
    "load_document",
    "load_update_receipts",
    "manifest_digest",
    "normalize_body",
    "normalize_conditions",
    "normalize_experience",
    "normalize_manifest",
    "now_utc",
    "read_knowledge_snapshot",
    "readback_experience",
    "record_update_receipt",
    "safe_identifier",
    "sha256_bytes",
    "snapshot_payload",
    "update_receipt_digest",
    "write_knowledge_snapshot",
]
