"""Pure cross-benchmark source conflict auditing for evolution evidence.

[Role] Detect when benchmark records reuse a source, patch, media asset or
task family across learning and held-out purposes.
[Invariants] Required identity fields are validated; conflicts are computed by
union-find over declared benchmark/task/source/patch/media identities; the
audit is read-only and never selects versions or deploys anything.
[Timeouts & Locks] No I/O, network access or locks.
[Side-Effect Policy] Pure function over caller-provided records.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_PURPOSE_ALIASES: dict[str, str] = {
    "learn": "learn",
    "learning": "learn",
    "train": "learn",
    "training": "learn",
    "seed": "learn",
    "publish": "holdout",
    "publish_holdout": "holdout",
    "release": "holdout",
    "holdout": "holdout",
    "retention": "holdout",
    "growth": "holdout",
    "eval": "holdout",
    "validation": "holdout",
    "rsi_eval": "holdout",
    "rsi_d1": "learn",
    "rsi_d2": "learn",
    "diagnostic": "holdout",
}
_IDENTITY_FIELDS = (
    "source_id",
    "source_family_id",
    "task_family",
    "content_sha256",
    "patch_digest",
)
_MEDIA_FIELDS = ("media_source_id", "derived_from")


@dataclass
class _UnionFind:
    """Minimal disjoint-set structure for identity components."""

    parent: dict[str, str] = field(default_factory=dict)

    def find(self, item: str) -> str:
        """Return the representative of ``item`` with path compression."""
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: str, right: str) -> None:
        """Join two identity components."""
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def _identity_keys(row: Mapping[str, Any], benchmark_id: str, task_id: str) -> list[str]:
    keys = [f"benchmark:{benchmark_id}:task:{task_id}"]
    for field_name in _IDENTITY_FIELDS:
        value = row.get(field_name)
        if isinstance(value, str) and value:
            keys.append(f"{field_name}:{value}")
    for field_name in _MEDIA_FIELDS:
        value = row.get(field_name)
        if isinstance(value, str) and value:
            keys.append(f"media:{value}")
    return keys


def _normalize_record(
    row: object,
) -> tuple[str, str, str, list[str]]:
    if not isinstance(row, Mapping):
        raise ValueError("cross-benchmark source records must be objects")
    benchmark_id = str(row.get("benchmark_id") or "")
    task_id = str(row.get("task_id") or "")
    purpose_raw = str(row.get("purpose") or "")
    purpose = _PURPOSE_ALIASES.get(purpose_raw.lower())
    if not benchmark_id or not task_id or purpose is None:
        raise ValueError("cross-benchmark source needs benchmark_id, task_id and purpose")
    return benchmark_id, task_id, purpose, _identity_keys(row, benchmark_id, task_id)


def _group_components(
    normalized: Sequence[tuple[str, str, str, str]],
    union_find: _UnionFind,
) -> dict[str, list[tuple[str, str, str]]]:
    components: dict[str, list[tuple[str, str, str]]] = {}
    for benchmark_id, task_id, purpose, representative in normalized:
        components.setdefault(union_find.find(representative), []).append(
            (benchmark_id, task_id, purpose)
        )
    return components


def _conflict_entry(
    members: Sequence[tuple[str, str, str]],
) -> dict[str, Any] | None:
    purposes = {purpose for _, _, purpose in members}
    if not {"learn", "holdout"} <= purposes:
        return None
    return {
        "purpose_groups": sorted(purposes),
        "members": [
            {"benchmark_id": benchmark_id, "task_id": task_id, "purpose": purpose}
            for benchmark_id, task_id, purpose in members
        ],
    }


def audit_cross_benchmark_sources(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reject the same accident/patch/media identity across learning and release purposes."""
    union_find = _UnionFind()
    normalized: list[tuple[str, str, str, str]] = []
    for row in records:
        benchmark_id, task_id, purpose, identity_keys = _normalize_record(row)
        for key in identity_keys:
            union_find.find(key)
        for key in identity_keys[1:]:
            union_find.union(identity_keys[0], key)
        normalized.append((benchmark_id, task_id, purpose, identity_keys[0]))

    components = _group_components(normalized, union_find)
    conflicts = [
        conflict
        for members in components.values()
        if (conflict := _conflict_entry(members)) is not None
    ]
    if conflicts:
        raise ValueError(
            "cross-benchmark source conflict between learning and held-out purposes: "
            + json.dumps(conflicts, sort_keys=True)
        )
    return {
        "status": "clean",
        "records": len(normalized),
        "components": len(components),
        "benchmarks": sorted({benchmark_id for benchmark_id, _, _, _ in normalized}),
    }


__all__ = ["audit_cross_benchmark_sources"]
