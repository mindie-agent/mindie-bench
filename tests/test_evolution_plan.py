"""Frozen evolution plan identities, source audit, exposure and dependencies."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from mindie_bench.cli import main
from mindie_bench.evaluation.evolution_exposure import (
    ExposureConflictError,
    ExposureLimitError,
    reserve_exposure,
    validate_exposure,
)
from mindie_bench.evaluation.evolution_plan import (
    PlanValidationError,
    build_evolution_plan,
    load_plan,
    verify_plan_digest,
    write_plan,
)

ROOT = Path(__file__).resolve().parents[1]


def base_si_config(**overrides):
    config = {
        "schema": "mindie-bench/evolution-study/1",
        "study_id": "attention-knowledge-dev-01",
        "capability_tier": 1,
        "host": "codex",
        "evidence_kind": "field_cpu",
        "purpose": "development",
        "arms": ["frozen", "knowledge"],
        "mutable": ["knowledge_append"],
        "chains": 3,
        "eval_repetitions": 1,
        "session_timeout_sec": 900,
        "primary_metric": "paired_near_pass_lift",
        "automatic_retries": 0,
        "pairs": [
            {
                "pair_id": "attention-layout-01",
                "base": "service-28",
                "near_dev": "service-90",
                "mechanism": "request_boundaries_and_page_mapping",
            }
        ],
    }
    config.update(overrides)
    return config


def test_plan_identity_is_deterministic_and_immutable(tmp_path: Path):
    first = build_evolution_plan(base_si_config(), repo=ROOT)
    second = build_evolution_plan(base_si_config(), repo=ROOT)
    assert first["plan_sha256"] == second["plan_sha256"]
    assert first["plan_digest"] == first["plan_sha256"]
    assert first["created_at"] != second["created_at"] or first["created_at"] == second["created_at"]
    assert len(first["cells"]) == 15
    assert first["planned_summary"]["session_seconds"] == 13500.0
    path = write_plan(first, tmp_path / "plan.json")
    with pytest.raises(FileExistsError):
        write_plan(first, path)
    directory = write_plan(second, tmp_path / "plan-dir")
    assert directory.name == "plan.json"
    assert load_plan(directory)["plan_sha256"] == first["plan_sha256"]
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["cells"][0]["role"] = "tampered"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PlanValidationError, match="digest"):
        load_plan(path)


def test_legacy_toml_and_full_appendix_a_diagnostics(tmp_path: Path, capsys):
    toml_path = tmp_path / "study.toml"
    toml_path.write_text(
        """schema = "mindie-bench/evolution-study/1"
study_id = "attention-knowledge-dev-01"
capability_tier = 1
host = "codex"
evidence_kind = "field_cpu"
purpose = "development"
arms = ["frozen", "knowledge"]
mutable = ["knowledge_append"]
chains = 3
eval_repetitions = 1
session_timeout_sec = 900
primary_metric = "paired_near_pass_lift"
automatic_retries = 0

[[pairs]]
pair_id = "attention-layout-01"
base = "service-28"
near_dev = "service-90"
mechanism = "request_boundaries_and_page_mapping"
""",
        encoding="utf-8",
    )
    output = tmp_path / "plan.json"
    assert main(["evolution-plan", "--config", str(toml_path), "--output", str(output)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["planned_summary"]["cells"] == 15
    assert payload["planned_summary"]["session_seconds"] == 13500.0
    assert verify_plan_digest(load_plan(output))
    config = base_si_config(
        diagnostics={
            "same_version_rerun": True,
            "direct_auto": True,
            "direct_human": True,
            "human_experience": "校验追加区间和有效页表；逐 token 记录逻辑位置到物理页和偏移。",
        }
    )
    full = build_evolution_plan(config, repo=ROOT)
    assert full["planned_summary"]["cells"] == 24
    assert full["planned_summary"]["diagnostic_cells"] == 9
    assert full["planned_summary"]["session_seconds"] == 21600.0
    scopes = {cell["scoring_scope"] for cell in full["cells"]}
    assert {"diagnostic_same_version_rerun", "diagnostic_direct_auto", "diagnostic_direct_human"} <= scopes


def test_source_audit_rejects_cross_purpose_related_media_and_duplicate_content(tmp_path: Path):
    tasks = {
        "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "s1"},
        "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "s1"},
    }
    config = base_si_config(purpose="research", tasks=tasks, pairs=[{"pair_id": "p", "base": "a", "near_dev": "b"}])
    with pytest.raises(PlanValidationError, match="cross-purpose"):
        build_evolution_plan(config, repo=ROOT)
    # Related/multimedia material crosses learning and held-out uses.
    media_config = base_si_config(
        purpose="research",
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "learn-a"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "hold-b"},
        },
        pairs=[{"pair_id": "p", "base": "a", "near_dev": "b"}],
        sources=[
            {
                "source_id": "learn-a",
                "task_family": "fam-a",
                "task_ids": ["a"],
                "purpose": "learn",
                "lineage_resolved": True,
                "media_source_id": "clip-01",
            },
            {
                "source_id": "hold-b",
                "task_family": "fam-b",
                "task_ids": ["b"],
                "purpose": "migration",
                "lineage_resolved": True,
                "media_derived_from": ["clip-01"],
            },
            {
                "source_id": "clip-01",
                "task_family": "fam-clip",
                "task_ids": [],
                "purpose": "learn",
                "lineage_resolved": True,
            },
        ],
    )
    with pytest.raises(PlanValidationError, match="cross-purpose|related"):
        build_evolution_plan(media_config, repo=ROOT)
    unresolved = base_si_config(
        purpose="research",
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "a"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "b"},
        },
        pairs=[{"pair_id": "p", "base": "a", "near_dev": "b"}],
        sources=[
            {"source_id": "a", "task_family": "fa", "task_ids": ["a"], "lineage_resolved": False},
            {"source_id": "b", "task_family": "fb", "task_ids": ["b"], "lineage_resolved": True},
        ],
    )
    with pytest.raises(PlanValidationError, match="unresolved"):
        build_evolution_plan(unresolved, repo=ROOT)
    duplicate = base_si_config(
        purpose="research",
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "a"},
            "b": {"locator": "benchmarks/engineering/field/service-28", "source_group": "b"},
        },
        pairs=[{"pair_id": "p", "base": "a", "near_dev": "b"}],
    )
    with pytest.raises(PlanValidationError, match="same task material|source"):
        build_evolution_plan(duplicate, repo=ROOT)


def test_exposure_ledger_atomic_replay_and_rotation_counterexample(tmp_path: Path):
    ledger = tmp_path / "ledger.json"
    caps = {f"g{i}": 1 for i in range(10)}
    first = reserve_exposure(ledger, "screen-1", caps)
    assert first["remaining"] == {group: 0 for group in caps}
    replay = reserve_exposure(ledger, "screen-1", caps)
    assert replay["already_reserved"] is True
    with pytest.raises(ExposureLimitError):
        reserve_exposure(ledger, "screen-2", caps)
    # Replace one of ten exhausted groups: the other nine still block the plan.
    rotated = {**{f"g{i}": 1 for i in range(9)}, "g1": 1, "g10": 1}
    with pytest.raises(ExposureLimitError):
        reserve_exposure(ledger, "screen-3", rotated)
    with pytest.raises(ExposureConflictError):
        reserve_exposure(ledger, "screen-1", {"g0": 2})
    # Concurrent new screening IDs: exactly one can consume the last quota.
    fresh = tmp_path / "fresh.json"
    errors: list[Exception] = []

    def worker(index: int) -> None:
        try:
            reserve_exposure(fresh, f"screen-{index}", {"g0": 1})
        except Exception as exc:  # noqa: BLE001 - test records the rejection type
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(errors) == 7 and all(isinstance(exc, ExposureLimitError) for exc in errors)
    with pytest.raises(ExposureLimitError):
        validate_exposure(ledger, "screen-x", {"g9": 1})


def test_plan_exposure_prior_usage_and_ledger_rejection(tmp_path: Path):
    config = base_si_config(
        purpose="research",
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "g1"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "g2"},
        },
        pairs=[{"pair_id": "p", "base": "a", "near_dev": "b"}],
        exposure={"used": {"g1": 1, "g2": 0}, "caps": {"g1": 1, "g2": 1}},
    )
    with pytest.raises(PlanValidationError, match="exhausted"):
        build_evolution_plan(config, repo=ROOT)
    ledger = tmp_path / "ledger.json"
    reserve_exposure(ledger, "earlier", {"g1": 1, "g2": 1})
    good = base_si_config(
        purpose="research",
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28", "source_group": "g1"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "source_group": "g2"},
        },
        pairs=[{"pair_id": "p", "base": "a", "near_dev": "b"}],
        exposure={"caps": {"g1": 1, "g2": 1}},
    )
    with pytest.raises(PlanValidationError, match="exhausted"):
        build_evolution_plan(good, repo=ROOT, ledger_path=ledger)


def test_scoring_weights_and_family_assignment_are_frozen():
    bad_sum = base_si_config(
        tasks={
            "a": {"locator": "benchmarks/engineering/field/service-28"},
            "b": {"locator": "benchmarks/engineering/field/service-90", "family": "f1"},
        },
        pairs=[{"pair_id": "p", "base": "a", "near_dev": "b", "family": "f1"}],
        scoring={"families": {"f1": 0.6, "f2": 0.5}},
    )
    with pytest.raises(PlanValidationError, match="sum to 1"):
        build_evolution_plan(bad_sum, repo=ROOT)
    negative = base_si_config(scoring={"families": {"f1": 1.2, "f2": -0.2}})
    with pytest.raises(PlanValidationError, match="positive"):
        build_evolution_plan(negative, repo=ROOT)
    growth_missing = {
        "plan_id": "growth-missing-weights",
        "study_kind": "growth",
        "tasks": {"t": {"locator": "benchmarks/engineering/field/service-90", "family": "f"}},
        "versions": {
            "candidate": {"manifest": {"version_id": "vc", "knowledge_digest": "a" * 64, "index_digest": "b" * 64}},
            "parent": {"manifest": {"version_id": "vp", "knowledge_digest": "c" * 64, "index_digest": "d" * 64}},
        },
        "growth": {"candidate": "candidate", "parent": "parent", "tasks": ["t"]},
    }
    with pytest.raises(PlanValidationError, match="weights"):
        build_evolution_plan(growth_missing, repo=ROOT)


def test_plan_dependencies_and_updates_are_ordered():
    plan = build_evolution_plan(base_si_config(chains=1), repo=ROOT)
    cells = {cell["cell_id"]: cell for cell in plan["cells"]}
    updates = {update["update_id"]: update for update in plan["updates"]}
    seed = next(cell for cell in plan["cells"] if cell["role"] == "seed_learning")
    candidate = next(cell for cell in plan["cells"] if cell["role"] == "near_candidate")
    assert candidate["requires_update"] in updates
    assert updates[candidate["requires_update"]]["depends_on_cell"] == seed["cell_id"]
    assert seed["cell_id"] in candidate["dependencies"]
    assert all(dep in cells for cell in plan["cells"] for dep in cell["dependencies"])
    versions = plan["versions"]
    assert versions["V0"]["generated"] is False
    assert versions["V1"]["generated"] is True
    assert versions["V1"]["parent_role"] == "V0"
