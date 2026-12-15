"""Dependency-ordered execution for frozen evolution plans.

[Role] Reserve source exposures, execute planned sessions through a public
solver/agent interface, run independent CPU judges, issue update/version
receipts and enforce the RSI blind-stage barrier.
[Invariants] Plans are never mutated; completed/blocked cells are settled once;
resume reconciles receipts and never repeats an interrupted attempt; blocked
prerequisites stay blocked instead of becoming business failures.
[Timeouts & Locks] Each solver/judge subprocess is bounded by its planned
budget; only the exposure ledger owns a short file lock.
[Side-Effect Policy] Writes only the explicitly selected run directory and
ledger; candidate workspaces are fresh and deleted after submission.
"""

from __future__ import annotations

import json
import shutil
import stat
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_bench.evaluation.evolution_exposure import reserve_exposure
from mindie_bench.evaluation.evolution_plan import load_plan
from mindie_bench.evaluation.evolution_protocol import (
    STAGE_CLOSURE_SCHEMA,
    EvolutionReceipt,
    IsolationEvidence,
    admit_experience,
    apply_manifest_update,
    canonical_digest,
    ensure_private_directory,
    is_digest,
    learning_input_digest,
    load_update_receipts,
    manifest_digest,
    normalize_experience,
    now_utc,
    read_knowledge_snapshot,
    record_update_receipt,
    sha256_bytes,
    snapshot_payload,
    update_receipt_digest,
    write_knowledge_snapshot,
)
from mindie_bench.io import read_json, write_json
from mindie_bench.runner.evolution_native import (
    NativeCellIsolation,
    NativeIsolationError,
    build_native_grants,
    collect_denied_probe_paths,
    inspect_native_solver,
    inspect_python_runtime,
    native_sandbox_launch_failure_in,
    native_sandbox_violation_in,
    run_native_isolation_probe,
)
from mindie_bench.runner.evolution_runtime import (
    SESSION_PROTOCOL,
    TaskBindingDrift,
    VersionBindingError,
    VersionManifestDrift,
    build_exchange_manifest,
    clean_environment,
    judge_plan_cell,
    load_execution_config,
    parse_solver_response,
    persist_exchange_artifacts,
    reload_frozen_version,
    resolve_execution,
    run_process_bounded,
    sandbox_violation_in,
    seed_bytes_for,
    stage_workspace,
    submit_workspace,
    verify_snapshot_reference,
    verify_task_runtime,
    verify_versions_pre_dispatch,
    wrap_solver_command,
)

LEARNING_PHASES = frozenset({"learn", "rsi_d1", "rsi_d2"})
POST_PHASES = frozenset({"rsi_eval", "rsi_diagnostic"})
POST_BARRIER_ROLES = frozenset({"retention_eval", "growth_eval"})
_CURRENT_CELL_VOLATILE_PATHS = frozenset(
    {
        "workspace",
        "home",
        "artifacts",
        "judge_workspace",
        "judge_home",
        "judge.stdout",
        "judge.stderr",
        "judge.stdout.stdin",
        "judge_report.json",
        "judge_report_sandbox_failure.json",
        "seed.bin",
        "solver.stdout",
        "solver.stderr",
        "solver.stdout.stdin",
        "solver_response.json",
        "native_isolation_probe.stdout",
        "native_isolation_probe.stderr",
        "native_isolation_probe.json",
        "native_isolation.sb",
    }
)


class StageClosureDrift(RuntimeError):
    """A previously locked RSI stage closure no longer matches receipts."""


def _receipt_digest(receipt: Mapping[str, Any]) -> str:
    core = {
        key: value
        for key, value in receipt.items()
        if key not in {"receipt_sha256", "receipt_id", "completed_at"}
    }
    return canonical_digest(core)


def _public_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "title": str(entry.get("title") or ""),
        "body": str(entry.get("body") or ""),
        "conditions": entry.get("conditions") or {},
    }


def _required_native_evidence(execution: Mapping[str, Any]) -> list[str]:
    required = ["write_receipt", "readback"]
    requirement = execution.get("native_requirements") or {}
    extra_required = (
        requirement.get("required_evidence")
        or requirement.get("required")
        or requirement.get("evidence")
    )
    if isinstance(extra_required, list):
        required.extend(str(item) for item in extra_required)
    elif isinstance(extra_required, Mapping):
        required.extend(str(key) for key, value in extra_required.items() if value)
    elif isinstance(extra_required, bool) and extra_required:
        required.extend(["measurement_receipt", "resource_release_receipt"])
    return required


def _native_evidence_value_error(
    key: str,
    value: object,
    cell: Mapping[str, Any],
) -> str | None:
    if is_digest(value):
        return None
    if not isinstance(value, Mapping) or not value:
        return f"native_write_evidence_invalid:{key}"
    if not any(is_digest(item) for item in value.values()):
        return f"native_write_evidence_invalid:{key}"
    if key == "readback" and value.get("status") != "verified":
        return f"native_write_evidence_invalid:{key}"
    if value.get("status") in {
        "failed",
        "blocked",
        "rejected",
        "unverified",
        "invalid",
    }:
        return f"native_write_evidence_invalid:{key}"
    for binding_key, expected in (
        ("update_id", cell.get("produces_update")),
        ("training_session_id", cell.get("cell_id")),
    ):
        if binding_key in value and value.get(binding_key) != expected:
            return f"native_write_evidence_invalid:{key}"
    return None


def _execution_provenance(
    execution: Mapping[str, Any], *, include_mode: bool = True
) -> dict[str, Any]:
    """Return consistent development-fixture or external-solver provenance."""
    fixture = bool(execution.get("fixture_agent"))
    record: dict[str, Any] = {
        "development_fixture": fixture,
        "production_claim": False if fixture else None,
        "label": execution.get("provenance_label")
        or ("development_cpu_fixture" if fixture else "external_solver"),
        "native_isolation": bool(execution.get("native_isolation")),
        "solver_sha256": execution.get("solver_sha256"),
    }
    if include_mode:
        return {"mode": execution["mode"], **record}
    return record


def _classify_native_process(process: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return ``(launch_failure, clean_exit, sandbox_violation)`` for a solver run."""
    stderr = process["stderr_bytes"]
    launch_failure = bool(
        process.get("spawn_error") or native_sandbox_launch_failure_in(stderr)
    )
    violation = False
    if launch_failure:
        process["spawn_error"] = "native_isolation_launch_failed"
    elif (
        int(process["returncode"]) != 0
        and not bool(process["timed_out"])
        and native_sandbox_violation_in(stderr)
    ):
        violation = True
    clean = (
        not launch_failure
        and not bool(process["timed_out"])
        and int(process["returncode"]) == 0
    )
    return launch_failure, clean, violation


def _native_access_record(
    native: Mapping[str, Any], *, sandbox_violation: bool, public_modified: bool
) -> tuple[list[str], dict[str, Any]]:
    issues: list[str] = []
    clean = (
        native.get("process_clean") is True
        and native.get("launch_failure") is not True
        and native.get("probe_passed") is True
    )
    if native.get("launch_failure"):
        issues.append("native_isolation_launch_failed")
    elif not clean:
        issues.append("native_solver_unclean_exit")
    formal = bool(clean and not sandbox_violation and not public_modified)
    access = {
        "oracle_readable": False,
        "other_session_materials": False,
        "process_confinement": "native_os_sandbox",
        "observed_process_confinement": "native_os_sandbox",
        "confinement_evidence": "host_verified_native_sandbox_probe",
        "formal_isolation_evidence": formal,
        "development_only": False,
        "evidence_scope": "formal" if clean else "incomplete",
        "native_isolation": True,
        "native_probe_passed": bool(native.get("probe_passed")),
        "native_probe_digest": native.get("probe_digest"),
        "native_policy_digest": native.get("policy_digest"),
        "native_grants_digest": native.get("grants_digest"),
        "native_sandbox_backend": native.get("backend"),
        "solver_sha256": native.get("solver_sha256"),
    }
    return issues, access


def _store_digest(path: Path, *, exclude_dir: str | None = None) -> str:
    """Digest persistent run stores excluding the current cell directory."""
    if not path.exists():
        return canonical_digest({})
    if path.is_symlink() or not path.is_dir():
        raise ValueError("persistent store must be a real directory")
    files: dict[str, str] = {}
    for root in sorted(path.rglob("*")):
        relative = root.relative_to(path)
        if exclude_dir is not None and relative.parts and relative.parts[0] == exclude_dir:
            if (
                len(relative.parts) < 2
                or relative.parts[1] in _CURRENT_CELL_VOLATILE_PATHS
            ):
                continue
        if root.is_symlink():
            raise ValueError("persistent store cannot contain symlinks")
        if root.is_file():
            files[relative.as_posix()] = sha256_bytes(root.read_bytes())
    return canonical_digest(files)


def _persistent_file_digest(path: Path) -> str | None:
    if path.is_symlink():
        raise ValueError("persistent run file cannot be a symlink")
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError("persistent run path must be a regular file")
    return sha256_bytes(path.read_bytes())


def _directory_digest(path: Path) -> str:
    if not path.exists():
        return canonical_digest([])
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"expected a real directory: {path}")
    entries = []
    for child in sorted(path.iterdir(), key=lambda item: item.name):
        info = child.lstat()
        entries.append(
            {
                "name": child.name,
                "kind": "file" if stat.S_ISREG(info.st_mode) else "dir",
                "digest": sha256_bytes(child.read_bytes())
                if stat.S_ISREG(info.st_mode)
                else _directory_digest(child),
            }
        )
    return canonical_digest(entries)


def _safe_remove(path: Path, *, parent: Path) -> bool:
    resolved = path.resolve() if path.exists() else path
    if path.exists():
        if not resolved.is_relative_to(parent.resolve()):
            raise ValueError("refusing to remove a path outside its cell directory")
        if path.is_symlink():
            raise ValueError("refusing to remove a symlinked workspace")
        shutil.rmtree(path)
    return True


class EvolutionRunner:
    """Execute one frozen evolution plan with reconciliation and blind barriers."""

    def __init__(
        self,
        plan: Mapping[str, Any],
        output: Path,
        *,
        execution: Mapping[str, Any],
        repo: Path,
    ) -> None:
        self.plan = plan
        self.output = output.resolve()
        self.execution = dict(execution)
        self.repo = repo.resolve()
        self.base_dir = Path((plan.get("runtime") or {}).get("base_dir") or repo)
        self.cell_by_id = {cell["cell_id"]: cell for cell in plan["cells"]}
        self.update_by_id = {update["update_id"]: update for update in plan["updates"]}
        self.receipts: dict[str, dict[str, Any]] = {}
        self.updates: dict[str, dict[str, Any]] = {}
        self.stage_closure: dict[str, Any] | None = None
        self.sequence = 0
        self.events_path = self.output / "events.jsonl"
        self.runtime_tasks: dict[str, dict[str, Any]] = {}
        self.runtime_versions: dict[str, dict[str, Any]] = {}
        self.exchange: dict[str, Any] = {}
        self.warnings: list[str] = []
        self.binding_failures: list[str] = []
        self._interrupted: list[Path] = []

    # ------------------------------------------------------------------ prep
    def prepare(self) -> None:
        """Verify bindings, reconcile existing output and reserve exposure."""
        self.runtime_tasks = verify_task_runtime(self.plan, repo=self.repo)
        self.runtime_versions = verify_versions_pre_dispatch(self.plan, self.execution)
        self.exchange = build_exchange_manifest(self.plan, self.runtime_tasks)
        existing_dir = self.output.exists()
        if existing_dir and (self.output.is_symlink() or not self.output.is_dir()):
            raise ValueError("run output must be a real directory")
        if existing_dir:
            self._load_existing()
        manifest_path = self.output / "run_manifest.json"
        execution_fingerprint = canonical_digest(
            {
                "solver_command": self.execution["solver_command"],
                "fixture_agent": self.execution["fixture_agent"],
                "native_isolation": bool(self.execution.get("native_isolation")),
                "solver_sha256": self.execution.get("solver_sha256"),
                "native_interpreter": self.execution.get("native_interpreter"),
                "judge_python": self.execution["judge_python"],
                "provenance_label": self.execution.get("provenance_label"),
            }
        )
        existing_manifest: dict[str, Any] | None = None
        if manifest_path.exists():
            existing_manifest = read_json(manifest_path)
            manifest = existing_manifest
            if manifest.get("plan_sha256") != self.plan["plan_sha256"]:
                raise ValueError("existing run directory belongs to a different plan")
            if manifest.get("execution_fingerprint") != execution_fingerprint:
                raise ValueError("run execution binding differs from the existing run")
        ledger = self.execution.get("exposure_ledger_path")
        if existing_manifest is not None:
            recorded_ledger = existing_manifest.get("exposure_ledger")
            if not isinstance(recorded_ledger, str) or not recorded_ledger:
                raise ValueError("existing run manifest lacks an exposure ledger binding")
            if ledger is None:
                ledger = recorded_ledger
            if Path(str(ledger)).resolve() != Path(recorded_ledger).resolve():
                raise ValueError(
                    "exposure ledger path differs from the existing run manifest"
                )
        elif ledger is None:
            ledger = self.output / "exposure_ledger.json"
        ledger_path = Path(ledger)
        if not existing_dir and ledger_path != self.output / "exposure_ledger.json":
            # External ledger can fail before any run artifact is created.
            reserve_exposure(
                ledger_path,
                self.plan["exposure"]["screening_id"],
                self.plan["exposure"]["caps"],
            )
            ensure_private_directory(self.output, exclusive=True)
        elif not existing_dir:
            ensure_private_directory(self.output, exclusive=True)
            reserve_exposure(
                ledger_path,
                self.plan["exposure"]["screening_id"],
                self.plan["exposure"]["caps"],
            )
        else:
            reserve_exposure(
                ledger_path,
                self.plan["exposure"]["screening_id"],
                self.plan["exposure"]["caps"],
            )
        if not manifest_path.exists():
            run_manifest = {
                "schema_version": "mindie-bench/evolution-run/1",
                "plan_id": self.plan["plan_id"],
                "plan_sha256": self.plan["plan_sha256"],
                "study_kind": self.plan["study_kind"],
                "protocol_version": self.plan["protocol_version"],
                "started_at": now_utc(),
                "execution_fingerprint": execution_fingerprint,
                "execution": {
                    "mode": self.execution["mode"],
                    "fixture_agent": self.execution["fixture_agent"],
                    "native_isolation": bool(self.execution.get("native_isolation")),
                    "solver_sha256": self.execution.get("solver_sha256"),
                    "native_interpreter": self.execution.get("native_interpreter"),
                    "provenance_label": self.execution.get("provenance_label"),
                    "solver_command": self.execution["solver_command"],
                    "judge_python": self.execution["judge_python"],
                },
                "provenance": _execution_provenance(self.execution, include_mode=False),
                "exposure_ledger": str(ledger_path),
            }
            write_json(manifest_path, run_manifest, exclusive=True)
        if not (self.output / "exchange" / "manifest.json").exists():
            exchange_path = self.output / "exchange" / "manifest.json"
            exchange_path.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps(
                self.exchange["document"], sort_keys=True, indent=2, ensure_ascii=False
            )
            with exchange_path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(raw + "\n")
        self._reconcile_existing_updates()
        self._settle_interrupted_attempts()

    def _load_existing(self) -> None:
        manifest_path = self.output / "run_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("existing output directory is not an evolution run")
        manifest = read_json(manifest_path)
        if manifest.get("plan_sha256") != self.plan["plan_sha256"]:
            raise ValueError("existing run directory belongs to a different plan")
        self._event_sequences: dict[str, int] = {}
        events_path = self.events_path
        if events_path.exists():
            if events_path.is_symlink() or not events_path.is_file():
                raise ValueError("run events file is invalid")
            for line_number, line in enumerate(
                events_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError as exc:
                    raise ValueError(
                        f"invalid run event on line {line_number}"
                    ) from exc
                if not isinstance(event, Mapping):
                    raise ValueError(f"run event on line {line_number} must be an object")
                sequence = event.get("sequence")
                if type(sequence) is not int or sequence < 1:
                    raise ValueError(
                        f"run event on line {line_number} lacks a positive sequence"
                    )
                if event.get("event") == "cell_settled":
                    cell_id = event.get("cell_id")
                    if isinstance(cell_id, str) and cell_id:
                        previous = self._event_sequences.get(cell_id)
                        if previous is not None and previous != sequence:
                            raise ValueError(
                                f"conflicting event sequence for cell {cell_id}"
                            )
                        self._event_sequences[cell_id] = sequence
        cells_root = self.output / "cells"
        if cells_root.exists():
            if cells_root.is_symlink() or not cells_root.is_dir():
                raise ValueError("run cells directory is invalid")
            for directory in sorted(cells_root.iterdir(), key=lambda item: item.name):
                if directory.name.startswith(".") or not directory.is_dir():
                    continue
                if directory.is_symlink():
                    raise ValueError("cell directory cannot be a symlink")
                receipt_path = directory / "receipt.json"
                marker_path = directory / "attempt_started.json"
                if receipt_path.is_file():
                    self._load_existing_receipt(directory, receipt_path)
                elif marker_path.is_file():
                    self._interrupted.append(directory)
                elif any(directory.iterdir()):
                    self._interrupted.append(directory)
        updates_root = self.output / "updates"
        if updates_root.exists():
            loaded = load_update_receipts(updates_root)
            for receipt in loaded:
                update_id = receipt["update_id"]
                if update_id not in self.update_by_id:
                    raise ValueError(f"unknown update receipt in run directory: {update_id}")
                if receipt["plan_sha256"] != self.plan["plan_sha256"]:
                    raise ValueError("update receipt belongs to a different plan")
                if receipt.get("plan_id") != self.plan["plan_id"]:
                    raise ValueError("update receipt belongs to a different plan id")
                expected = update_receipt_digest(receipt)
                if receipt.get("receipt_digest") != expected:
                    raise ValueError(f"update receipt digest mismatch: {update_id}")
                spec = self.update_by_id[update_id]
                if (
                    receipt.get("parent_role", spec["parent_role"]) != spec["parent_role"]
                    or receipt.get("child_role", spec["child_role"]) != spec["child_role"]
                    or receipt.get("branch") != spec["branch"]
                    or receipt.get("training_session_id") != spec["depends_on_cell"]
                ):
                    raise ValueError(f"update receipt lineage differs from plan: {update_id}")
                if receipt.get("source") != self.plan["learning_source"]:
                    raise ValueError(f"update receipt source differs from plan: {update_id}")
                if update_id in self.updates and self.updates[update_id] != receipt:
                    raise ValueError(f"conflicting update receipts: {update_id}")
                self.updates[update_id] = receipt
        for receipt in self.updates.values():
            if receipt.get("status") == "updated":
                snapshot_ref = receipt.get("snapshot_ref")
                child_digest = receipt.get("child_manifest_digest")
                if not isinstance(snapshot_ref, str) or not is_digest(child_digest):
                    raise VersionManifestDrift("updated receipt lacks a sealed snapshot reference")
                snapshot_dir = self._snapshot_path(snapshot_ref)
                verify_snapshot_reference(
                    snapshot_dir,
                    expected_manifest_digest=child_digest,
                    expected_version_id=receipt.get("child_version_id"),
                )
        closure_path = self.output / "stage_closure.json"
        if closure_path.is_file():
            closure = read_json(closure_path)
            if (
                closure.get("schema_version") != STAGE_CLOSURE_SCHEMA
                or closure.get("plan_sha256") != self.plan["plan_sha256"]
            ):
                raise StageClosureDrift("stage closure belongs to a different plan")
            if type(closure.get("sequence")) is not int or closure["sequence"] < 1:
                raise StageClosureDrift("stage closure sequence must be a positive integer")
            self._verify_stage_closure(closure)
            self.stage_closure = closure
        receipt_sequences: dict[int, str] = {}
        for cell_id, receipt in self.receipts.items():
            sequence = receipt.get("run_sequence")
            if type(sequence) is not int or sequence < 1:
                raise ValueError(f"existing receipt {cell_id} lacks a valid run_sequence")
            if sequence in receipt_sequences:
                raise ValueError(
                    f"duplicate receipt run_sequence {sequence}: "
                    f"{receipt_sequences[sequence]} and {cell_id}"
                )
            receipt_sequences[sequence] = cell_id
        self.sequence = max(
            list(receipt_sequences)
            + [int((self.stage_closure or {}).get("sequence") or 0)]
            + [0]
        )

    def _snapshot_path(self, snapshot_ref: object) -> Path:
        if not isinstance(snapshot_ref, str) or not snapshot_ref:
            raise VersionManifestDrift("snapshot reference is missing")
        relative = Path(snapshot_ref)
        if relative.is_absolute() or ".." in relative.parts:
            raise VersionManifestDrift("snapshot reference escapes the run directory")
        resolved = (self.output / relative).resolve()
        if not resolved.is_relative_to(self.output.resolve()):
            raise VersionManifestDrift("snapshot reference escapes the run directory")
        return self.output / relative

    def _load_existing_receipt(self, directory: Path, receipt_path: Path) -> None:
        raw = read_json(receipt_path)
        if not isinstance(raw, Mapping):
            raise ValueError(f"receipt must be an object: {directory.name}")
        run_sequence = raw.get("run_sequence")
        if type(run_sequence) is not int or run_sequence < 1:
            raise ValueError(
                f"existing receipt {directory.name} lacks a valid run_sequence"
            )
        receipt_sha = raw.get("receipt_sha256")
        if not is_digest(receipt_sha) or receipt_sha != canonical_digest(
            {key: value for key, value in raw.items() if key != "receipt_sha256"}
        ):
            raise ValueError(f"receipt digest mismatch: {directory.name}")
        receipt_id = raw.get("receipt_id")
        expected_receipt_id = canonical_digest(
            {
                key: value
                for key, value in raw.items()
                if key not in {"receipt_sha256", "receipt_id", "completed_at"}
            }
        )
        if not is_digest(receipt_id) or receipt_id != expected_receipt_id:
            raise ValueError(f"receipt id mismatch: {directory.name}")
        cell_id = raw.get("cell_id")
        if cell_id != directory.name or cell_id not in self.cell_by_id:
            raise ValueError(f"receipt cell identity mismatch: {directory.name}")
        if raw.get("plan_sha256") != self.plan["plan_sha256"]:
            raise ValueError(f"receipt belongs to a different plan: {cell_id}")
        cell = self.cell_by_id[cell_id]
        task = self.plan["tasks"][cell["task_id"]]
        marker_path = directory / "attempt_started.json"
        if marker_path.is_file():
            if marker_path.is_symlink():
                raise ValueError(f"attempt marker cannot be a symlink: {cell_id}")
            marker = read_json(marker_path)
            if not isinstance(marker, Mapping):
                raise ValueError(f"attempt marker must be an object: {cell_id}")
            marker_sequence = marker.get("run_sequence")
            if type(marker_sequence) is not int or marker_sequence < 1:
                raise ValueError(f"attempt marker lacks a valid run_sequence: {cell_id}")
            if marker_sequence != run_sequence:
                raise ValueError(
                    f"receipt run_sequence differs from attempt marker: {cell_id}"
                )
        elif raw.get("plan_status") == "executed":
            raise ValueError(
                f"executed receipt lacks an attempt marker: {cell_id}"
            )
        event_sequence = getattr(self, "_event_sequences", {}).get(cell_id)
        if event_sequence is None:
            raise ValueError(f"receipt lacks a matching cell_settled event: {cell_id}")
        if event_sequence != run_sequence:
            raise ValueError(
                f"receipt run_sequence differs from run events: {cell_id}"
            )
        for field, expected in (
            ("attempt_id", 1),
            ("phase", cell["phase"]),
            ("role", cell["role"]),
            ("task_id", cell["task_id"]),
            ("version_role", cell["version_role"]),
            ("chain_id", cell.get("chain_id")),
            ("branch", cell.get("branch")),
            ("pair_id", cell.get("pair_id")),
            ("family", cell.get("family")),
            ("domain", cell.get("domain")),
            ("purpose", cell["purpose"]),
            ("scoring_scope", cell["scoring_scope"]),
            ("repetition", cell["repetition"]),
            ("input_digest", cell["input_digest"]),
            ("task_digest", task["task_digest"]),
            ("judge_digest", task["judge_digest"]),
        ):
            if raw.get(field) != expected:
                raise ValueError(f"existing receipt {cell_id} differs from plan field {field}")
        if "terminal_status" not in raw or "plan_status" not in raw:
            raise ValueError(f"existing receipt {cell_id} lacks terminal state")
        if raw.get("plan_status") not in {"executed", "blocked"}:
            raise ValueError(f"existing receipt {cell_id} has invalid plan_status")
        if not isinstance(raw.get("isolation"), Mapping) or not isinstance(
            raw.get("version_binding"), Mapping
        ):
            raise ValueError(f"existing receipt {cell_id} lacks binding or isolation")
        receipt = EvolutionReceipt.model_validate(raw).model_dump(mode="json")
        if cell_id in self.receipts and self.receipts[cell_id] != receipt:
            raise ValueError(f"duplicate conflicting receipt: {cell_id}")
        self.receipts[cell_id] = receipt

    def _verify_stage_closure(self, closure: Mapping[str, Any]) -> None:
        sequence = closure.get("sequence")
        if sequence is not None or hasattr(self, "cell_by_id"):
            if type(sequence) is not int or sequence < 1:
                raise StageClosureDrift(
                    "stage closure sequence must be a positive integer"
                )
        locked = closure.get("versions")
        if not isinstance(locked, Mapping):
            raise StageClosureDrift("stage closure lacks locked versions")
        for chain, roles in locked.items():
            if not isinstance(roles, Mapping):
                raise StageClosureDrift("stage closure chain record is invalid")
            for role, record in roles.items():
                if not isinstance(record, Mapping):
                    raise StageClosureDrift("stage closure version record is invalid")
                if record.get("available"):
                    digest = record.get("manifest_digest")
                    if not is_digest(digest):
                        raise StageClosureDrift("available closure version lacks a digest")
                    if role == "V0":
                        planned = self.plan["versions"]["V0"]["manifest_digest"]
                        if digest != planned:
                            raise StageClosureDrift("closure V0 digest differs from plan")
                    else:
                        snapshot_ref = record.get("snapshot_ref")
                        if not isinstance(snapshot_ref, str):
                            raise StageClosureDrift("closure version lacks snapshot reference")
                        verify_snapshot_reference(
                            self._snapshot_path(snapshot_ref),
                            expected_manifest_digest=digest,
                            expected_version_id=record.get("version_id"),
                        )
        if closure.get("all_learning_settled") is not True:
            raise StageClosureDrift("stage closure is not settled")
        if set(locked) != set(self.plan["chains"]):
            raise StageClosureDrift("stage closure chains differ from plan")
        for chain in self.plan["chains"]:
            chain_roles = locked.get(chain)
            if not isinstance(chain_roles, Mapping) or set(chain_roles) != {
                "V0",
                "V1",
                "V2_exp",
                "V2_control",
            }:
                raise StageClosureDrift("stage closure roles differ from plan")
        ups = closure.get("updates")
        if not isinstance(ups, Mapping):
            raise StageClosureDrift("stage closure lacks update summary")
        if set(ups) != set(self.update_by_id):
            raise StageClosureDrift("stage closure updates differ from plan")
        for update_id, record in ups.items():
            if update_id not in self.update_by_id:
                raise StageClosureDrift(f"closure references unknown update {update_id}")
            stored = self.updates.get(update_id)
            if stored is None:
                if record.get("status") != "blocked":
                    raise StageClosureDrift(f"closure update missing receipt: {update_id}")
                continue
            if stored.get("status") != record.get("status"):
                raise StageClosureDrift(f"closure update status differs: {update_id}")
            if stored.get("child_manifest_digest") != record.get("child_manifest_digest"):
                raise StageClosureDrift(f"closure child digest differs: {update_id}")
        receipts = getattr(self, "receipts", None)
        cell_by_id = getattr(self, "cell_by_id", None)
        if isinstance(sequence, int) and receipts and cell_by_id:
            for cell_id, receipt in receipts.items():
                cell = cell_by_id.get(cell_id)
                if not isinstance(cell, Mapping):
                    continue
                receipt_sequence = receipt.get("run_sequence")
                if type(receipt_sequence) is not int:
                    raise StageClosureDrift(
                        f"receipt lacks a valid run_sequence: {cell_id}"
                    )
                phase = cell.get("phase")
                if phase in LEARNING_PHASES and receipt_sequence > sequence:
                    raise StageClosureDrift(
                        "learning receipt occurs after the stage closure sequence"
                    )
                if phase in POST_PHASES and receipt_sequence <= sequence:
                    raise StageClosureDrift(
                        "post-stage receipt occurs before the stage closure sequence"
                    )

    def _reconcile_existing_updates(self) -> None:
        for cell in self.plan["cells"]:
            update_id = cell.get("produces_update")
            if not update_id or update_id in self.updates:
                continue
            receipt = self.receipts.get(cell["cell_id"])
            if receipt is None:
                continue
            cell_dir = self._cell_dir(cell)
            request = None
            response = None
            try:
                request_path = cell_dir / "request.json"
                if request_path.is_file():
                    request = read_json(request_path)
                response_path = cell_dir / "solver_response.json"
                if response_path.is_file():
                    response = read_json(response_path)
            except (OSError, ValueError):
                request = response = None
            self._record_update_for_cell(
                cell,
                self.update_by_id[update_id],
                receipt,
                request=request,
                response=response,
                cell_dir=cell_dir,
            )

    def _settle_interrupted_attempts(self) -> None:
        for directory in getattr(self, "_interrupted", []):
            cell_id = directory.name
            if cell_id in self.receipts or cell_id not in self.cell_by_id:
                continue
            cell = self.cell_by_id[cell_id]
            marker = directory / "attempt_started.json"
            sequence: int | None = None
            if marker.is_file():
                try:
                    recorded = read_json(marker)
                    if type(recorded.get("run_sequence")) is int:
                        sequence = recorded["run_sequence"]
                except (OSError, ValueError):
                    pass
            if sequence is not None:
                self.sequence = max(self.sequence, sequence)
            receipt = self._blocked_receipt(
                cell,
                reason="interrupted_attempt_without_terminal_receipt",
                plan_status="executed",
                terminal_status="unknown",
                sequence=sequence,
            )
            receipt["recovered_from_attempt_marker"] = True
            self._write_receipt(cell, receipt)
            if cell.get("produces_update"):
                self._record_update_for_cell(
                    cell,
                    self.update_by_id[cell["produces_update"]],
                    receipt,
                    request=None,
                    response=None,
                    cell_dir=directory,
                )
        self._interrupted = []

    # --------------------------------------------------------------- helpers
    def _next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def _append_event(self, event: Mapping[str, Any]) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"sequence": self.sequence, "at": now_utc(), **dict(event)}
        with self.events_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")

    def _cell_dir(self, cell: Mapping[str, Any]) -> Path:
        return self.output / "cells" / str(cell["cell_id"])

    def _write_receipt(self, cell: Mapping[str, Any], receipt: dict[str, Any]) -> None:
        cell_dir = self._cell_dir(cell)
        cell_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        receipt.setdefault("completed_at", now_utc())
        core = _receipt_digest(receipt)
        receipt["receipt_id"] = core
        validated = EvolutionReceipt.model_validate(receipt).model_dump(mode="json")
        validated["receipt_id"] = core
        validated["receipt_sha256"] = canonical_digest(
            {key: value for key, value in validated.items() if key != "receipt_sha256"}
        )
        write_json(cell_dir / "receipt.json", validated, exclusive=True)
        self.receipts[cell["cell_id"]] = validated
        self._append_event(
            {
                "event": "cell_settled",
                "cell_id": cell["cell_id"],
                "role": cell["role"],
                "plan_status": validated.get("plan_status"),
                "terminal_status": validated.get("terminal_status"),
                "isolation_status": validated.get("isolation_status"),
                "blocked_reason": validated.get("blocked_reason"),
            }
        )

    def _empty_cost(self, *, started: bool) -> dict[str, Any]:
        if not started:
            return {
                "wall_seconds": None,
                "card_seconds": None,
                "tokens": None,
                "input_tokens": None,
                "output_tokens": None,
                "cost_usd": None,
                "metering_complete": False,
                "observed_lower_bound": False,
                "not_started": True,
                "solver": {"wall_seconds": None, "tokens": None, "metering_complete": False},
                "judge": {"wall_seconds": None, "card_seconds": None, "tokens": None},
            }
        return {
            "wall_seconds": None,
            "card_seconds": None,
            "tokens": None,
            "cost_usd": None,
            "metering_complete": False,
            "observed_lower_bound": True,
        }

    def _base_receipt(self, cell: Mapping[str, Any]) -> dict[str, Any]:
        task = self.plan["tasks"][cell["task_id"]]
        return {
            "schema_version": "mindie-bench/evolution-receipt/1",
            "plan_sha256": self.plan["plan_sha256"],
            "cell_id": cell["cell_id"],
            "attempt_id": 1,
            "phase": cell["phase"],
            "role": cell["role"],
            "version_role": cell["version_role"],
            "task_id": cell["task_id"],
            "chain_id": cell.get("chain_id"),
            "branch": cell.get("branch"),
            "pair_id": cell.get("pair_id"),
            "family": cell.get("family"),
            "domain": cell.get("domain"),
            "purpose": cell["purpose"],
            "scoring_scope": cell["scoring_scope"],
            "repetition": cell["repetition"],
            "input_digest": cell["input_digest"],
            "task_digest": task["task_digest"],
            "judge_digest": task["judge_digest"],
            "source_group": task.get("source_group"),
        }

    def _blocked_receipt(
        self,
        cell: Mapping[str, Any],
        *,
        reason: str,
        plan_status: str = "blocked",
        terminal_status: str | None = None,
        sequence: int | None = None,
        binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        receipt = self._base_receipt(cell)
        receipt.update(
            {
                "plan_status": plan_status,
                "terminal_status": terminal_status,
                "blocked_reason": reason,
                "failure_reason": reason,
                "isolation_status": "pending",
                "isolation": {
                    "status": "pending",
                    "issues": ["session_not_started" if plan_status == "blocked" else reason],
                    "purpose": cell["purpose"],
                },
                "version_binding": dict(binding or {"matched": False, "reason": reason}),
                "input_binding": {
                    "planned": cell["input_digest"],
                    "matched": False,
                    "reason": reason,
                },
                "cost": self._empty_cost(started=False),
                "metrics": {},
                "verdict": {},
                "run_sequence": sequence if sequence is not None else self._next_sequence(),
                "blind_stage_closed": bool(self.stage_closure) if cell["phase"] in POST_PHASES else None,
                "provenance": _execution_provenance(self.execution),
            }
        )
        return receipt

    def _settle_blocked(self, cell: Mapping[str, Any], reason: str) -> None:
        receipt = self._blocked_receipt(cell, reason=reason)
        self._write_receipt(cell, receipt)
        if cell.get("produces_update"):
            self._record_update_for_cell(
                cell,
                self.update_by_id[cell["produces_update"]],
                receipt,
                request=None,
                response=None,
                cell_dir=self._cell_dir(cell),
            )

    def _version_entries(self, role: str) -> list[dict[str, Any]]:
        record = self.plan["versions"][role]
        entries = record.get("knowledge_entries")
        if entries is not None:
            return list(entries)
        return list(self.plan.get("base_knowledge") or [])

    def _find_update_for_role(
        self, cell: Mapping[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None]:
        if cell.get("requires_update"):
            return self.updates.get(cell["requires_update"]), cell["requires_update"]
        candidates = [
            update
            for update in self.plan["updates"]
            if update["child_role"] == cell["version_role"]
            and update.get("chain_id") == cell.get("chain_id")
            and (
                cell.get("pair_id") is None
                or update.get("pair_id") == cell.get("pair_id")
            )
        ]
        if len(candidates) == 1:
            update_id = candidates[0]["update_id"]
            return self.updates.get(update_id), update_id
        if cell["version_role"] == "V1" and cell.get("chain_id") is not None:
            candidates = [
                update
                for update in self.plan["updates"]
                if update["chain_id"] == cell.get("chain_id")
                and update["child_role"] == "V1"
                and (cell.get("pair_id") is None or update.get("pair_id") == cell.get("pair_id"))
            ]
            if len(candidates) == 1:
                update_id = candidates[0]["update_id"]
                return self.updates.get(update_id), update_id
        return None, None

    def _resolve_cell_version(
        self, cell: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(version_record, version_binding)`` or raise binding error."""
        role = cell["version_role"]
        if role not in self.plan["versions"]:
            raise VersionBindingError(f"unknown version role: {role}")
        record = self.plan["versions"][role]
        if record["generated"]:
            update, update_id = self._find_update_for_role(cell)
            if update is None:
                raise VersionBindingError(
                    f"version {role} has no available update receipt for {cell['cell_id']}"
                )
            if update.get("status") != "updated":
                raise VersionBindingError(
                    f"version {role} update {update.get('update_id')} status is {update.get('status')}"
                )
            if update.get("child_role") != role:
                raise VersionBindingError("update child role differs from planned cell version")
            expected_digest = update.get("child_manifest_digest")
            if not is_digest(expected_digest):
                raise VersionBindingError("updated receipt lacks child manifest digest")
            snapshot_ref = update.get("snapshot_ref")
            if not isinstance(snapshot_ref, str):
                raise VersionBindingError("updated receipt lacks snapshot reference")
            snapshot = verify_snapshot_reference(
                self._snapshot_path(snapshot_ref),
                expected_manifest_digest=expected_digest,
                expected_version_id=update.get("child_version_id"),
            )
            manifest = snapshot["manifest"]
            version = {
                "version_id": str(manifest.get("version_id")),
                "manifest": manifest,
                "manifest_digest": snapshot["manifest_digest"],
                "entries": snapshot["entries"],
                "generated": True,
                "update_id": update_id,
                "snapshot_ref": snapshot_ref,
            }
            binding = {
                "planned_manifest_digest": None,
                "loaded_manifest_digest": snapshot["manifest_digest"],
                "version_id": version["version_id"],
                "version_role": role,
                "matched": True,
                "generated": True,
                "update_id": update_id,
                "snapshot_ref": snapshot_ref,
            }
            return version, binding
        loaded = reload_frozen_version(
            role, self.runtime_versions, self.plan, self.execution
        )
        planned_digest = record["manifest_digest"]
        if loaded.get("manifest_digest") != planned_digest:
            raise VersionManifestDrift(f"version {role} changed at binding time")
        manifest = loaded["manifest"]
        version = {
            "version_id": str(manifest.get("version_id")),
            "manifest": manifest,
            "manifest_digest": planned_digest,
            "entries": self._version_entries(role),
            "generated": False,
            "update_id": None,
            "snapshot_ref": None,
        }
        binding = {
            "planned_manifest_digest": planned_digest,
            "loaded_manifest_digest": planned_digest,
            "version_id": version["version_id"],
            "version_role": role,
            "matched": True,
            "generated": False,
            "update_id": None,
            "snapshot_ref": None,
        }
        return version, binding

    def _update_entry(
        self, update_id: str | None, identity: str | None = None
    ) -> dict[str, Any] | None:
        if update_id is None:
            return None
        update = self.updates.get(update_id)
        if not update or update.get("status") != "updated":
            return None
        snapshot_ref = update.get("snapshot_ref")
        if not isinstance(snapshot_ref, str):
            return None
        snapshot = read_knowledge_snapshot(self._snapshot_path(snapshot_ref))
        target = identity or update.get("experience_identity")
        for entry in snapshot["entries"]:
            if entry.get("identity") == target:
                return dict(entry)
        return None

    def _child_snapshot_entries(self, update_id: str) -> list[dict[str, Any]]:
        update = self.updates.get(update_id)
        if not update or update.get("status") != "updated":
            raise VersionBindingError(f"update {update_id} is not available")
        snapshot = read_knowledge_snapshot(self._snapshot_path(update["snapshot_ref"]))
        return [dict(item) for item in snapshot["entries"]]

    def _diagnostic_context(
        self, cell: Mapping[str, Any], base_entries: Sequence[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None]:
        """Resolve direct/swap/strategy diagnostic intervention or a block reason."""
        intervention = cell.get("intervention") or {}
        kind = intervention.get("type")
        if kind == "direct_experience":
            source = intervention.get("source")
            if source == "human":
                human = (self.plan["diagnostics"].get("human_experience") or {})
                keys = [
                    str(cell.get("chain_id")),
                    str(cell.get("pair_id")),
                    f"{cell.get('chain_id')}:{cell.get('pair_id')}",
                    "*",
                ]
                entry = next((human[key] for key in keys if key in human), None)
                if entry is None:
                    return [dict(item) for item in base_entries], None, "human_experience_missing"
                return [dict(item) for item in base_entries], _public_entry(entry), None
            update_id = cell.get("requires_update")
            update = self.updates.get(update_id) if update_id else None
            if update is None:
                update, _ = self._find_update_for_role(cell)
            if update is None or update.get("status") != "updated":
                return [dict(item) for item in base_entries], None, "direct_experience_unavailable"
            entry = self._update_entry(update["update_id"], update.get("experience_identity"))
            if entry is None:
                return [dict(item) for item in base_entries], None, "direct_experience_unavailable"
            return [dict(item) for item in base_entries], _public_entry(entry), None
        if kind == "experience_swap":
            variant = intervention.get("variant")
            if variant == "baseline":
                return [dict(item) for item in base_entries], None, None
            chain = cell.get("chain_id")
            target_role = "V2_control" if variant == "E2_0" else "V2_exp"
            candidates = [
                update
                for update in self.plan["updates"]
                if update.get("chain_id") == chain and update["child_role"] == target_role
            ]
            if len(candidates) != 1:
                return [dict(item) for item in base_entries], None, "experience_swap_increments_unavailable"
            update_id = candidates[0]["update_id"]
            update = self.updates.get(update_id)
            if not update or update.get("status") != "updated":
                return [dict(item) for item in base_entries], None, "experience_swap_increments_unavailable"
            entry = self._update_entry(update_id, update.get("experience_identity"))
            if entry is None:
                return [dict(item) for item in base_entries], None, "experience_swap_increments_unavailable"
            effective = [dict(item) for item in base_entries]
            identity = entry.get("identity")
            if all(item.get("identity") != identity for item in effective):
                effective.append(entry)
            return effective, _public_entry(entry), None
        if kind == "learning_strategy":
            group = str(intervention.get("group") or "initial")
            additions = (
                (self.plan["diagnostics"].get("learning_strategy") or {})
                .get("knowledge", {})
                .get(group)
            )
            effective = [dict(item) for item in base_entries]
            if isinstance(additions, list):
                for item in additions:
                    if all(existing.get("identity") != item.get("identity") for existing in effective):
                        effective.append(dict(item))
            return effective, None, None
        return [dict(item) for item in base_entries], None, None

    def _persistent_snapshot(self, excluded_cell: str) -> str:
        stores: dict[str, Any] = {}
        for name in ("updates", "versions", "exchange"):
            path = self.output / name
            if name == "exchange" and path.exists():
                manifest = path / "manifest.json"
                stores["exchange_manifest"] = (
                    sha256_bytes(manifest.read_bytes()) if manifest.is_file() else None
                )
            else:
                stores[name] = _store_digest(path)
        stores["cells"] = _store_digest(
            self.output / "cells", exclude_dir=excluded_cell
        )
        for filename in (
            "run_manifest.json",
            "stage_closure.json",
            "exposure_ledger.json",
        ):
            stores[filename] = _persistent_file_digest(self.output / filename)
        execution = getattr(self, "execution", {}) or {}
        ledger_raw = execution.get("exposure_ledger_path")
        if ledger_raw is not None:
            ledger_path = Path(ledger_raw)
            default_ledger = self.output / "exposure_ledger.json"
            if ledger_path.resolve() != default_ledger.resolve():
                stores["external_exposure_ledger"] = _persistent_file_digest(
                    ledger_path
                )
        stores["excluded_cell"] = excluded_cell
        return canonical_digest(stores)

    # --------------------------------------------------------------- execute
    def _preconditions(
        self, cell: Mapping[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None]:
        required_update_id = cell.get("requires_update")
        required_update_spec = (
            next(
                (
                    item
                    for item in self.plan["updates"]
                    if item["update_id"] == required_update_id
                ),
                None,
            )
            if required_update_id
            else None
        )
        required_target_frozen = False
        if required_update_spec is not None:
            target_spec = self.plan["versions"].get(
                required_update_spec["child_role"], {}
            )
            required_target_frozen = bool(
                target_spec and not target_spec.get("generated")
            )
        if required_update_id and not required_target_frozen:
            update = self.updates.get(required_update_id)
            if update is None:
                return None, f"missing_update_receipt:{cell['requires_update']}"
            if update.get("status") != "updated":
                return None, f"update_not_updated:{update.get('status')}:{update.get('reason')}"
        for update_id in cell.get("depends_on_updates") or []:
            update_spec = next(
                (
                    item
                    for item in self.plan["updates"]
                    if item["update_id"] == update_id
                ),
                None,
            )
            if update_spec is not None:
                child_spec = self.plan["versions"].get(update_spec["child_role"], {})
                if child_spec and not child_spec.get("generated"):
                    continue
            update = self.updates.get(update_id)
            if update is None or update.get("status") != "updated":
                status = "missing" if update is None else update.get("status")
                return None, f"dependency_update_not_updated:{update_id}:{status}"
        if self.stage_closure is not None and cell["phase"] in POST_PHASES:
            chain = cell.get("chain_id")
            role = cell["version_role"]
            if chain is not None and role in ("V0", "V1", "V2_exp", "V2_control"):
                locked = (
                    (self.stage_closure.get("versions") or {}).get(chain, {}).get(role)
                )
                if not isinstance(locked, Mapping) or not locked.get("available"):
                    reason = locked.get("reason") if isinstance(locked, Mapping) else "not_locked"
                    return None, f"version_not_available:{role}:{reason}"
        if cell["version_role"] in self.plan["versions"] and self.plan["versions"][cell["version_role"]]["generated"]:
            update, update_id = self._find_update_for_role(cell)
            if update is None or update.get("status") != "updated":
                status = "missing" if update is None else update.get("status")
                return None, f"version_not_available:{cell['version_role']}:{status}"
        return None, None

    def _awaiting_dependencies(self, cell: Mapping[str, Any]) -> bool:
        for dependency in cell.get("dependencies") or []:
            if dependency not in self.receipts:
                return True
        return False

    def _make_request(
        self,
        cell: Mapping[str, Any],
        version: Mapping[str, Any],
        entries: Sequence[Mapping[str, Any]],
        injected: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        task = self.plan["tasks"][cell["task_id"]]
        runtime = self.runtime_tasks[cell["task_id"]]
        sanitized_entries = [_public_entry(entry) for entry in entries]
        request: dict[str, Any] = {
            "protocol": SESSION_PROTOCOL,
            "session_id": canonical_digest(
                {
                    "plan_sha256": self.plan["plan_sha256"],
                    "cell_id": cell["cell_id"],
                    "attempt_id": 1,
                }
            ),
            "task": {
                "instruction": str(runtime["instruction"]).strip(),
                "public_files": [
                    {"name": name, "sha256": digest}
                    for name, digest in sorted(runtime["public_files"].items())
                ],
                "workspace": ".",
            },
            "version": {
                "version_id": str(version["version_id"]),
                "manifest_digest": str(version["manifest_digest"]),
                "knowledge_entries": sanitized_entries,
            },
            "injected_experience": dict(injected) if injected is not None else None,
            "budget": {"timeout_sec": float(cell["timeout_sec"])},
        }
        if cell["purpose"] == "retention" or cell["purpose"] == "growth":
            request["required_metrics"] = list(task.get("required_metrics") or [])
        return request

    def _task_roots(self) -> tuple[Path, ...]:
        roots = [Path(str(task["root"])).resolve() for task in self.runtime_tasks.values()]
        return tuple(dict.fromkeys(roots))

    def _reject_native_cell(
        self,
        cell: Mapping[str, Any],
        binding: Mapping[str, Any],
        exc: Exception,
    ) -> None:
        reason = f"native_isolation_rejected:{exc}"
        receipt = self._blocked_receipt(cell, reason=reason, binding=binding)
        evidence = IsolationEvidence(
            session_id=cell["cell_id"],
            plan_sha256=self.plan["plan_sha256"],
            purpose=cell["purpose"],
            authorization={
                "native_isolation": True,
                "solver_sha256": self.execution.get("solver_sha256"),
            },
            actual_access={
                "oracle_readable": "unknown",
                "other_session_materials": "unknown",
                "process_confinement": "unavailable",
                "observed_process_confinement": "none",
                "confinement_evidence": "native_isolation_unverified",
                "formal_isolation_evidence": False,
                "development_only": False,
                "evidence_scope": "unverified",
                "native_isolation": True,
                "solver_sha256": self.execution.get("solver_sha256"),
                "failure": str(exc),
            },
            persistent_write={"solver_write": False},
            feedback={"returned_to_learner": False},
            issues=["native_isolation_unverified"],
        )
        receipt["isolation"] = evidence.receipt()
        receipt["isolation_status"] = receipt["isolation"]["status"]
        receipt["native_isolation_rejected"] = True
        self._write_receipt(cell, receipt)
        if cell.get("produces_update"):
            self._record_update_for_cell(
                cell,
                self.update_by_id[cell["produces_update"]],
                receipt,
                request=None,
                response=None,
                cell_dir=self._cell_dir(cell),
            )
        self.warnings.append(f"{cell['cell_id']}:native_isolation_rejected:{exc}")

    def _prepare_native_cell(
        self,
        cell: Mapping[str, Any],
        cell_dir: Path,
        workspace: Path,
        solver_home: Path,
        solver_env: Mapping[str, str],
    ) -> NativeCellIsolation:
        protected = self._task_roots()
        try:
            spec = inspect_native_solver(
                self.execution["solver_command"],
                base=self.base_dir,
                repo=self.repo,
                protected_roots=protected,
            )
            runtime = inspect_python_runtime(
                spec.interpreter,
                repo=self.repo,
                protected_roots=protected,
            )
        except (ValueError, NativeIsolationError) as exc:
            raise NativeIsolationError(str(exc)) from exc
        expected_sha = self.execution.get("solver_sha256")
        if expected_sha is not None and spec.solver_sha256 != expected_sha:
            raise NativeIsolationError("solver file changed after execution binding")
        expected_interpreter = self.execution.get("native_interpreter")
        if expected_interpreter is not None and str(spec.interpreter) != expected_interpreter:
            raise NativeIsolationError("trusted interpreter changed after execution binding")
        grants = build_native_grants(
            spec,
            runtime,
            workspace=workspace,
            home=solver_home,
            cell_dir=cell_dir,
            repo=self.repo,
            protected_roots=protected,
        )
        denied_paths = collect_denied_probe_paths(
            repo=self.repo,
            runtime_tasks=self.runtime_tasks,
            current_task_id=cell["task_id"],
            output=self.output,
        )
        return run_native_isolation_probe(
            grants=grants,
            spec=spec,
            runtime=runtime,
            workspace=workspace,
            home=solver_home,
            cell_dir=cell_dir,
            env=solver_env,
            timeout_sec=float(cell["timeout_sec"]),
            denied_paths=denied_paths,
        )

    def _run_solver_process(
        self,
        cell: Mapping[str, Any],
        cell_dir: Path,
        workspace: Path,
        solver_command: Sequence[str],
        request_bytes: bytes,
        binding: Mapping[str, Any],
    ) -> dict[str, Any]:
        solver_home = cell_dir / "home"
        solver_home.mkdir(mode=0o700)
        native_ctx: NativeCellIsolation | None = None
        solver_confinement = False
        if self.execution.get("native_isolation"):
            native_executable = self.execution.get("native_interpreter")
            executable_dir = Path(str(native_executable)).parent if native_executable else None
            solver_env = clean_environment(home=solver_home, executable_dir=executable_dir)
            try:
                native_ctx = self._prepare_native_cell(
                    cell, cell_dir, workspace, solver_home, solver_env
                )
            except NativeIsolationError as exc:
                self._reject_native_cell(cell, binding, exc)
                raise
            run_command = list(native_ctx.solver_command)
        else:
            run_command, solver_confinement = wrap_solver_command(solver_command)
            executable_dir = (
                Path(run_command[0]).resolve().parent
                if run_command and Path(run_command[0]).is_absolute()
                else None
            )
            solver_env = clean_environment(home=solver_home, executable_dir=executable_dir)
        solver_started = time.monotonic()
        try:
            process = run_process_bounded(
                run_command,
                cwd=workspace,
                stdin_bytes=request_bytes,
                timeout_sec=float(cell["timeout_sec"]),
                stdout_path=cell_dir / "solver.stdout",
                stderr_path=cell_dir / "solver.stderr",
                env=solver_env,
            )
        except OSError as exc:
            process = {
                "returncode": 127,
                "timed_out": False,
                "elapsed_sec": time.monotonic() - solver_started,
                "stdout_bytes": b"",
                "stderr_bytes": str(exc).encode("utf-8"),
                "spawn_error": str(exc),
            }
        solver_elapsed = float(process["elapsed_sec"])
        launch_failure = False
        clean = False
        sandbox_violation = False
        if native_ctx is not None:
            launch_failure, clean, sandbox_violation = _classify_native_process(process)
        elif solver_confinement:
            sandbox_violation = sandbox_violation_in(process["stderr_bytes"])
        return {
            "process": process,
            "elapsed": solver_elapsed,
            "solver_confinement": solver_confinement,
            "sandbox_violation": sandbox_violation,
            "native_ctx": native_ctx,
            "native_launch_failure": launch_failure,
            "native_clean": clean,
        }

    def _execute_cell(self, cell: Mapping[str, Any]) -> None:
        if cell["phase"] in POST_PHASES and self.stage_closure is None:
            raise RuntimeError("post-learning cell reached before blind stage closure")
        _, block_reason = self._preconditions(cell)
        if block_reason is not None:
            self._settle_blocked(cell, block_reason)
            return
        cell_dir = self._cell_dir(cell)
        try:
            version, binding = self._resolve_cell_version(cell)
        except (VersionBindingError, VersionManifestDrift) as exc:
            binding_record = {"matched": False, "binding_rejected": True, "reason": str(exc)}
            receipt = self._blocked_receipt(
                cell,
                reason=f"version_binding_rejected:{exc}",
                binding=binding_record,
            )
            receipt["binding_rejected"] = True
            self._write_receipt(cell, receipt)
            self.binding_failures.append(f"{cell['cell_id']}:{exc}")
            if cell.get("produces_update"):
                self._record_update_for_cell(
                    cell,
                    self.update_by_id[cell["produces_update"]],
                    receipt,
                    request=None,
                    response=None,
                    cell_dir=cell_dir,
                )
            raise VersionBindingError(f"cell {cell['cell_id']} refused version binding: {exc}") from exc
        entries, injected, diag_block = self._diagnostic_context(cell, version["entries"])
        if diag_block is not None:
            self._settle_blocked(cell, diag_block)
            return
        request = self._make_request(cell, version, entries, injected)
        cell_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        sequence = self._next_sequence()
        write_json(
            cell_dir / "attempt_started.json",
            {
                "plan_sha256": self.plan["plan_sha256"],
                "cell_id": cell["cell_id"],
                "attempt_id": 1,
                "run_sequence": sequence,
                "started_at": now_utc(),
                "version_binding": binding,
            },
            exclusive=True,
        )
        write_json(cell_dir / "request.json", request, exclusive=True)
        learning_digest = learning_input_digest(request)
        workspace = cell_dir / "workspace"
        task = self.plan["tasks"][cell["task_id"]]
        runtime = self.runtime_tasks[cell["task_id"]]
        persistent_before = self._persistent_snapshot(cell["cell_id"])
        try:
            staged = stage_workspace(
                runtime,
                workspace,
                expected_public_digest=task["public_digest"],
            )
        except TaskBindingDrift as exc:
            receipt = self._blocked_receipt(
                cell,
                reason=f"task_binding_rejected:{exc}",
                binding=binding,
            )
            self._write_receipt(cell, receipt)
            self.binding_failures.append(f"{cell['cell_id']}:{exc}")
            raise
        request_bytes = json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")
        solver_command = self.execution["solver_command"]
        solver_outcome = self._run_solver_process(
            cell, cell_dir, workspace, solver_command, request_bytes, binding
        )
        process = solver_outcome["process"]
        solver_elapsed = float(solver_outcome["elapsed"])
        solver_confinement = bool(solver_outcome["solver_confinement"])
        sandbox_violation = bool(solver_outcome["sandbox_violation"])
        native_ctx = solver_outcome["native_ctx"]
        native_launch_failure = bool(solver_outcome["native_launch_failure"])
        native_clean = bool(solver_outcome["native_clean"])
        public_modified = False
        submit_result: dict[str, Any] = {
            "status": "no_delivery",
            "reason": "not_submitted",
            "artifact_digest": None,
        }
        try:
            submit_result = submit_workspace(
                workspace,
                public_hashes=staged,
                artifact_path=cell_dir / "artifacts" / "solution.py",
            )
        except Exception as exc:  # cleanup/auxiliary cannot overwrite a verdict
            self.warnings.append(f"{cell['cell_id']}:submit:{type(exc).__name__}:{exc}")
        public_modified = "public_file_modified" in str(submit_result.get("reason") or "")
        response = parse_solver_response(
            process["stdout_bytes"],
            returncode=int(process["returncode"]),
            timed_out=bool(process["timed_out"]),
            has_solution=submit_result.get("status") == "delivered",
        )
        persistent_after = self._persistent_snapshot(cell["cell_id"])
        persistent_changed = persistent_before != persistent_after
        write_json(
            cell_dir / "solver_response.json",
            {
                "status": response["status"],
                "native_completed": response["native_completed"],
                "final_answer": response["final_answer"],
                "usage": response["usage"],
                "valid": response["valid"],
            },
            exclusive=True,
        )
        artifact_path = cell_dir / "artifacts" / "solution.py"
        artifact_bytes = artifact_path.read_bytes() if artifact_path.is_file() else None
        artifact_digest = submit_result.get("artifact_digest")
        timed_out = bool(process["timed_out"])
        judge_result: dict[str, Any] | None = None
        if (
            submit_result.get("status") == "delivered"
            and artifact_bytes is not None
            and not native_launch_failure
        ):
            seed = seed_bytes_for(self.plan, cell)
            judge_result = judge_plan_cell(
                plan=self.plan,
                cell=cell,
                task_runtime=runtime,
                artifact_bytes=artifact_bytes,
                artifact_digest=artifact_digest,
                seed_bytes=seed,
                cell_dir=cell_dir,
                judge_python=self.execution["judge_python"],
                timeout_sec=float(cell["timeout_sec"]),
                repo=self.repo,
                base_dir=self.base_dir,
            )
        if judge_result is not None and judge_result.get("binding_ok"):
            terminal_status = str(judge_result["terminal_status"])
            reward = judge_result.get("reward")
            failure_reason = judge_result.get("failure_reason")
            if timed_out:
                failure_reason = failure_reason or None
            judge_cost = {
                "wall_seconds": float(judge_result["wall_seconds"]),
                "tokens": 0,
            }
            evidence_digest = str(judge_result["evidence_digest"])
            adapter_status = "delivered"
        elif judge_result is not None:
            terminal_status = "infra_failed"
            reward = None
            failure_reason = str(judge_result.get("failure_reason") or "judge_binding_failed")
            judge_cost = {"wall_seconds": float(judge_result["wall_seconds"]), "tokens": 0}
            evidence_digest = str(judge_result["evidence_digest"])
            adapter_status = "delivered"
        else:
            failure_reason = submit_result.get("reason")
            judge_cost = None
            evidence_digest = canonical_digest(
                {"cell_id": cell["cell_id"], "submission": submit_result.get("status")}
            )
            if submit_result.get("status") == "delivered":
                terminal_status = "infra_failed"
                failure_reason = "judge_not_run"
                adapter_status = "delivered"
            elif timed_out:
                terminal_status = "infra_failed"
                failure_reason = "solver_timeout"
                reward = None
                adapter_status = "timed_out"
            elif public_modified:
                terminal_status = "unknown"
                failure_reason = str(submit_result.get("reason"))
                reward = None
                adapter_status = "failed"
            elif process.get("spawn_error") or submit_result.get("status") == "failed":
                terminal_status = "infra_failed"
                failure_reason = str(
                    process.get("spawn_error") or submit_result.get("reason") or "solver_failed"
                )
                reward = None
                adapter_status = "failed"
            elif response["status"] == "no_delivery":
                terminal_status = "completed_fail"
                failure_reason = "no_delivery"
                reward = 0.0
                adapter_status = "no_delivery"
            elif response["status"] == "timed_out":
                terminal_status = "infra_failed"
                failure_reason = "solver_timeout"
                reward = None
                adapter_status = "timed_out"
            else:
                terminal_status = "unknown"
                failure_reason = "malformed_or_crashed_solver"
                reward = None
                adapter_status = "failed"
        if judge_result is not None and not judge_result.get("binding_ok"):
            failure_reason = str(judge_result.get("failure_reason") or "judge_binding_failed")
        exchange_info: dict[str, Any] = {}
        try:
            exchange_info = persist_exchange_artifacts(
                output=self.output,
                plan=self.plan,
                exchange=self.exchange,
                cell_id=cell["cell_id"],
                task_id=cell["task_id"],
                submission_status=adapter_status,
                artifact_digest=artifact_digest if adapter_status == "delivered" else None,
                terminal_status=terminal_status,
                reward=float(reward) if isinstance(reward, (int, float)) and not isinstance(reward, bool) else None,
                native_metrics=dict(judge_result.get("metrics") or {}) if judge_result else {},
                judge_cost=judge_cost,
                evidence_sha256=evidence_digest,
                version_digest=str(version["manifest_digest"]),
                execution=self.execution,
            )
        except Exception as exc:  # preserve business verdict; record auxiliary warning
            self.warnings.append(f"{cell['cell_id']}:exchange:{type(exc).__name__}:{exc}")
            exchange_info = {"error": str(exc)}
        native_info: dict[str, Any] | None = None
        if native_ctx is not None:
            native_info = {
                "solver_sha256": native_ctx.solver_sha256,
                "backend": native_ctx.backend,
                "probe_digest": native_ctx.probe_digest,
                "policy_digest": native_ctx.policy_digest,
                "grants_digest": native_ctx.grants_digest,
                "probe_passed": native_ctx.probe_record.get("passed") is True,
                "process_clean": native_clean,
                "launch_failure": native_launch_failure,
            }
        isolation = self._isolation_receipt(
            cell,
            version=version,
            binding=binding,
            staged=staged,
            public_modified=public_modified,
            persistent_changed=persistent_changed,
            persistent_before=persistent_before,
            persistent_after=persistent_after,
            request_digest=learning_digest,
            injected=injected,
            sandbox_violation=sandbox_violation,
            solver_confinement=solver_confinement,
            native=native_info,
        )
        usage = response.get("usage") or {}
        input_tokens, output_tokens = _usage_tokens(usage)
        tokens = input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None
        cost_usd = usage.get("cost_usd") if isinstance(usage.get("cost_usd"), (int, float)) and not isinstance(usage.get("cost_usd"), bool) else None
        judge_wall = float(judge_result["wall_seconds"]) if judge_result else None
        cost = {
            "wall_seconds": solver_elapsed + (judge_wall or 0.0),
            "solver_wall_seconds": solver_elapsed,
            "judge_wall_seconds": judge_wall,
            "card_seconds": 0.0 if judge_result is not None else None,
            "device_seconds": 0.0,
            "tokens": tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "metering_complete": tokens is not None,
            "observed_lower_bound": tokens is None,
            "solver": {
                "wall_seconds": solver_elapsed,
                "tokens": tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "metering_complete": tokens is not None,
                "cost_usd": cost_usd,
            },
            "judge": {
                "wall_seconds": judge_wall,
                "card_seconds": 0.0 if judge_result is not None else None,
                "tokens": 0 if judge_result is not None else None,
            },
        }
        cleanup_warnings: list[str] = []
        for path in (workspace, cell_dir / "judge_workspace"):
            try:
                _safe_remove(path, parent=cell_dir)
            except Exception as exc:
                cleanup_warnings.append(f"cleanup_failed:{path.name}:{type(exc).__name__}:{exc}")
        if cleanup_warnings:
            self.warnings.extend(f"{cell['cell_id']}:{item}" for item in cleanup_warnings)
        judge_isolation_mode = (
            judge_result.get("isolation_mode")
            if judge_result is not None
            else None
        )
        judge_fallback_reason = (
            judge_result.get("isolation_fallback_reason")
            if judge_result is not None
            else None
        )
        if judge_isolation_mode == "python_audit_worker_fallback":
            self.warnings.append(
                f"{cell['cell_id']}:judge_isolation_fallback:{judge_fallback_reason}"
            )
        receipt = self._base_receipt(cell)
        receipt.update(
            {
                "plan_status": "executed",
                "terminal_status": terminal_status,
                "failure_reason": failure_reason,
                "blocked_reason": None,
                "isolation_status": isolation["status"],
                "isolation": isolation,
                "version_binding": binding,
                "input_binding": {
                    "planned": cell["input_digest"],
                    "seed_commitment": cell["seed_commitment"],
                    "task_digest": task["task_digest"],
                    "matched": True,
                },
                "cost": cost,
                "metrics": dict(judge_result.get("metrics") or {}) if judge_result else {},
                "verdict": {
                    "status": exchange_info.get("verdict_status"),
                    "submission_digest": exchange_info.get("submission_digest"),
                    "evidence_digest": evidence_digest,
                    "reward": reward,
                },
                "submission_digest": exchange_info.get("submission_digest"),
                "evidence_digest": evidence_digest,
                "timed_out": timed_out,
                "run_sequence": sequence,
                "blind_stage_closed": bool(self.stage_closure) if cell["phase"] in POST_PHASES else None,
                "learning_context_digest": learning_digest,
                "cleanup_warnings": cleanup_warnings,
                "auxiliary_metrics": {
                    "cleanup_warnings": cleanup_warnings,
                    "judge_binding_ok": bool(judge_result.get("binding_ok")) if judge_result else None,
                    "judge_isolation_mode": judge_isolation_mode or ("official_cpu_judge" if judge_result else None),
                    "judge_fallback_reason": judge_fallback_reason,
                    "solver_status": response["status"],
                    "native_isolation": bool(native_ctx),
                    "solver_sha256": self.execution.get("solver_sha256"),
                    "native_isolation_backend": native_ctx.backend if native_ctx else None,
                },
                "provenance": _execution_provenance(self.execution),
            }
        )
        self._write_receipt(cell, receipt)
        if cell.get("produces_update"):
            self._record_update_for_cell(
                cell,
                self.update_by_id[cell["produces_update"]],
                self.receipts[cell["cell_id"]],
                request=request,
                response=response,
                cell_dir=cell_dir,
                version=version,
            )

    def _isolation_receipt(
        self,
        cell: Mapping[str, Any],
        *,
        version: Mapping[str, Any],
        binding: Mapping[str, Any],
        staged: Mapping[str, str],
        public_modified: bool,
        persistent_changed: bool,
        persistent_before: str,
        persistent_after: str,
        request_digest: str,
        injected: Mapping[str, Any] | None,
        sandbox_violation: bool,
        solver_confinement: bool,
        native: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        issues: list[str] = []
        if public_modified:
            issues.append("public_file_modified")
        if persistent_changed:
            issues.append("unauthorized_write")
        if sandbox_violation:
            issues.append("sandbox_violation")
        development_fixture = bool(self.execution.get("fixture_agent"))
        if native is not None:
            native_issues, access = _native_access_record(
                native,
                sandbox_violation=sandbox_violation,
                public_modified=public_modified,
            )
            for issue in native_issues:
                if issue not in issues:
                    issues.append(issue)
        elif solver_confinement and development_fixture:
            # The development fixture keeps its explicitly non-production flow,
            # but the audit hook is labelled development-only and is never
            # recorded as formal host isolation evidence.
            access = {
                "oracle_readable": False,
                "other_session_materials": False,
                "process_confinement": "python_audit_hook",
                "confinement_evidence": "development_only_python_audit_hook",
                "formal_isolation_evidence": False,
                "development_only": True,
                "evidence_scope": "development_only",
            }
        elif solver_confinement:
            access = {
                "oracle_readable": "unknown",
                "other_session_materials": "unknown",
                "process_confinement": "python_audit_hook",
                "confinement_evidence": "development_only_python_audit_hook",
                "formal_isolation_evidence": False,
                "development_only": True,
                "evidence_scope": "development_only",
            }
            issues.append("development_only_audit_hook_not_formal_isolation")
        else:
            # No host access-confinement evidence was applied to this external
            # command. Do not infer oracle/session isolation or mark it valid.
            access = {
                "oracle_readable": "unknown",
                "other_session_materials": "unknown",
                "process_confinement": "unknown",
                "observed_process_confinement": "none",
                "confinement_evidence": "none",
                "formal_isolation_evidence": False,
                "development_only": False,
                "evidence_scope": "unverified",
            }
            issues.append("access_confinement_unverified")
        evidence = IsolationEvidence(
            session_id=cell["cell_id"],
            plan_sha256=self.plan["plan_sha256"],
            purpose=cell["purpose"],
            authorization={
                "public_files": dict(staged),
                "version_role": cell["version_role"],
                "version_manifest_digest": version["manifest_digest"],
                "injected_experience": dict(injected) if injected else None,
            },
            actual_access={
                "staged_files": sorted(staged),
                "workspace_private": True,
                **access,
                "public_fixture_intact": not public_modified,
                "sandbox_violation": sandbox_violation,
                "allowed_inputs_digest": request_digest,
            },
            persistent_write={
                "solver_write": persistent_changed,
                "host_update_allowed": bool(cell.get("produces_update")),
                "before_digest": persistent_before,
                "after_digest": persistent_after,
            },
            feedback={
                "returned_to_learner": False,
                "judge_private_fields_excluded": True,
                "learning_context_digest": request_digest,
            },
            issues=issues,
        )
        return evidence.receipt()

    # ---------------------------------------------------------------- update
    def _record_update_for_cell(
        self,
        cell: Mapping[str, Any],
        update_spec: Mapping[str, Any],
        receipt: Mapping[str, Any],
        *,
        request: Mapping[str, Any] | None,
        response: Mapping[str, Any] | None,
        cell_dir: Path,
        version: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        update_id = update_spec["update_id"]
        existing = self.updates.get(update_id)
        if existing is not None:
            return existing
        started = time.monotonic()
        parent_role = update_spec["parent_role"]
        parent_record = self.plan["versions"][parent_role]
        parent_version_id = str(parent_record["version_id"])
        parent_unavailable_reason = None
        parent_entries: list[dict[str, Any]] = []
        parent_manifest: dict[str, Any] | None = None
        if parent_record["generated"]:
            parent_updates = [
                update
                for update in self.plan["updates"]
                if update["child_role"] == parent_role
                and update.get("chain_id") == update_spec.get("chain_id")
                and (update_spec.get("branch") is None or update.get("branch") == update_spec.get("branch"))
            ]
            parent_update = None
            for candidate in parent_updates:
                stored = self.updates.get(candidate["update_id"])
                if stored and stored.get("status") == "updated":
                    parent_update = stored
                    break
            if parent_update is None:
                parent_unavailable_reason = f"parent_version_unavailable:{parent_role}"
                parent_manifest = dict(parent_record.get("manifest_template") or {})
                parent_digest = manifest_digest(parent_manifest)
                parent_entries = []
            else:
                snapshot = verify_snapshot_reference(
                    self._snapshot_path(parent_update["snapshot_ref"]),
                    expected_manifest_digest=parent_update["child_manifest_digest"],
                    expected_version_id=parent_update.get("child_version_id"),
                )
                parent_manifest = snapshot["manifest"]
                parent_digest = snapshot["manifest_digest"]
                parent_entries = snapshot["entries"]
                parent_version_id = str(parent_update["child_version_id"])
        else:
            if version is not None and cell["version_role"] == parent_role:
                parent_manifest = dict(version["manifest"])
                parent_digest = str(version["manifest_digest"])
            else:
                parent_manifest = dict(parent_record["manifest"])
                parent_digest = str(parent_record["manifest_digest"])
            parent_entries = self._version_entries(parent_role)
        source = str(update_spec.get("source") or self.plan["learning_source"])
        base_receipt: dict[str, Any] = {
            "plan_sha256": self.plan["plan_sha256"],
            "plan_id": self.plan["plan_id"],
            "branch": update_spec["branch"],
            "update_id": update_id,
            "parent_role": parent_role,
            "child_role": update_spec["child_role"],
            "parent_version_id": parent_version_id,
            "parent_manifest_digest": parent_digest,
            "source": source,
            "training_session_id": cell["cell_id"],
            "authorized_inputs": [
                str(self.plan["tasks"][cell["task_id"]]["public_digest"]),
                str(self.plan["tasks"][cell["task_id"]]["instructions_sha256"]),
            ],
            "learning_policy_digest": self._learning_policy_digest(update_spec),
            "task_cost": dict(receipt.get("cost") or {}),
            "attempt_count": 1,
        }
        if update_spec.get("chain_id") is not None:
            base_receipt["chain_id"] = update_spec["chain_id"]
        if update_spec.get("pair_id") is not None:
            base_receipt["pair_id"] = update_spec["pair_id"]
        mutable = list(update_spec.get("authorized_scope") or self.plan["mutable_components"])
        receipt_plan_status = receipt.get("plan_status")
        terminal = receipt.get("terminal_status")
        isolation_status = receipt.get("isolation_status")
        if receipt_plan_status == "blocked":
            base_receipt.update(
                {
                    "status": "blocked",
                    "reason": f"learning_session_blocked:{receipt.get('blocked_reason')}",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                    "learning_cost": {
                        "wall_seconds": None,
                        "tokens": None,
                        "metering_complete": False,
                        "not_started": True,
                    },
                }
            )
            return self._store_update(base_receipt)
        if terminal != "completed_pass":
            base_receipt.update(
                {
                    "status": "blocked",
                    "reason": f"learning_session_not_passed:{terminal}",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                    "learning_cost": {
                        "wall_seconds": 0.0,
                        "tokens": 0,
                        "metering_complete": True,
                    },
                }
            )
            return self._store_update(base_receipt)
        if isolation_status != "valid":
            base_receipt.update(
                {
                    "status": "blocked",
                    "reason": f"learning_session_isolation_{isolation_status}",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                    "learning_cost": {
                        "wall_seconds": 0.0,
                        "tokens": 0,
                        "metering_complete": True,
                    },
                }
            )
            return self._store_update(base_receipt)
        if parent_unavailable_reason is not None or parent_manifest is None:
            base_receipt.update(
                {
                    "status": "blocked",
                    "reason": parent_unavailable_reason or "parent_version_unavailable",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                    "learning_cost": {
                        "wall_seconds": 0.0,
                        "tokens": 0,
                        "metering_complete": True,
                    },
                }
            )
            return self._store_update(base_receipt)
        material: dict[str, Any] = {}
        if source == "controlled_injection":
            experience, material_reason, status = self._controlled_experience(
                cell, request, response, receipt
            )
            if experience is None:
                base_receipt.update(
                    {
                        "status": status,
                        "reason": material_reason,
                        "changes": [],
                        "readback": {"status": "not_run"},
                        "child_version_id": None,
                        "child_manifest_digest": None,
                        "learning_cost": {
                            "wall_seconds": time.monotonic() - started,
                            "tokens": 0,
                            "metering_complete": True,
                            "source": "fixed_rule_no_model_call",
                        },
                    }
                )
                return self._store_update(base_receipt)
        else:
            found_material = self._native_material(cell, response)
            if found_material is None:
                base_receipt.update(
                    {
                        "status": "blocked",
                        "reason": (
                            "native_update_missing"
                            if source == "agent_native"
                            else "human_update_missing"
                        ),
                        "changes": [],
                        "readback": {"status": "not_run"},
                        "child_version_id": None,
                        "child_manifest_digest": None,
                        "learning_cost": {
                            "wall_seconds": None,
                            "tokens": None,
                            "metering_complete": False,
                            "not_started": True,
                        },
                    }
                )
                return self._store_update(base_receipt)
            material = found_material
            material_source = material.get("source")
            if material_source != source:
                base_receipt.update(
                    {
                        "status": "blocked",
                        "reason": f"update_source_mismatch:{material_source}!={source}",
                        "changes": [],
                        "readback": {"status": "not_run"},
                        "child_version_id": None,
                        "child_manifest_digest": None,
                    }
                )
                return self._store_update(base_receipt)
            material_status = str(material.get("status") or "updated")
            if material_status in {"no_change", "failed", "blocked"}:
                base_receipt.update(
                    {
                        "status": material_status,
                        "reason": material.get("reason"),
                        "changes": list(material.get("changes") or []),
                        "readback": dict(material.get("readback") or {"status": "not_run"}),
                        "child_version_id": None,
                        "child_manifest_digest": None,
                        "learning_cost": dict(material.get("learning_cost") or {}),
                    }
                )
                return self._store_update(base_receipt)
            if material_status != "updated":
                base_receipt.update(
                    {
                        "status": "failed",
                        "reason": f"invalid_update_status:{material_status}",
                        "changes": [],
                        "readback": {"status": "not_run"},
                    }
                )
                return self._store_update(base_receipt)
            evidence_status = self._validate_native_evidence(material, source, cell)
            if evidence_status is not None:
                base_receipt.update(
                    {
                        "status": "blocked",
                        "reason": evidence_status,
                        "changes": [],
                        "readback": {"status": "not_run"},
                        "child_version_id": None,
                        "child_manifest_digest": None,
                        "learning_cost": dict(material.get("learning_cost") or {}),
                    }
                )
                return self._store_update(base_receipt)
            raw_experience = material.get("experience")
            if not isinstance(raw_experience, Mapping):
                base_receipt.update(
                    {
                        "status": "failed",
                        "reason": "experience_missing",
                        "changes": [],
                        "readback": {"status": "not_run"},
                        "child_version_id": None,
                        "child_manifest_digest": None,
                    }
                )
                return self._store_update(base_receipt)
            source_digest = canonical_digest(
                {
                    "task_digest": self.plan["tasks"][cell["task_id"]]["task_digest"],
                    "instructions_sha256": self.plan["tasks"][cell["task_id"]]["instructions_sha256"],
                    "experience_body": str(raw_experience.get("body") or "").strip(),
                }
            )
            try:
                experience = normalize_experience(raw_experience, source_digest=source_digest)
            except ValueError as exc:
                base_receipt.update(
                    {
                        "status": "failed",
                        "reason": f"invalid_experience:{exc}",
                        "changes": [],
                        "readback": {"status": "not_run"},
                        "child_version_id": None,
                        "child_manifest_digest": None,
                    }
                )
                return self._store_update(base_receipt)
        admission = admit_experience(parent_entries, experience)
        if admission["status"] == "conflict":
            base_receipt.update(
                {
                    "status": "failed",
                    "reason": "experience_conflict",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                }
            )
            return self._store_update(base_receipt)
        new_entry = admission["entry"] if admission["status"] == "accepted" else admission["entry"]
        entries = [dict(item) for item in parent_entries]
        if admission["status"] == "accepted":
            entries.append(dict(new_entry))
        if len(entries) != len(parent_entries) + (1 if admission["status"] == "accepted" else 0):
            base_receipt.update(
                {
                    "status": "failed",
                    "reason": "unauthorized_knowledge_delta",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                }
            )
            return self._store_update(base_receipt)
        payload = snapshot_payload(entries)
        manifest_updates: dict[str, Any] = {
            "knowledge_digest": payload["knowledge_digest"],
            "index_digest": payload["index_digest"],
        }
        material_updates = material.get("manifest_updates") if material else None
        if isinstance(material_updates, Mapping):
            for key, value in material_updates.items():
                if key in {"knowledge_digest", "index_digest", "version_id", "parent", "learning_revision"}:
                    if key in {"knowledge_digest", "index_digest"} and value != manifest_updates[key]:
                        base_receipt.update(
                            {
                                "status": "failed",
                                "reason": "manifest_updates_conflict_with_snapshot",
                                "changes": [],
                                "readback": {"status": "not_run"},
                                "child_version_id": None,
                                "child_manifest_digest": None,
                            }
                        )
                        return self._store_update(base_receipt)
                    continue
                manifest_updates[key] = value
        child_version_id = f"{parent_version_id}+{update_id}"
        try:
            child_manifest, child_digest = apply_manifest_update(
                parent_manifest,
                version_id=child_version_id,
                updates=manifest_updates,
                mutable_components=mutable,
                base_knowledge_digest=parent_manifest.get("knowledge_digest"),
            )
        except ValueError as exc:
            base_receipt.update(
                {
                    "status": "failed",
                    "reason": f"unauthorized_or_invalid_manifest_update:{exc}",
                    "changes": [],
                    "readback": {"status": "not_run"},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                }
            )
            return self._store_update(base_receipt)
        snapshot_dir = self.output / "versions" / update_id
        try:
            snapshot_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
            written = write_knowledge_snapshot(snapshot_dir, entries)
            if (
                written["knowledge_digest"] != child_manifest.get("knowledge_digest")
                or written["index_digest"] != child_manifest.get("index_digest")
            ):
                raise ValueError("snapshot digest differs from child manifest")
            write_json(snapshot_dir / "manifest.json", child_manifest, exclusive=True)
            verify_snapshot_reference(
                snapshot_dir,
                expected_manifest_digest=child_digest,
                expected_version_id=child_version_id,
            )
            from mindie_bench.evaluation.evolution_protocol import LocalKnowledgeBackend

            readback = LocalKnowledgeBackend().readback(
                snapshot_dir, str(new_entry["identity"])
            )
        except Exception as exc:
            base_receipt.update(
                {
                    "status": "failed",
                    "reason": f"readback_failed:{type(exc).__name__}:{exc}",
                    "changes": [],
                    "readback": {"status": "failed", "reason": str(exc)},
                    "child_version_id": None,
                    "child_manifest_digest": None,
                    "learning_cost": dict(material.get("learning_cost") or {
                        "wall_seconds": time.monotonic() - started,
                        "tokens": 0 if source == "controlled_injection" else None,
                        "metering_complete": source == "controlled_injection",
                    }),
                }
            )
            return self._store_update(base_receipt)
        changes = [
            {
                "component": "knowledge_append",
                "path": "knowledge.json",
                "before_digest": parent_manifest.get("knowledge_digest"),
                "after_digest": written["knowledge_digest"],
                "entry_identity": new_entry["identity"],
            }
        ]
        for key in sorted(manifest_updates):
            if key in {"knowledge_digest", "index_digest"}:
                continue
            changes.append(
                {
                    "component": key,
                    "before_digest": parent_manifest.get(key),
                    "after_digest": child_manifest.get(key),
                }
            )
        base_receipt.update(
            {
                "status": "updated",
                "reason": None,
                "child_version_id": child_version_id,
                "child_manifest_digest": child_digest,
                "changes": changes,
                "readback": readback,
                "experience_identity": new_entry["identity"],
                "experience_title": new_entry["title"],
                "snapshot_ref": f"versions/{update_id}",
                "learning_cost": dict(material.get("learning_cost") or {
                    "wall_seconds": time.monotonic() - started,
                    "card_seconds": 0.0,
                    "tokens": 0 if source == "controlled_injection" else None,
                    "input_tokens": 0 if source == "controlled_injection" else None,
                    "output_tokens": 0 if source == "controlled_injection" else None,
                    "cost_usd": 0.0 if source == "controlled_injection" else None,
                    "metering_complete": source == "controlled_injection",
                    "observed_lower_bound": source != "controlled_injection",
                    "source": "fixed_rule_no_model_call" if source == "controlled_injection" else source,
                }),
            }
        )
        return self._store_update(base_receipt)

    def _store_update(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        stored = record_update_receipt(self.output / "updates", receipt)
        existing = self.updates.get(stored["update_id"])
        if existing is not None and existing != stored:
            raise ValueError(f"conflicting update receipt replay: {stored['update_id']}")
        self.updates[stored["update_id"]] = stored
        self._append_event(
            {
                "event": "update_recorded",
                "update_id": stored["update_id"],
                "status": stored["status"],
                "reason": stored.get("reason"),
            }
        )
        return stored

    def _learning_policy_digest(self, update_spec: Mapping[str, Any]) -> str:
        child_role = update_spec["child_role"]
        record = self.plan["versions"].get(child_role, {})
        if record.get("learning_policy_digest"):
            return str(record["learning_policy_digest"])
        return canonical_digest(
            {
                "learning_source": self.plan["learning_source"],
                "mutable_components": self.plan["mutable_components"],
                "authorized_scope": update_spec.get("authorized_scope"),
                "execution": self.plan.get("execution") or {},
            }
        )

    def _controlled_experience(
        self,
        cell: Mapping[str, Any],
        request: Mapping[str, Any] | None,
        response: Mapping[str, Any] | None,
        receipt: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None, str]:
        if request is None or response is None:
            return None, "learning_session_context_missing", "blocked"
        if not response.get("native_completed"):
            return None, "foreground_incomplete", "blocked"
        if response.get("status") != "delivered":
            return None, f"foreground_not_delivered:{response.get('status')}", "blocked"
        final_answer = response.get("final_answer")
        if not isinstance(final_answer, str) or not final_answer.strip():
            return None, "capture_failed:no_public_final_answer", "blocked"
        binding = self.plan["tasks"][cell["task_id"]]
        instruction = str((request.get("task") or {}).get("instruction") or "").strip()
        body = (
            "Public task observation:\n"
            + instruction
            + "\n\nPublic final answer:\n"
            + final_answer.strip()
        )
        if len(body) > 64000:
            body = body[:64000]
        title_line = next(
            (line.strip() for line in instruction.splitlines() if line.strip()),
            "Public observation",
        )
        source_digest = canonical_digest(
            {
                "task_digest": binding["task_digest"],
                "instructions_sha256": binding["instructions_sha256"],
                "public_final_answer_sha256": sha256_bytes(final_answer.strip().encode("utf-8")),
            }
        )
        try:
            entry = normalize_experience(
                {
                    "title": title_line[:200],
                    "body": body,
                    "conditions": {},
                    "source": {
                        "source_kind": "controlled_injection",
                        "training_session_id": cell["cell_id"],
                        "source_group": binding.get("source_group"),
                    },
                },
                source_digest=source_digest,
            )
        except ValueError as exc:
            return None, f"capture_failed:{exc}", "failed"
        return entry, None, "updated"

    def _native_material(
        self, cell: Mapping[str, Any], response: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        provided = self.execution.get("native_updates") or {}
        update_id = cell.get("produces_update")
        value = provided.get(update_id) if isinstance(provided, Mapping) else None
        if value is None and cell.get("produces_update"):
            value = provided.get(cell["produces_update"])
        if value is None:
            value = provided.get(cell["cell_id"])
        if isinstance(value, str):
            path = Path(value)
            if path.is_file():
                value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, Mapping):
            return dict(value)
        if response and isinstance(response.get("native_update"), Mapping):
            # Native update evidence belongs to the Agent's public response, but
            # controlled injection is never derived from this branch.
            return dict(response["native_update"])
        return None

    def _validate_native_evidence(
        self,
        material: Mapping[str, Any],
        source: str,
        cell: Mapping[str, Any],
    ) -> str | None:
        material_source = material.get("source")
        if material_source != source:
            return f"update_source_mismatch:{material_source}!={source}"
        evidence = material.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence:
            return "native_write_evidence_missing"
        for key in _required_native_evidence(self.execution):
            if key not in evidence or not evidence[key]:
                return f"native_write_evidence_missing:{key}"
            value_error = _native_evidence_value_error(key, evidence[key], cell)
            if value_error is not None:
                return value_error
        expected_update_id = cell.get("produces_update")
        material_update_id = material.get("update_id")
        if not isinstance(material_update_id, str) or not material_update_id:
            return "native_update_identity_missing:update_id"
        if expected_update_id is None or material_update_id != expected_update_id:
            return "native_update_identity_mismatch"
        material_session_id = material.get("training_session_id")
        if not isinstance(material_session_id, str) or not material_session_id:
            return "native_update_identity_missing:training_session_id"
        if material_session_id != cell.get("cell_id"):
            return "native_update_identity_mismatch"
        if source == "human" and not material.get("human_author"):
            return "human_source_author_missing"
        return None

    # ---------------------------------------------------------------- stages
    def _create_stage_closure(self) -> None:
        closure_path = self.output / "stage_closure.json"
        if closure_path.exists():
            closure = read_json(closure_path)
            self._verify_stage_closure(closure)
            self.stage_closure = closure
            return
        ups: dict[str, Any] = {}
        for update_id, update in sorted(self.update_by_id.items()):
            stored = self.updates.get(update_id)
            if stored is None:
                raise StageClosureDrift(
                    f"cannot close RSI stage before update receipt exists: {update_id}"
                )
            ups[update_id] = {
                "status": stored.get("status"),
                "reason": stored.get("reason"),
                "child_manifest_digest": stored.get("child_manifest_digest"),
                "snapshot_ref": stored.get("snapshot_ref"),
                "child_version_id": stored.get("child_version_id"),
            }
        versions: dict[str, Any] = {}
        for chain in self.plan["chains"]:
            roles: dict[str, Any] = {
                "V0": {
                    "available": True,
                    "manifest_digest": self.plan["versions"]["V0"]["manifest_digest"],
                    "version_id": self.plan["versions"]["V0"]["version_id"],
                    "snapshot_ref": None,
                    "reason": None,
                }
            }
            by_child = {
                update["child_role"]: update["update_id"]
                for update in self.plan["updates"]
                if update.get("chain_id") == chain
            }
            for role, parent_role in (("V1", "V0"), ("V2_exp", "V1"), ("V2_control", "V0")):
                update_id = by_child.get(role)
                stored = self.updates.get(update_id) if update_id else None
                plan_version = self.plan["versions"].get(role)
                if plan_version is not None and not plan_version.get("generated"):
                    roles[role] = {
                        "available": True,
                        "manifest_digest": plan_version["manifest_digest"],
                        "version_id": plan_version["version_id"],
                        "snapshot_ref": None,
                        "reason": None,
                        "update_id": update_id,
                    }
                    continue
                if role == "V2_exp":
                    parent = roles.get(parent_role, {})
                    if not parent.get("available"):
                        roles[role] = {
                            "available": False,
                            "reason": f"parent_version_unavailable:{parent_role}",
                            "manifest_digest": None,
                            "version_id": None,
                            "snapshot_ref": None,
                        }
                        continue
                if stored and stored.get("status") == "updated":
                    roles[role] = {
                        "available": True,
                        "manifest_digest": stored.get("child_manifest_digest"),
                        "version_id": stored.get("child_version_id"),
                        "snapshot_ref": stored.get("snapshot_ref"),
                        "reason": None,
                        "update_id": update_id,
                    }
                else:
                    roles[role] = {
                        "available": False,
                        "reason": (
                            f"update_{stored.get('status')}:{stored.get('reason')}"
                            if stored
                            else "update_missing"
                        ),
                        "manifest_digest": None,
                        "version_id": None,
                        "snapshot_ref": None,
                        "update_id": update_id,
                    }
            versions[chain] = roles
        missing = [
            {
                "chain_id": chain,
                "version_role": role,
                "reason": record.get("reason"),
            }
            for chain, roles in versions.items()
            for role, record in roles.items()
            if not record.get("available")
        ]
        closure = {
            "schema_version": STAGE_CLOSURE_SCHEMA,
            "plan_sha256": self.plan["plan_sha256"],
            "plan_id": self.plan["plan_id"],
            "sequence": self.sequence,
            "learning_cells": sorted(
                cell["cell_id"]
                for cell in self.plan["cells"]
                if cell["phase"] in LEARNING_PHASES
            ),
            "updates": ups,
            "versions": versions,
            "missing": missing,
            "all_learning_settled": True,
            "locked_at": now_utc(),
        }
        write_json(closure_path, closure, exclusive=True)
        self.stage_closure = closure
        self._append_event({"event": "stage_closed", "missing": len(missing)})

    # ------------------------------------------------------------------- run
    def run(self) -> dict[str, Any]:
        """Execute all planned cells in dependency and blind-stage order."""
        self.prepare()
        rsi_stage = self.plan["study_kind"] == "rsi"
        while True:
            unsettled = [
                cell for cell in self.plan["cells"] if cell["cell_id"] not in self.receipts
            ]
            if not unsettled:
                break
            if rsi_stage and self.stage_closure is None:
                learning_unsettled = [
                    cell for cell in unsettled if cell["phase"] in LEARNING_PHASES
                ]
                if not learning_unsettled:
                    self._create_stage_closure()
                else:
                    ready_learning = [
                        cell
                        for cell in learning_unsettled
                        if not self._awaiting_dependencies(cell)
                    ]
                    if not ready_learning:
                        raise RuntimeError("no ready RSI learning cell; dependency state is inconsistent")
                    ready_learning.sort(key=lambda item: item["order_index"])
                    self._execute_cell(ready_learning[0])
                    continue
            ready = []
            for cell in unsettled:
                if rsi_stage and cell["phase"] in POST_PHASES and self.stage_closure is None:
                    continue
                if self._awaiting_dependencies(cell):
                    continue
                ready.append(cell)
            if not ready:
                raise RuntimeError("no ready planned cell; dependency state is inconsistent")
            ready.sort(key=lambda item: item["order_index"])
            self._execute_cell(ready[0])
        summary = self._write_summary()
        return summary

    def _write_summary(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        isolation_counts: dict[str, int] = {}
        for receipt in self.receipts.values():
            status = str(receipt.get("terminal_status") or receipt.get("plan_status"))
            statuses[status] = statuses.get(status, 0) + 1
            iso = str(receipt.get("isolation_status"))
            isolation_counts[iso] = isolation_counts.get(iso, 0) + 1
        update_statuses: dict[str, int] = {}
        for update in self.updates.values():
            status = str(update.get("status"))
            update_statuses[status] = update_statuses.get(status, 0) + 1
        actual_failures = [
            receipt["cell_id"]
            for receipt in self.receipts.values()
            if receipt.get("terminal_status") in {"infra_failed", "unknown"}
            or receipt.get("binding_rejected")
        ]
        summary = {
            "schema_version": "mindie-bench/evolution-run-summary/1",
            "plan_id": self.plan["plan_id"],
            "plan_sha256": self.plan["plan_sha256"],
            "study_kind": self.plan["study_kind"],
            "provenance": _execution_provenance(self.execution),
            "planned_cells": len(self.plan["cells"]),
            "settled_cells": len(self.receipts),
            "complete": len(self.receipts) == len(self.plan["cells"]),
            "statuses": dict(sorted(statuses.items())),
            "isolation": dict(sorted(isolation_counts.items())),
            "updates": dict(sorted(update_statuses.items())),
            "stage_closure": bool(self.stage_closure),
            "binding_failures": list(self.binding_failures),
            "actual_failures": sorted(actual_failures),
            "warnings": list(self.warnings),
            "finished_at": now_utc(),
        }
        write_json(self.output / "run_summary.json", summary)
        return summary


def _usage_tokens(usage: Mapping[str, Any]) -> tuple[int | None, int | None]:
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    def valid(value: object) -> int | None:
        return value if type(value) is int and value >= 0 else None

    return valid(input_tokens), valid(output_tokens)


def run_evolution_plan(
    plan_path: Path,
    output: Path,
    *,
    repo: Path | None = None,
    config: object = None,
    solver_command: object = None,
    fixture_agent: bool = False,
    native_isolation: bool = False,
    judge_python: str | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Load a frozen plan and execute it with the supplied public host binding."""
    plan = load_plan(Path(plan_path))
    runtime_repo = Path(
        repo or (plan.get("runtime") or {}).get("repo") or Path.cwd()
    ).resolve()
    run_config = load_execution_config(config)
    invocation_base = Path.cwd()
    execution = resolve_execution(
        plan,
        run_config,
        cli_command=solver_command,
        cli_fixture=fixture_agent or None,
        cli_judge_python=judge_python,
        cli_native_isolation=native_isolation,
        ledger_path=ledger_path,
        invocation_base=invocation_base,
    )
    runner = EvolutionRunner(plan, Path(output), execution=execution, repo=runtime_repo)
    return runner.run()


def run_evolution(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Alias for ``run_evolution_plan``."""
    return run_evolution_plan(*args, **kwargs)


__all__ = [
    "EvolutionRunner",
    "StageClosureDrift",
    "run_evolution",
    "run_evolution_plan",
]
