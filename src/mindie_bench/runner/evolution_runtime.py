"""Execution-side helpers for evolution sessions and exchange artifacts.

[Role] Stage single-task workspaces, run bounded solver/judge subprocesses,
verify frozen task/version bindings and persist MindIE-Agent compatible JSON.
[Invariants] No Agent-private imports, no inherited credentials, business
verdicts are produced only by the independent judge, and blocked or missing
evidence never becomes a synthetic pass.
[Timeouts & Locks] Subprocess waits are bounded by the session budget; process
groups are terminated on timeout. No persistent locks are owned here.
[Side-Effect Policy] Writes only the passed cell/output directories.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import runpy
import shlex
import shutil
import signal
import stat
import subprocess  # nosec B404 - fixed, pinned subprocess boundaries; never shell=True
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_bench.evaluation.evolution_protocol import (
    canonical_digest,
    is_digest,
    load_document,
    manifest_digest,
    normalize_manifest,
    read_knowledge_snapshot,
    sha256_bytes,
)
from mindie_bench.integrations.evolution_exchange import (
    BenchmarkSpec,
    CaseAssignment,
    CaseSpec,
    CaseVerdict,
    ResourceUsage,
    Submission,
    case_digest,
    manifest_document,
    submission_digest,
    validate_exchange_manifest,
    validate_exchange_report,
    verdict_document,
    write_exchange_json,
)
from mindie_bench.runner.evolution_native import (
    NativeIsolationError,
    best_effort_solver_digest,
    inspect_native_solver,
    inspect_python_runtime,
)

SESSION_PROTOCOL = "mindie-bench-evolution-session/1"
COMMAND_JUDGE_PROTOCOL = "mindie-bench-command-judge/1"

_SOLVER_AUDIT_WRAPPER = r"""
import os, resource, runpy, sys
for key, hard in ((resource.RLIMIT_CPU, 60), (resource.RLIMIT_CORE, 0),
                  (resource.RLIMIT_FSIZE, 262144), (resource.RLIMIT_NOFILE, 64)):
    try:
        resource.setrlimit(key, (hard, hard))
    except Exception:
        pass
script = os.path.realpath(sys.argv[1])
script_args = sys.argv[2:]
sys.argv = [script, *script_args]
root = os.path.realpath(os.getcwd())
home = os.path.realpath(os.environ.get("HOME", root))
prefixes = [
    root,
    home,
    os.path.realpath(sys.base_prefix),
    "/usr/lib",
    "/System/Library",
    "/Library/Apple",
]
exact = {script, "/dev/null", "/dev/urandom", "/dev/random"}

def _allowed(value, write=False):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return True
    try:
        path = os.fspath(value)
    except TypeError:
        return True
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not path:
        return True
    real = os.path.realpath(os.path.abspath(path))
    if write:
        return real == root or real.startswith(root + os.sep) or real == home or real.startswith(home + os.sep)
    return real in exact or any(real == p or real.startswith(p + os.sep) for p in prefixes)

def _write_event(args):
    if not args:
        return False
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 else None
    if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
        return True
    if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        return True
    return False

def _hook(event, args):
    if event == "open":
        target = args[0] if args else None
        if not _allowed(target, write=_write_event(args)):
            raise PermissionError("sandbox path denied")
        return
    if event in ("os.listdir", "os.scandir", "os.stat", "os.chdir"):
        target = args[0] if args else None
        if not _allowed(target):
            raise PermissionError("sandbox path denied")
        return
    if event in ("os.remove", "os.rename", "os.mkdir", "os.rmdir"):
        for target in args[:2]:
            if not _allowed(target, write=True):
                raise PermissionError("sandbox path denied")
        return
    if event.startswith("subprocess.") or event in (
        "os.system", "os.exec", "os.posix_spawn", "os.fork", "socket.connect",
        "socket.bind", "socket.getaddrinfo", "ctypes.dlopen", "ctypes.dlsym",
    ):
        raise PermissionError("sandbox operation denied")
sys.addaudithook(_hook)
runpy.run_path(script, run_name="__main__")
"""


def wrap_solver_command(command: Sequence[str]) -> tuple[list[str], bool]:
    """Run a single-file Python solver under a Python audit-hook confinement."""
    tokens = list(command)
    if not tokens:
        return tokens, False
    interpreter = Path(tokens[0]).name.lower()
    if not interpreter.startswith("python"):
        return tokens, False
    index = 1
    while index < len(tokens) and tokens[index].startswith("-"):
        if tokens[index] in {"-m", "-c"}:
            return tokens, False
        index += 1
    if index >= len(tokens) or Path(tokens[index]).suffix != ".py":
        return tokens, False
    script = tokens[index]
    if not Path(script).is_file():
        return tokens, False
    return [sys.executable, "-I", "-B", "-c", _SOLVER_AUDIT_WRAPPER, script, *tokens[index + 1 :]], True


def sandbox_violation_in(stderr: bytes) -> bool:
    text = stderr.decode("utf-8", errors="replace")
    return "sandbox path denied" in text or "sandbox operation denied" in text


class TaskBindingDrift(RuntimeError):
    """Frozen task content or judge identity changed after planning."""


class VersionManifestDrift(RuntimeError):
    """Frozen version manifest changed after planning or between loads."""


class VersionBindingError(RuntimeError):
    """A cell refused to bind an unavailable or changed version snapshot."""


class SeedCommitmentError(RuntimeError):
    """Private seed material does not reproduce the frozen commitment."""


def load_execution_config(value: object) -> dict[str, Any]:
    """Load run configuration from a mapping, JSON/TOML file path or None."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    path = Path(str(value))
    if not path.is_file():
        raise ValueError(f"execution config not found: {path}")
    document = load_document(path)
    return dict(document)


def _command_tokens(value: object, name: str) -> list[str]:
    if isinstance(value, str):
        tokens = shlex.split(value)
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        tokens = list(value)
    else:
        raise ValueError(f"{name} must be a string or string list")
    if not tokens:
        raise ValueError(f"{name} cannot be empty")
    return tokens


_DEVELOPMENT_FIXTURE_RELATIVE_PATH = Path(
    "tests/fixtures/evolution/evolution_fixture_agent.py"
)


def resolve_development_fixture_script() -> Path:
    """Return the repository-only development fixture script or fail closed.

    The location is fixed relative to this source checkout, never the user's
    current working directory, the plan repository binding or an installed
    wheel layout. Installed wheels do not carry the test fixture and therefore
    reject fixture mode.

    Returns:
        Absolute path to the test-only fixture agent script.

    Raises:
        ValueError: If the fixed development checkout fixture file is absent or
            replaced by a symlink.
    """
    module_path = Path(__file__).resolve()
    repo_root = module_path.parents[3]
    script = repo_root / _DEVELOPMENT_FIXTURE_RELATIVE_PATH
    source_layout = (
        module_path.parents[1].name == "mindie_bench"
        and module_path.parents[2].name == "src"
    )
    if not source_layout or script.is_symlink() or not script.is_file():
        raise ValueError(
            "development fixture agent is unavailable; --fixture-agent requires a "
            "mindie-bench source checkout containing "
            f"{_DEVELOPMENT_FIXTURE_RELATIVE_PATH.as_posix()}"
        )
    return script.resolve()


def _merge_bool_flag(
    name: str,
    *,
    cli_true: bool,
    runtime_cfg: Mapping[str, Any],
    plan_exec: Mapping[str, Any],
) -> bool:
    values: list[tuple[str, bool]] = []
    if cli_true:
        values.append(("cli", True))
    if name in runtime_cfg:
        value = runtime_cfg[name]
        if type(value) is not bool:
            raise ValueError(f"{name} must be boolean")
        values.append(("config", value))
    if name in plan_exec:
        value = plan_exec[name]
        if type(value) is not bool:
            raise ValueError(f"plan {name} must be boolean")
        values.append(("plan", value))
    if len({value for _, value in values}) > 1:
        raise ValueError(f"{name} differs from the frozen plan execution binding")
    return next((value for _, value in values if value), False)


def _native_solver_binding(
    plan_exec: Mapping[str, Any],
    resolved_command: Sequence[str],
    *,
    base: Path,
    plan_repo: Path,
    protected_roots: Sequence[Path],
) -> tuple[str, str]:
    spec = inspect_native_solver(
        resolved_command,
        base=base,
        repo=plan_repo,
        protected_roots=protected_roots,
    )
    if "solver_sha256" in plan_exec:
        planned_digest = plan_exec["solver_sha256"]
        if not is_digest(planned_digest) or planned_digest != spec.solver_sha256:
            raise ValueError("solver digest differs from the frozen plan execution binding")
    runtime_info = inspect_python_runtime(
        spec.interpreter,
        repo=plan_repo,
        protected_roots=protected_roots,
    )
    return spec.solver_sha256, str(runtime_info.interpreter)


def _plan_protected_roots(plan: Mapping[str, Any]) -> tuple[Path, ...]:
    """Return existing private task roots that sandbox grants must never expose."""
    roots: list[Path] = []
    task_locations = (plan.get("runtime") or {}).get("task_locations") or {}
    if isinstance(task_locations, Mapping):
        for locator in task_locations.values():
            if not isinstance(locator, Mapping):
                continue
            raw = locator.get("root")
            if isinstance(raw, str) and raw:
                path = Path(raw)
                if path.exists():
                    roots.append(path.resolve())
    return tuple(dict.fromkeys(roots))


def resolve_execution(
    plan: Mapping[str, Any],
    run_config: Mapping[str, Any],
    *,
    cli_command: object = None,
    cli_fixture: bool | None = None,
    cli_judge_python: str | None = None,
    cli_native_isolation: bool = False,
    ledger_path: Path | None = None,
    invocation_base: Path | None = None,
) -> dict[str, Any]:
    """Merge frozen plan execution declarations with runtime host binding."""
    plan_exec_raw = plan.get("execution")
    plan_exec: Mapping[str, Any] = (
        dict(plan_exec_raw) if isinstance(plan_exec_raw, Mapping) else {}
    )
    runtime_cfg: dict[str, Any] = dict(run_config)
    if "agent_command" in runtime_cfg and "solver_command" not in runtime_cfg:
        runtime_cfg["solver_command"] = runtime_cfg["agent_command"]
    candidates: list[tuple[str, object]] = []
    if cli_command is not None:
        candidates.append(("cli", cli_command))
    if runtime_cfg.get("solver_command") is not None:
        candidates.append(("config", runtime_cfg["solver_command"]))
    if plan_exec.get("solver_command") is not None:
        candidates.append(("plan", plan_exec["solver_command"]))
    command_lists = [
        (source, _command_tokens(value, "solver_command"))
        for source, value in candidates
    ]
    if len({tuple(tokens) for _, tokens in command_lists}) > 1:
        raise ValueError("runtime solver_command differs from the frozen plan execution binding")
    fixture = _merge_bool_flag(
        "fixture_agent",
        cli_true=bool(cli_fixture),
        runtime_cfg=runtime_cfg,
        plan_exec=plan_exec,
    )
    native_isolation = _merge_bool_flag(
        "native_isolation",
        cli_true=cli_native_isolation,
        runtime_cfg=runtime_cfg,
        plan_exec=plan_exec,
    )
    command = command_lists[0][1] if command_lists else None
    if fixture and command is not None:
        raise ValueError("choose either an explicit solver_command or fixture_agent, not both")
    if fixture and native_isolation:
        raise ValueError(
            "native_isolation is only supported for an external single-file Python solver, not fixture_agent"
        )
    if fixture:
        fixture_script = resolve_development_fixture_script()
        command = [sys.executable, "-B", str(fixture_script)]
    if command is None:
        raise ValueError(
            "evolution-run requires --solver-command/--fixture-agent or frozen execution config"
        )
    base = (invocation_base or Path.cwd()).resolve()
    plan_repo = Path(plan["runtime"]["repo"])
    protected_roots = _plan_protected_roots(plan)
    if native_isolation:
        inspect_native_solver(
            command,
            base=base,
            repo=plan_repo,
            protected_roots=protected_roots,
        )
    resolved_command = resolve_command_paths(command, base=base, repo=plan_repo)
    solver_sha256: str | None = None
    native_interpreter: str | None = None
    if native_isolation:
        solver_sha256, native_interpreter = _native_solver_binding(
            plan_exec,
            resolved_command,
            base=base,
            plan_repo=plan_repo,
            protected_roots=protected_roots,
        )
    else:
        solver_sha256 = best_effort_solver_digest(resolved_command)
    judge_python_candidates = [
        value
        for value in (
            cli_judge_python,
            runtime_cfg.get("judge_python"),
            plan_exec.get("judge_python"),
        )
        if value is not None
    ]
    if len(set(str(item) for item in judge_python_candidates)) > 1:
        raise ValueError("judge_python differs from the frozen plan execution binding")
    judge_python = str(judge_python_candidates[0]) if judge_python_candidates else sys.executable
    seed_secret = runtime_cfg.get("seed_secret")
    if seed_secret is not None:
        if not isinstance(seed_secret, str):
            raise ValueError("seed_secret must be a string")
        master = hashlib.sha256(seed_secret.encode("utf-8")).hexdigest()
        if master != plan["runtime"].get("seed_master"):
            raise SeedCommitmentError(
                "seed_secret does not match the frozen plan seed commitments"
            )
    version_manifests = runtime_cfg.get("version_manifests")
    if version_manifests is None:
        version_manifests = {}
    if not isinstance(version_manifests, Mapping):
        raise ValueError("version_manifests must be an object mapping role to manifest or path")
    native_updates = runtime_cfg.get("native_updates") or {}
    if not isinstance(native_updates, Mapping):
        raise ValueError("native_updates must be an object keyed by update_id or cell_id")
    effective_ledger = ledger_path
    if effective_ledger is None:
        raw = runtime_cfg.get("exposure_ledger") or runtime_cfg.get("exposure_ledger_path")
        if raw is not None:
            effective_ledger = Path(raw)
    if effective_ledger is None and plan["runtime"].get("exposure_ledger_path"):
        effective_ledger = Path(plan["runtime"]["exposure_ledger_path"])
    if effective_ledger is not None and not effective_ledger.is_absolute():
        effective_ledger = (base / effective_ledger).resolve()
    label = runtime_cfg.get("provenance_label") or plan_exec.get("provenance_label")
    required_native = plan_exec.get("native_requirements")
    if required_native is None:
        required_native = runtime_cfg.get("native_requirements") or {}
    if not isinstance(required_native, Mapping):
        raise ValueError("native_requirements must be an object")
    return {
        "solver_command": resolved_command,
        "fixture_agent": fixture,
        "native_isolation": native_isolation,
        "solver_sha256": solver_sha256,
        "native_interpreter": native_interpreter,
        "judge_python": judge_python,
        "seed_secret": seed_secret,
        "version_manifests": dict(version_manifests),
        "native_updates": dict(native_updates),
        "exposure_ledger_path": effective_ledger,
        "provenance_label": str(label) if label is not None else None,
        "native_requirements": dict(required_native),
        "mode": "development_cpu_fixture" if fixture else "external_solver",
    }


def resolve_command_paths(
    command: Sequence[str],
    *,
    base: Path,
    repo: Path,
    extra_roots: Sequence[Path] = (),
) -> list[str]:
    """Resolve relative script/path tokens before changing subprocess cwd."""
    resolved: list[str] = []
    skip_next = False
    for index, token in enumerate(command):
        if skip_next:
            resolved.append(token)
            skip_next = False
            continue
        candidate: Path | None = None
        if index == 0 and token in {"python", "python3"}:
            found = shutil.which(token)
            resolved.append(str(Path(found).resolve()) if found else sys.executable)
            continue
        if token.startswith("-"):
            resolved.append(token)
            # Interpreter option payloads such as ``python -c CODE`` or
            # ``sh -c SCRIPT`` are source text, never filesystem paths.
            if token in {"-c", "-m"}:
                skip_next = True
            continue
        raw = Path(token)
        if raw.is_absolute():
            resolved.append(str(raw))
            continue
        for root in (Path.cwd(), base, repo, *extra_roots):
            possible = (root / raw).resolve()
            if possible.exists():
                candidate = possible
                break
        if candidate is None and any(sep in token for sep in ("/", "\\")):
            possible = (base / raw).resolve()
            if possible.exists():
                candidate = possible
        resolved.append(str(candidate) if candidate is not None else token)
    return resolved


def _public_hashes(public_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for entry in sorted(public_dir.iterdir(), key=lambda item: item.name):
        if entry.name.startswith("."):
            continue
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise TaskBindingDrift(f"public fixture cannot contain symlinks: {entry.name}")
        if not stat.S_ISREG(info.st_mode):
            continue
        if info.st_size > 1 << 20:
            raise TaskBindingDrift(f"public fixture exceeds 1 MiB: {entry.name}")
        hashes[entry.name] = sha256_bytes(entry.read_bytes())
    if not hashes:
        raise TaskBindingDrift("task public fixture is empty")
    return hashes


def _logical_command(command: Sequence[str], root: Path, repo: Path, base: Path) -> list[str]:
    logical: list[str] = []
    for token in command:
        path = Path(token)
        if path.is_absolute():
            resolved = path.resolve()
            replaced = None
            for prefix, marker in (
                (root.resolve(), "<task>"),
                (repo.resolve(), "<repo>"),
                (base.resolve(), "<config>"),
            ):
                if resolved.is_relative_to(prefix):
                    replaced = marker + "/" + resolved.relative_to(prefix).as_posix()
                    break
            logical.append(replaced or token)
        else:
            logical.append(token)
    return logical


def verify_task_runtime(
    plan: Mapping[str, Any], *, repo: Path
) -> dict[str, dict[str, Any]]:
    """Re-verify frozen task files and judge identities before any dispatch."""
    runtime_plan = plan.get("runtime") or {}
    locations = runtime_plan.get("task_locations") or {}
    base_dir = Path(runtime_plan.get("base_dir") or repo)
    verified: dict[str, dict[str, Any]] = {}
    for task_id, binding in sorted(plan["tasks"].items()):
        locator = locations.get(task_id)
        if not isinstance(locator, Mapping):
            raise TaskBindingDrift(f"plan has no runtime locator for task {task_id}")
        root = Path(str(locator.get("root", "")))
        if not root.is_dir():
            fallback = None
            if binding.get("kind") == "cpu_engineering" and binding.get("judge_task"):
                fallback = repo / "benchmarks/engineering" / str(binding["judge_task"])
            elif (repo / "benchmarks/engineering/field" / task_id).is_dir():
                fallback = repo / "benchmarks/engineering/field" / task_id
            if fallback is not None and fallback.is_dir():
                root = fallback.resolve()
            else:
                raise TaskBindingDrift(f"task directory for {task_id} is missing")
        root = root.resolve()
        public_dir = root / "public" if (root / "public").is_dir() else root
        hashes = _public_hashes(public_dir)
        public_digest = canonical_digest(hashes)
        if public_digest != binding["public_digest"]:
            raise TaskBindingDrift(f"task {task_id} public files changed after planning")
        instruction_path = public_dir / "instruction.md"
        instruction = (
            instruction_path.read_text(encoding="utf-8") if instruction_path.is_file() else ""
        )
        if sha256_bytes(instruction.strip().encode("utf-8")) != binding["instructions_sha256"]:
            raise TaskBindingDrift(f"task {task_id} instruction changed after planning")
        judge_kind = binding["kind"]
        judge_command: list[str] = []
        if judge_kind == "cpu_engineering":
            task_judge = root / "judge.py"
            if not task_judge.is_file() or sha256_bytes(task_judge.read_bytes()) != binding["oracle_digest"]:
                raise TaskBindingDrift(f"task {task_id} judge changed after planning")
            cpu_judge = repo / "tasks/cpu_challenges/judge.py"
            if not cpu_judge.is_file() or sha256_bytes(cpu_judge.read_bytes()) != binding["judge_digest"]:
                raise TaskBindingDrift(f"CPU judge changed after planning for {task_id}")
            expected_root = (repo / "benchmarks/engineering" / str(binding.get("judge_task") or "")).resolve()
            if root != expected_root:
                raise TaskBindingDrift(f"task {task_id} locator does not match its frozen judge path")
        else:
            raw_command = locator.get("judge_command")
            if not isinstance(raw_command, list) or not all(
                isinstance(item, str) for item in raw_command
            ):
                raise TaskBindingDrift(f"task {task_id} has no runtime judge command")
            judge_command = resolve_command_paths(
                list(raw_command), base=base_dir, repo=repo, extra_roots=(root,)
            )
            logical = _logical_command(judge_command, root, repo, base_dir)
            if logical != binding.get("judge_command_spec"):
                raise TaskBindingDrift(f"task {task_id} judge command changed after planning")
            task_judge = root / "judge.py"
            if task_judge.is_file():
                if sha256_bytes(task_judge.read_bytes()) != binding["oracle_digest"]:
                    raise TaskBindingDrift(f"task {task_id} judge changed after planning")
        verified[task_id] = {
            "root": root,
            "public_dir": public_dir,
            "public_files": hashes,
            "instruction": instruction,
            "judge_kind": judge_kind,
            "judge_command": judge_command,
            "judge_task": binding.get("judge_task"),
        }
    return verified


def _manifest_defaults(planned: Mapping[str, Any]) -> dict[str, Any]:
    defaults = {
        key: planned.get(key, {})
        for key in ("model", "harness", "skills", "tools", "permissions", "learning_strategy")
    }
    defaults["host"] = planned.get("host", "local")
    return defaults


def _load_manifest_source(
    role: str,
    raw: object,
    *,
    planned: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    if isinstance(raw, Mapping):
        document = dict(raw)
    elif isinstance(raw, str):
        path = Path(raw)
        if not path.is_file():
            raise VersionManifestDrift(f"version {role} manifest file is missing: {path}")
        document = load_document(path)
    else:
        raise VersionManifestDrift(f"invalid runtime manifest source for version {role}")
    normalized = normalize_manifest(
        document,
        version_id=str(planned.get("version_id") or role),
        parent=planned.get("parent_version_id"),
        defaults=_manifest_defaults(planned.get("manifest") or {}),
    )
    return normalized, manifest_digest(normalized)


def verify_versions_pre_dispatch(
    plan: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Verify frozen manifests before any session and freeze runtime references."""
    runtime_plan = plan.get("runtime") or {}
    runtime_sources = runtime_plan.get("version_sources") or {}
    execution_manifests = execution.get("version_manifests") or {}
    result: dict[str, dict[str, Any]] = {}
    for role, record in sorted(plan["versions"].items()):
        if record.get("generated"):
            source_value = execution_manifests.get(role)
            source_path = None
            if isinstance(source_value, str):
                source_path = source_value
            elif isinstance(source_value, Mapping):
                source_path = None
            if source_value is None and runtime_sources.get(role) is not None:
                source_path = str(runtime_sources[role])
            result[role] = {
                "generated": True,
                "version_spec": record,
                "source_path": source_path,
                "source_override": source_value if isinstance(source_value, Mapping) else None,
            }
            continue
        planned_digest = record["manifest_digest"]
        planned_manifest = record["manifest"]
        source_candidates: list[tuple[str, object]] = []
        if role in execution_manifests:
            source_candidates.append(("execution", execution_manifests[role]))
        if runtime_sources.get(role) is not None:
            source_candidates.append(("plan_source", runtime_sources[role]))
        if not source_candidates:
            result[role] = {
                "generated": False,
                "manifest": planned_manifest,
                "manifest_digest": planned_digest,
                "version_id": record["version_id"],
                "source_path": None,
            }
            continue
        actual: tuple[dict[str, Any], str, str | None] | None = None
        for source_name, raw in source_candidates:
            if isinstance(raw, Mapping):
                normalized, digest = _load_manifest_source(role, raw, planned=record)
                path = None
            else:
                path = resolve_command_paths([str(raw)], base=Path.cwd(), repo=Path(runtime_plan.get("repo") or "."))[0]
                normalized, digest = _load_manifest_source(role, path, planned=record)
            if digest != planned_digest:
                raise VersionManifestDrift(
                    f"version {role} manifest drift at {source_name}: "
                    f"planned {planned_digest}, loaded {digest}"
                )
            actual = (normalized, digest, path)
            break
        if actual is None:
            raise VersionManifestDrift(f"version {role} manifest source could not be loaded")
        result[role] = {
            "generated": False,
            "manifest": actual[0],
            "manifest_digest": actual[1],
            "version_id": record["version_id"],
            "source_path": actual[2],
        }
    return result


def reload_frozen_version(
    role: str,
    runtime_versions: Mapping[str, Mapping[str, Any]],
    plan: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-read a frozen manifest source at cell binding/load time."""
    record = runtime_versions[role]
    if record.get("generated"):
        return dict(record)
    runtime_sources = (plan.get("runtime") or {}).get("version_sources") or {}
    execution_manifests = execution.get("version_manifests") or {}
    candidates: list[object] = []
    if role in execution_manifests:
        candidates.append(execution_manifests[role])
    if runtime_sources.get(role) is not None:
        candidates.append(runtime_sources[role])
    planned = plan["versions"][role]
    for raw in candidates:
        if isinstance(raw, Mapping):
            normalized, digest = _load_manifest_source(role, raw, planned=planned)
        else:
            path = resolve_command_paths(
                [str(raw)], base=Path.cwd(), repo=Path((plan.get("runtime") or {}).get("repo") or ".")
            )[0]
            normalized, digest = _load_manifest_source(role, path, planned=planned)
        if digest != planned["manifest_digest"]:
            raise VersionManifestDrift(
                f"version {role} manifest changed at load time: {digest}"
            )
        return {**record, "manifest": normalized, "manifest_digest": digest}
    return dict(record)


def verify_snapshot_reference(
    snapshot_dir: Path,
    *,
    expected_manifest_digest: str,
    expected_version_id: str | None = None,
) -> dict[str, Any]:
    """Independently reload one generated snapshot and verify its manifest."""
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise VersionBindingError(f"version snapshot manifest is missing: {snapshot_dir}")
    manifest = load_document(manifest_path)
    digest = manifest_digest(manifest)
    if digest != expected_manifest_digest:
        raise VersionBindingError(
            f"version snapshot digest drift: expected {expected_manifest_digest}, got {digest}"
        )
    if expected_version_id is not None and manifest.get("version_id") != expected_version_id:
        raise VersionBindingError("version snapshot version_id differs from update receipt")
    knowledge = read_knowledge_snapshot(snapshot_dir)
    if knowledge["knowledge_digest"] != manifest.get("knowledge_digest"):
        raise VersionBindingError("version snapshot knowledge digest differs from manifest")
    if knowledge["index_digest"] != manifest.get("index_digest"):
        raise VersionBindingError("version snapshot index digest differs from manifest")
    return {"manifest": manifest, "manifest_digest": digest, "entries": knowledge["entries"]}


def seed_bytes_for(plan: Mapping[str, Any], cell: Mapping[str, Any]) -> bytes:
    """Reconstruct one private seed and verify its frozen commitment."""
    master = str((plan.get("runtime") or {}).get("seed_master") or "")
    if not master:
        raise SeedCommitmentError("plan runtime has no seed master")
    seed = hashlib.sha256(f"{master}:{cell['input_slot']}".encode("utf-8")).digest()
    if hashlib.sha256(seed).hexdigest() != cell["seed_commitment"]:
        raise SeedCommitmentError(f"seed commitment mismatch for cell {cell['cell_id']}")
    return seed


def stage_workspace(
    task_runtime: Mapping[str, Any],
    workspace: Path,
    *,
    expected_public_digest: str,
) -> dict[str, str]:
    """Copy only the current public task into a fresh private workspace."""
    workspace.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.chmod(workspace, 0o700)
    public_dir: Path = task_runtime["public_dir"]
    hashes = _public_hashes(public_dir)
    if canonical_digest(hashes) != expected_public_digest:
        raise TaskBindingDrift("public task material changed before staging")
    for name in sorted(hashes):
        raw = (public_dir / name).read_bytes()
        if sha256_bytes(raw) != hashes[name]:
            raise TaskBindingDrift("public task file changed during staging")
        destination = workspace / name
        with destination.open("xb") as stream:
            stream.write(raw)
        destination.chmod(0o600 if name == "solution.py" else 0o400)
    return hashes


def submit_workspace(
    workspace: Path,
    *,
    public_hashes: Mapping[str, str],
    artifact_path: Path,
) -> dict[str, Any]:
    """Validate read-only fixtures and seal the single submitted solution file."""
    if workspace.is_symlink() or not workspace.is_dir():
        return {"status": "failed", "reason": "workspace_replaced", "artifact_digest": None}
    modified = []
    for name, expected in sorted(public_hashes.items()):
        if name == "solution.py":
            continue
        cell_path = workspace / name
        try:
            info = cell_path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size > 1 << 20:
                modified.append(name)
                continue
            if sha256_bytes(cell_path.read_bytes()) != expected:
                modified.append(name)
        except OSError:
            modified.append(name)
    if modified:
        return {
            "status": "failed",
            "reason": "public_file_modified:" + ",".join(modified),
            "artifact_digest": None,
            "isolation_issue": "public_file_modified",
        }
    solution = workspace / "solution.py"
    try:
        info = solution.lstat()
    except OSError:
        return {"status": "no_delivery", "reason": "missing_solution", "artifact_digest": None}
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_size > 128 * 1024:
        return {"status": "failed", "reason": "invalid_solution_file", "artifact_digest": None}
    raw = solution.read_bytes()
    if not raw:
        return {"status": "no_delivery", "reason": "empty_solution", "artifact_digest": None}
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("xb") as stream:
        stream.write(raw)
    artifact_path.chmod(0o600)
    return {
        "status": "delivered",
        "reason": None,
        "artifact_digest": sha256_bytes(raw),
        "artifact_bytes": raw,
    }


def clean_environment(*, home: Path, executable_dir: Path | None = None) -> dict[str, str]:
    """Build a credential-free environment for candidate and judge processes."""
    path_parts = []
    if executable_dir is not None:
        path_parts.append(str(executable_dir))
    path_parts.extend(["/usr/local/bin", "/usr/bin", "/bin"])
    return {
        "PATH": ":".join(dict.fromkeys(path_parts)),
        "HOME": str(home),
        "TMPDIR": str(home),
        "TEMP": str(home),
        "TMP": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def run_process_bounded(
    command: Sequence[str],
    *,
    cwd: Path,
    stdin_bytes: bytes,
    timeout_sec: float,
    stdout_path: Path,
    stderr_path: Path,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Run a subprocess with file-backed bounded I/O and process-group timeout."""
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        stdin_path = stdout_path.with_name(stdout_path.name + ".stdin")
        with stdin_path.open("xb") as stdin_file:
            stdin_file.write(stdin_bytes)
        with stdin_path.open("rb") as stdin_stream:
            kwargs: dict[str, Any] = {}
            if os.name == "posix":
                kwargs["start_new_session"] = True
            else:  # pragma: no cover - Windows fallback
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            started = time.monotonic()
            process = subprocess.Popen(  # noqa: S603  # nosec B603 - argv list, no shell
                list(command),
                cwd=cwd,
                env=dict(env),
                stdin=stdin_stream,
                stdout=stdout,
                stderr=stderr,
                **kwargs,
            )
            timed_out = False
            try:
                returncode = process.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                if os.name == "posix":
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    except OSError:
                        process.kill()
                else:  # pragma: no cover
                    process.kill()
                returncode = process.wait(timeout=5)
            elapsed = time.monotonic() - started
    def read_bounded(path: Path, limit: int = 2 * 1024 * 1024) -> bytes:
        with path.open("rb") as stream:
            return stream.read(limit)

    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "stdout_bytes": read_bounded(stdout_path),
        "stderr_bytes": read_bounded(stderr_path),
    }


def _last_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    if "\n" in stripped:
        for line in reversed(stripped.splitlines()):
            if line.strip().startswith("{"):
                candidates.append(line.strip())
                break
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_solver_response(
    stdout_bytes: bytes,
    *,
    returncode: int,
    timed_out: bool,
    has_solution: bool,
) -> dict[str, Any]:
    """Parse the public session response without inventing verdicts."""
    text = stdout_bytes.decode("utf-8", errors="replace")
    value = _last_json_object(text)
    if timed_out:
        return {
            "status": "timed_out",
            "final_answer": value.get("final_answer") if value else None,
            "native_completed": False,
            "native_update": value.get("native_update") if value else None,
            "usage": value.get("usage") if value and isinstance(value.get("usage"), Mapping) else {},
            "valid": value is not None,
        }
    if value is None:
        if returncode != 0:
            return {
                "status": "failed",
                "final_answer": None,
                "native_completed": False,
                "native_update": None,
                "usage": {},
                "valid": False,
            }
        return {
            "status": "delivered" if has_solution else "no_delivery",
            "final_answer": None,
            "native_completed": returncode == 0,
            "native_update": None,
            "usage": {},
            "valid": True,
        }
    status = value.get("status")
    if status not in {"delivered", "no_delivery", "timed_out", "failed"}:
        status = "delivered" if has_solution else "failed"
    final_answer = value.get("final_answer")
    if not isinstance(final_answer, str):
        final_answer = None
    native_completed = value.get("native_completed")
    if type(native_completed) is not bool:
        native_completed = returncode == 0 and status == "delivered"
    return {
        "status": status,
        "final_answer": final_answer,
        "native_completed": native_completed,
        "native_update": value.get("native_update") if isinstance(value.get("native_update"), Mapping) else None,
        "usage": value.get("usage") if isinstance(value.get("usage"), Mapping) else {},
        "valid": True,
    }


def _sanitize_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", value)
    cleaned = cleaned.lstrip("-.")
    return (cleaned or "benchmark")[:128]


def _task_split(plan: Mapping[str, Any], task_id: str) -> str:
    purposes = {
        str(cell.get("purpose"))
        for cell in plan["cells"]
        if cell["task_id"] == task_id
    }
    if purposes & {"learn_seed", "rsi_d1", "rsi_d2"}:
        return "train"
    if purposes & {"rsi_eval", "retention", "growth"}:
        return "holdout"
    return "validation"


def build_exchange_manifest(
    plan: Mapping[str, Any], runtime_tasks: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Build and self-validate the Agent-compatible offline exchange manifest."""
    dataset_digest = canonical_digest(
        {
            "plan_id": plan["plan_id"],
            "tasks": sorted(
                (task_id, binding["public_digest"])
                for task_id, binding in plan["tasks"].items()
            ),
        }
    )
    evaluator_digest = canonical_digest(
        {
            "protocol": "mindie-bench-cpu-evaluator/1",
            "tasks": sorted(
                (
                    task_id,
                    binding["oracle_digest"],
                    binding["judge_digest"],
                )
                for task_id, binding in plan["tasks"].items()
            ),
        }
    )
    spec = BenchmarkSpec(
        benchmark_id=_sanitize_id(str(plan["plan_id"])),
        revision=f"{plan['schema_version']}@{plan['plan_sha256'][:32]}",
        dataset_digest=dataset_digest,
        evaluator_digest=evaluator_digest,
    )
    assignments: list[CaseAssignment] = []
    cases: dict[str, CaseSpec] = {}
    for task_id in sorted(plan["tasks"]):
        binding = plan["tasks"][task_id]
        runtime = runtime_tasks[task_id]
        scenario = _sanitize_id(str(binding.get("domain") or "cpu-replay"))
        source_digest = canonical_digest(
            {
                "task_id": task_id,
                "task_digest": binding["task_digest"],
                "public_digest": binding["public_digest"],
                "oracle_digest": binding["oracle_digest"],
            }
        )
        metrics = tuple(
            (str(row[0]), str(row[1])) for row in binding.get("required_metrics") or [["reward", "ratio"]]
        )
        case = CaseSpec(
            task_id=task_id,
            dataset_digest=dataset_digest,
            source_digest=source_digest,
            scenario=scenario,
            instructions=str(runtime["instruction"]).strip(),
            required_metrics=metrics,
        )
        case.validate()
        cases[task_id] = case
        group_id = "g-" + canonical_digest(str(binding.get("source_group") or task_id))[:20]
        assignments.append(
            CaseAssignment(
                case=case,
                group_id=group_id,
                split=_task_split(plan, task_id),  # type: ignore[arg-type]
                critical=bool(binding.get("critical", False)),
            )
        )
    ordered = tuple(assignments)
    document = manifest_document(spec, ordered)
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    validate_exchange_manifest(spec, raw)
    return {
        "spec": spec,
        "assignments": ordered,
        "cases": cases,
        "document": document,
    }


def runtime_environment_digest(
    plan: Mapping[str, Any],
    task_binding: Mapping[str, Any],
    execution: Mapping[str, Any] | None = None,
) -> str:
    execution_binding = {
        key: (execution or {}).get(key)
        for key in (
            "fixture_agent",
            "native_isolation",
            "solver_sha256",
            "native_interpreter",
            "judge_python",
            "provenance_label",
            "solver_command",
        )
    }
    return canonical_digest(
        {
            "plan_sha256": plan["plan_sha256"],
            "task_digest": task_binding["task_digest"],
            "judge_digest": task_binding["judge_digest"],
            "host": plan.get("host"),
            "evidence_kind": plan.get("evidence_kind"),
            "execution": execution_binding,
        }
    )


def persist_exchange_artifacts(
    *,
    output: Path,
    plan: Mapping[str, Any],
    exchange: Mapping[str, Any],
    cell_id: str,
    task_id: str,
    submission_status: str,
    artifact_digest: str | None,
    terminal_status: str | None,
    reward: float | None,
    native_metrics: Mapping[str, Any],
    judge_cost: Mapping[str, float | int] | None,
    evidence_sha256: str,
    version_digest: str,
    execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and validate submission/report documents for one attempted cell."""
    case: CaseSpec = exchange["cases"][task_id]
    spec: BenchmarkSpec = exchange["spec"]
    task_binding = plan["tasks"][task_id]
    adapter_status = {
        "delivered": "delivered",
        "no_delivery": "no_delivery",
        "timed_out": "timed_out",
        "failed": "failed",
    }.get(submission_status, "failed")
    if adapter_status == "delivered" and artifact_digest is None:
        adapter_status = "failed"
    submission = Submission(
        observation_id=canonical_digest(
            {"plan_sha256": plan["plan_sha256"], "cell_id": cell_id, "attempt_id": 1}
        ),
        attempt_id=1,
        version_id=version_digest,
        environment_digest=runtime_environment_digest(
            plan, task_binding, execution=execution
        ),
        case_digest=case_digest(case),
        source_digest=case.source_digest,
        status=adapter_status,  # type: ignore[arg-type]
        artifact_digest=artifact_digest if adapter_status == "delivered" else None,
    )
    submission_digest(case, submission)
    cost_wall = float((judge_cost or {}).get("wall_seconds", 0.0))
    cost_tokens = int((judge_cost or {}).get("tokens", 0) or 0)
    cost = ResourceUsage(cost_wall, 0.0, max(0, cost_tokens))
    if adapter_status == "delivered" and terminal_status in {"completed_pass", "completed_fail"}:
        verdict_status = "passed" if terminal_status == "completed_pass" else "failed"
        values: list[tuple[str, str, float | int]] = []
        complete = True
        for name, unit in case.required_metrics:
            if name == "reward" and reward is not None:
                values.append((name, unit, int(reward) if reward in (0.0, 1.0) else float(reward)))
            elif isinstance(native_metrics.get(name), (int, float)) and not isinstance(
                native_metrics.get(name), bool
            ):
                values.append((name, unit, native_metrics[name]))
            elif verdict_status == "failed":
                continue
            else:
                complete = False
        if verdict_status == "passed" and not complete:
            verdict_status = "evaluator_error"
            values = []
        verdict = CaseVerdict(
            submission_digest=submission_digest(case, submission),
            status=verdict_status,  # type: ignore[arg-type]
            metrics=tuple(values),
            evaluation_cost=cost,
            evidence_digest=evidence_sha256,
        )
    elif adapter_status == "delivered":
        verdict = CaseVerdict(
            submission_digest=submission_digest(case, submission),
            status="evaluator_error",
            metrics=(),
            evaluation_cost=cost,
            evidence_digest=evidence_sha256,
        )
    elif adapter_status == "no_delivery" and terminal_status == "completed_fail":
        verdict = CaseVerdict(
            submission_digest=submission_digest(case, submission),
            status="failed",
            metrics=(),
            evaluation_cost=cost,
            evidence_digest=evidence_sha256,
        )
    else:
        verdict = CaseVerdict(
            submission_digest=submission_digest(case, submission),
            status="evaluator_error",
            metrics=(),
            evaluation_cost=cost,
            evidence_digest=evidence_sha256,
        )
    submission_data = {
        "observation_id": submission.observation_id,
        "attempt_id": submission.attempt_id,
        "version_id": submission.version_id,
        "environment_digest": submission.environment_digest,
        "case_digest": submission.case_digest,
        "source_digest": submission.source_digest,
        "status": submission.status,
        "artifact_digest": submission.artifact_digest,
    }
    verdict_data = verdict_document(spec, case, submission, verdict)
    submission_path = output / "exchange" / "submissions" / f"{cell_id}.json"
    report_path = output / "exchange" / "reports" / f"{cell_id}.json"
    write_exchange_json(submission_path, submission_data)
    write_exchange_json(report_path, verdict_data)
    report_bytes = json.dumps(verdict_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    validate_exchange_report(spec, case, submission, report_bytes)
    return {
        "submission_digest": submission_digest(case, submission),
        "verdict_status": verdict.status,
        "exchange_submission": str(submission_path),
        "exchange_report": str(report_path),
    }


def judge_plan_cell(
    *,
    plan: Mapping[str, Any],
    cell: Mapping[str, Any],
    task_runtime: Mapping[str, Any],
    artifact_bytes: bytes | None,
    artifact_digest: str | None,
    seed_bytes: bytes,
    cell_dir: Path,
    judge_python: str,
    timeout_sec: float,
    repo: Path,
    base_dir: Path,
) -> dict[str, Any]:
    """Run the pinned independent judge on the sealed artifact."""
    task_id = cell["task_id"]
    binding = plan["tasks"][task_id]
    judge_workspace = cell_dir / "judge_workspace"
    judge_workspace.mkdir(parents=True, exist_ok=False, mode=0o700)
    seed_file = cell_dir / "seed.bin"
    with seed_file.open("xb") as stream:
        stream.write(seed_bytes)
    seed_file.chmod(0o600)
    if artifact_bytes is not None:
        solution = judge_workspace / "solution.py"
        with solution.open("xb") as stream:
            stream.write(artifact_bytes)
        solution.chmod(0o600)
    env = clean_environment(
        home=cell_dir / "judge_home",
        executable_dir=Path(judge_python).resolve().parent
        if Path(judge_python).is_absolute()
        else None,
    )
    (cell_dir / "judge_home").mkdir(exist_ok=True, mode=0o700)
    if task_runtime["judge_kind"] == "cpu_engineering":
        judge_script = repo / "tasks/cpu_challenges/judge.py"
        if sha256_bytes(judge_script.read_bytes()) != binding["judge_digest"]:
            raise TaskBindingDrift("CPU judge changed before evaluation")
        report_path = cell_dir / "judge_report.json"
        command = [
            judge_python,
            "-I",
            "-B",
            str(judge_script),
            "--task",
            str(binding["judge_task"]),
            "--workspace",
            str(judge_workspace),
            "--seed-file",
            str(seed_file),
            "--report",
            str(report_path),
            "--oracle-sha256",
            binding["oracle_digest"],
        ]
        result = run_process_bounded(
            command,
            cwd=cell_dir,
            stdin_bytes=b"",
            timeout_sec=max(30.0, timeout_sec + 15.0),
            stdout_path=cell_dir / "judge.stdout",
            stderr_path=cell_dir / "judge.stderr",
            env=env,
        )
        report: dict[str, Any] | None = None
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                report = None
        raw_report = report_path.read_bytes() if report_path.is_file() else b""
        judged = _validate_cpu_judge_report(
            report=report,
            raw_report=raw_report,
            result=result,
            binding=binding,
            artifact_digest=artifact_digest,
            seed_bytes=seed_bytes,
        )
        if (
            judged["terminal_status"] == "infra_failed"
            and b"sandbox_apply" in result["stderr_bytes"]
            and artifact_bytes is not None
        ):
            return _fallback_engineering_judge(
                root=Path(task_runtime["root"]),
                task_runtime=task_runtime,
                binding=binding,
                seed_bytes=seed_bytes,
                artifact_bytes=artifact_bytes,
                artifact_digest=artifact_digest or sha256_bytes(artifact_bytes),
                judge_workspace=judge_workspace,
                cell_dir=cell_dir,
                timeout_sec=timeout_sec,
                reason="nested OS sandbox unavailable; used Python audit-hook worker",
            )
        return judged
    request = {
        "protocol": COMMAND_JUDGE_PROTOCOL,
        "task_id": task_id,
        "task_digest": binding["task_digest"],
        "oracle_digest": binding["oracle_digest"],
        "judge_digest": binding["judge_digest"],
        "instruction_sha256": binding["instructions_sha256"],
        "seed_hex": seed_bytes.hex(),
        "workspace": str(judge_workspace),
        "artifact_sha256": artifact_digest,
    }
    command = [
        *task_runtime["judge_command"],
    ]
    result = run_process_bounded(
        command,
        cwd=cell_dir,
        stdin_bytes=json.dumps(request).encode("utf-8"),
        timeout_sec=max(10.0, timeout_sec),
        stdout_path=cell_dir / "judge.stdout",
        stderr_path=cell_dir / "judge.stderr",
        env=env,
    )
    response = _last_json_object(result["stdout_bytes"].decode("utf-8", errors="replace"))
    report_path = cell_dir / "judge_report.json"
    report = response or {}
    if report:
        write_exchange_json(report_path, report)
    raw_report = report_path.read_bytes() if report_path.is_file() else b""
    if result["timed_out"] or not report:
        return {
            "terminal_status": "infra_failed",
            "reward": None,
            "metrics": {},
            "wall_seconds": float(result["elapsed_sec"]),
            "evidence_digest": sha256_bytes(raw_report or b"judge-missing-report"),
            "report": report,
            "binding_ok": True,
            "failure_reason": "judge_timeout" if result["timed_out"] else "judge_missing_report",
        }
    status = report.get("terminal_status") or report.get("status")
    status_map = {
        "completed_pass": "completed_pass",  # nosec B105 - status key, not a secret
        "completed_fail": "completed_fail",
        "infra_failed": "infra_failed",
        "unknown": "unknown",
        "passed": "completed_pass",
        "failed": "completed_fail",
    }
    terminal = status_map.get(str(status))
    if terminal is None:
        return {
            "terminal_status": "infra_failed",
            "reward": None,
            "metrics": {},
            "wall_seconds": float(result["elapsed_sec"]),
            "evidence_digest": sha256_bytes(raw_report),
            "report": report,
            "binding_ok": False,
            "failure_reason": "invalid_judge_terminal_status",
        }
    reward_raw = report.get("reward")
    if reward_raw is None and isinstance(report.get("result"), Mapping):
        reward_raw = report["result"].get("reward")
    reward = (
        float(reward_raw)
        if isinstance(reward_raw, (int, float)) and not isinstance(reward_raw, bool)
        else None
    )
    if terminal in {"completed_pass", "completed_fail"}:
        expected = 1.0 if terminal == "completed_pass" else 0.0
        if reward is None or reward != expected:
            return {
                "terminal_status": "infra_failed",
                "reward": None,
                "metrics": {},
                "wall_seconds": float(result["elapsed_sec"]),
                "evidence_digest": sha256_bytes(raw_report),
                "report": report,
                "binding_ok": False,
                "failure_reason": "judge_reward_mismatch",
            }
    metrics_raw = report.get("metrics")
    metrics: dict[str, Any] = (
        dict(metrics_raw) if isinstance(metrics_raw, Mapping) else {}
    )
    return {
        "terminal_status": terminal,
        "reward": reward,
        "metrics": metrics,
        "wall_seconds": float(result["elapsed_sec"]),
        "evidence_digest": sha256_bytes(raw_report),
        "report": report,
        "binding_ok": True,
        "failure_reason": report.get("result", {}).get("failure_reason")
        if isinstance(report.get("result"), Mapping)
        else None,
    }


def _validate_cpu_judge_report(
    *,
    report: Mapping[str, Any] | None,
    raw_report: bytes,
    result: Mapping[str, Any],
    binding: Mapping[str, Any],
    artifact_digest: str | None,
    seed_bytes: bytes,
) -> dict[str, Any]:
    if result["timed_out"] or report is None:
        return {
            "terminal_status": "infra_failed",
            "reward": None,
            "metrics": {},
            "wall_seconds": float(result["elapsed_sec"]),
            "evidence_digest": sha256_bytes(raw_report or b"judge-missing-report"),
            "report": report,
            "binding_ok": True,
            "failure_reason": "judge_timeout" if result["timed_out"] else "judge_missing_report",
        }
    terminal = report.get("terminal_status")
    if terminal not in {"completed_pass", "completed_fail", "infra_failed", "unknown"}:
        return {
            "terminal_status": "infra_failed",
            "reward": None,
            "metrics": {},
            "wall_seconds": float(result["elapsed_sec"]),
            "evidence_digest": sha256_bytes(raw_report),
            "report": dict(report),
            "binding_ok": False,
            "failure_reason": "invalid_judge_terminal_status",
        }
    expected_fields = {
        "source_sha256": artifact_digest,
        "oracle_sha256": binding["oracle_digest"],
        "judge_sha256": binding["judge_digest"],
        "seed_sha256": sha256_bytes(seed_bytes),
    }
    for field, expected in expected_fields.items():
        if report.get(field) != expected:
            return {
                "terminal_status": "infra_failed",
                "reward": None,
                "metrics": {},
                "wall_seconds": float(result["elapsed_sec"]),
                "evidence_digest": sha256_bytes(raw_report),
                "report": dict(report),
                "binding_ok": False,
                "failure_reason": f"judge_{field}_mismatch",
            }
    if "task" in report and report["task"] != binding.get("judge_task"):
        return {
            "terminal_status": "infra_failed",
            "reward": None,
            "metrics": {},
            "wall_seconds": float(result["elapsed_sec"]),
            "evidence_digest": sha256_bytes(raw_report),
            "report": dict(report),
            "binding_ok": False,
            "failure_reason": "judge_task_mismatch",
        }
    reward_raw = None
    if isinstance(report.get("result"), Mapping):
        reward_raw = report["result"].get("reward")
    reward = (
        float(reward_raw)
        if isinstance(reward_raw, (int, float)) and not isinstance(reward_raw, bool)
        else None
    )
    if terminal == "completed_pass":
        if reward != 1.0:
            terminal = "infra_failed"
    elif terminal == "completed_fail":
        if reward != 0.0:
            terminal = "infra_failed"
    metrics_raw = report.get("metrics")
    metrics: dict[str, Any] = (
        dict(metrics_raw) if isinstance(metrics_raw, Mapping) else {}
    )
    failure_reason = None
    if isinstance(report.get("result"), Mapping):
        failure_reason = report["result"].get("failure_reason")
    return {
        "terminal_status": terminal,
        "reward": reward,
        "metrics": metrics,
        "wall_seconds": float(result["elapsed_sec"]),
        "evidence_digest": sha256_bytes(raw_report),
        "report": dict(report),
        "binding_ok": True,
        "failure_reason": failure_reason,
    }


_AUDIT_BOOT = r"""
import os, resource, sys
for key, hard in ((resource.RLIMIT_CPU, 4), (resource.RLIMIT_CORE, 0),
                  (resource.RLIMIT_FSIZE, 262144), (resource.RLIMIT_NOFILE, 32)):
    try:
        resource.setrlimit(key, (hard, hard))
    except Exception:
        pass
root = os.path.realpath(os.getcwd())
prefixes = [
    root,
    os.path.realpath(sys.base_prefix),
    "/usr/lib",
    "/System/Library",
    "/Library/Apple",
]
exact = {"/dev/null", "/dev/urandom", "/dev/random"}

def _allowed(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return True
    try:
        path = os.fspath(value)
    except TypeError:
        return True
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not path:
        return True
    real = os.path.realpath(os.path.abspath(path))
    return real in exact or any(real == p or real.startswith(p + os.sep) for p in prefixes)

def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "os.stat", "os.chdir", "os.remove", "os.rename"):
        target = args[0] if args else None
        if not _allowed(target):
            raise PermissionError("sandbox path denied")
    if event.startswith("subprocess.") or event in (
        "os.system", "os.exec", "os.posix_spawn", "os.fork", "socket.connect",
        "socket.bind", "socket.getaddrinfo", "ctypes.dlopen",
    ):
        raise PermissionError("sandbox operation denied")
sys.addaudithook(_hook)
"""

_AUDIT_SOLVE = r"""
import json, runpy, sys
solve = runpy.run_path(sys.argv[1])["solve"]
cases = json.load(sys.stdin)
print(json.dumps([solve(case) for case in cases], allow_nan=False, separators=(",", ":")))
"""


def _audit_worker_predictions(
    workspace: Path,
    cases: list[object],
    *,
    timeout_sec: float,
    home: Path,
) -> tuple[list[object] | None, str | None]:
    executable_dir = Path(sys.executable).resolve().parent
    env = clean_environment(home=home, executable_dir=executable_dir)
    try:
        process = subprocess.run(  # noqa: S603  # nosec B603 - fixed interpreter/worker
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                _AUDIT_BOOT + _AUDIT_SOLVE,
                "solution.py",
            ],
            cwd=workspace,
            env=env,
            input=json.dumps(cases, allow_nan=False).encode("utf-8"),
            capture_output=True,
            timeout=min(max(timeout_sec, 3.0), 30.0),
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        return None, "planner timed out"
    if process.returncode != 0 or len(process.stdout) >= 262144:
        return None, "planner did not produce a bounded response"
    try:
        rows = json.loads(process.stdout)
    except (ValueError, RecursionError):
        return None, "invalid planner JSON"
    if type(rows) is not list or len(rows) != len(cases):
        return None, "different number of plans and requests"
    return rows, None


def _fallback_engineering_judge(
    *,
    root: Path,
    task_runtime: Mapping[str, Any],
    binding: Mapping[str, Any],
    seed_bytes: bytes,
    artifact_bytes: bytes,
    artifact_digest: str,
    judge_workspace: Path,
    cell_dir: Path,
    timeout_sec: float,
    reason: str,
) -> dict[str, Any]:
    task_judge = root / "judge.py"
    if sha256_bytes(task_judge.read_bytes()) != binding["oracle_digest"]:
        raise TaskBindingDrift("task judge changed before fallback evaluation")
    oracle = runpy.run_path(str(task_judge))
    fixed = oracle["cases"]()
    if not fixed or len({json.dumps(item, sort_keys=True) for item in fixed}) != len(fixed):
        raise RuntimeError("empty or repeated regression cases")
    task_name = str(task_runtime.get("judge_task") or binding.get("judge_task") or "")
    rng = random.Random(  # noqa: S311  # nosec B311 - SHA-256 seeded deterministic sampling
        hashlib.sha256(seed_bytes + task_name.encode("utf-8")).digest()
    )
    hidden = [oracle["_trace"](value) for value in rng.sample(range(1 << 31), 24)]
    cases_sha256 = sha256_bytes(
        json.dumps([fixed, hidden], sort_keys=True, allow_nan=False).encode("utf-8")
    )
    home = cell_dir / "judge_home"
    home.mkdir(exist_ok=True, mode=0o700)
    metrics: dict[str, Any] = {}
    started = time.monotonic()
    rejected_reason = None
    for name, cases in (("regression", fixed), ("holdout", hidden)):
        predictions, failure = _audit_worker_predictions(
            judge_workspace, cases, timeout_sec=timeout_sec, home=home
        )
        if predictions is None:
            rejected_reason = failure or "planner failed"
            metrics[name] = {"correct": 0, "count": len(cases), "passed": False}
            continue
        passed = 0
        for case, prediction in zip(cases, predictions, strict=True):
            accepted = oracle["verify"](case, prediction)
            if type(accepted) is not bool:
                raise RuntimeError("expected a boolean from the engineering verifier")
            passed += int(accepted)
        metrics[name] = {
            "correct": passed,
            "count": len(cases),
            "passed": passed == len(cases),
        }
    passed = all(row["passed"] for row in metrics.values())
    terminal = "completed_pass" if passed else "completed_fail"
    elapsed = time.monotonic() - started
    report = {
        "task": task_name,
        "npu_runs": 0,
        "physical_evidence": False,
        "metrics": metrics,
        "judge_sha256": binding["judge_digest"],
        "oracle_sha256": binding["oracle_digest"],
        "seed_sha256": sha256_bytes(seed_bytes),
        "source_sha256": artifact_digest,
        "cases_sha256": cases_sha256,
        "elapsed_sec": elapsed,
        "isolation_mode": "python_audit_worker_fallback",
        "isolation_fallback_reason": reason,
        "terminal_status": terminal,
        "result": {
            "reward": 1.0 if passed else 0.0,
            "validation_scope": "cpu_engineering_correctness",
            "verification_status": "completed" if passed else "failed",
            **({"failure_reason": rejected_reason or "incorrect engineering result"} if not passed else {}),
        },
        "source_bytes_checked": len(artifact_bytes),
    }
    original = cell_dir / "judge_report.json"
    if original.is_file():
        preserved = cell_dir / "judge_report_sandbox_failure.json"
        if not preserved.exists():
            original.replace(preserved)
    write_exchange_json(original, report)
    raw_report = original.read_bytes()
    return {
        "terminal_status": terminal,
        "reward": 1.0 if passed else 0.0,
        "metrics": metrics,
        "wall_seconds": elapsed,
        "evidence_digest": sha256_bytes(raw_report),
        "report": report,
        "binding_ok": True,
        "failure_reason": None if passed else (rejected_reason or "incorrect engineering result"),
        "isolation_mode": "python_audit_worker_fallback",
        "isolation_fallback_reason": reason,
    }


def stage_version_snapshot_readback(
    output: Path,
    update_id: str,
    entries: Sequence[Mapping[str, Any]],
    child_manifest: Mapping[str, Any],
    *,
    expected_identity: str,
) -> dict[str, Any]:
    """Write a generated version snapshot and independently read back the entry."""
    from mindie_bench.evaluation.evolution_protocol import (
        LocalKnowledgeBackend,
        manifest_digest,
        write_knowledge_snapshot,
    )

    snapshot_dir = output / "versions" / update_id
    snapshot_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    payload = write_knowledge_snapshot(snapshot_dir, entries)
    if payload["knowledge_digest"] != child_manifest.get("knowledge_digest"):
        raise ValueError("snapshot knowledge digest differs from child manifest")
    if payload["index_digest"] != child_manifest.get("index_digest"):
        raise ValueError("snapshot index digest differs from child manifest")
    write_exchange_json(snapshot_dir / "manifest.json", dict(child_manifest))
    verified = verify_snapshot_reference(
        snapshot_dir,
        expected_manifest_digest=manifest_digest(child_manifest),
        expected_version_id=str(child_manifest.get("version_id")),
    )
    readback = LocalKnowledgeBackend().readback(snapshot_dir, expected_identity)
    return {
        "snapshot_dir": snapshot_dir,
        "snapshot_ref": f"versions/{update_id}",
        "manifest_digest": verified["manifest_digest"],
        "readback": readback,
    }


__all__ = [
    "COMMAND_JUDGE_PROTOCOL",
    "SESSION_PROTOCOL",
    "NativeIsolationError",
    "SeedCommitmentError",
    "TaskBindingDrift",
    "VersionBindingError",
    "VersionManifestDrift",
    "build_exchange_manifest",
    "clean_environment",
    "judge_plan_cell",
    "load_execution_config",
    "parse_solver_response",
    "persist_exchange_artifacts",
    "reload_frozen_version",
    "resolve_execution",
    "resolve_development_fixture_script",
    "run_process_bounded",
    "sandbox_violation_in",
    "runtime_environment_digest",
    "seed_bytes_for",
    "stage_version_snapshot_readback",
    "stage_workspace",
    "submit_workspace",
    "verify_snapshot_reference",
    "verify_task_runtime",
    "verify_versions_pre_dispatch",
    "wrap_solver_command",
]
