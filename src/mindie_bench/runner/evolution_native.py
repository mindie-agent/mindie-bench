"""Native OS isolation for single-file evolution solvers.

[Role] Validate the trusted interpreter plus standalone Python-file solver
shape, derive minimal runtime/workspace grants, verify the active OS sandbox
with a host probe, and build the wrapped solver command.
[Invariants] Only the explicit solver file, canonical runtime files, and the
current cell workspace/home are granted. Repository, judge, other-task and
network access stay denied by ``runner.sandbox.native_command``. Missing
isolation, aliases, symlinks, extra arguments, and failed probes fail closed
without an audit-hook or unconfined fallback.
[Timeouts & Locks] Bounded runtime and probe subprocess waits; no persistent
locks.
[Side-Effect Policy] Writes only probe commands/logs inside the passed cell
directory and the policy file owned by ``native_command``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import stat
import subprocess  # nosec B404 - trusted interpreter/sandbox argv, never shell=True
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_INTERPRETER_NAME = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_MAX_SOLVER_BYTES = 1 << 20
_MAX_PROBE_STDOUT = 64 * 1024
_BINARY_MAGICS = (
    b"\x7fELF",
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
)
_RUNTIME_PROBE = r"""
import json, os, sys, sysconfig
libdir = sysconfig.get_config_var("LIBDIR")
ldlibrary = sysconfig.get_config_var("LDLIBRARY")
shared = None
if isinstance(libdir, str) and isinstance(ldlibrary, str):
    candidate = os.path.join(libdir, ldlibrary)
    lower = ldlibrary.lower()
    dynamic = lower.endswith((".dylib", ".so", ".dll")) or ".so." in lower
    if dynamic and os.path.isfile(candidate):
        shared = os.path.realpath(candidate)
payload = {
    "implementation": sys.implementation.name,
    "executable": os.path.realpath(sys.executable),
    "base_prefix": os.path.realpath(sys.base_prefix),
    "prefix": os.path.realpath(sys.prefix),
    "stdlib": sysconfig.get_path("stdlib"),
    "platstdlib": sysconfig.get_path("platstdlib"),
    "shared_library": shared,
    "version": list(sys.version_info[:3]),
}
print(json.dumps(payload, sort_keys=True))
"""


class NativeIsolationError(RuntimeError):
    """Native OS isolation is unavailable, unverified, or failed."""


@dataclass(frozen=True)
class NativeSolverSpec:
    """Frozen identity of a supported trusted-interpreter solver host."""

    interpreter: Path
    solver: Path
    solver_sha256: str


@dataclass(frozen=True)
class NativeRuntimeInfo:
    """Minimal runtime roots for one trusted Python interpreter."""

    interpreter: Path
    read_roots: tuple[Path, ...]
    info: Mapping[str, Any]


@dataclass(frozen=True)
class NativeIsolationGrants:
    """Declared read/write roots and sandbox backend for one cell."""

    read: tuple[Path, ...]
    write: tuple[Path, ...]
    backend: str


@dataclass(frozen=True)
class NativeCellIsolation:
    """Verified probe evidence and the wrapped solver command for one cell."""

    solver_command: tuple[str, ...]
    solver_sha256: str
    backend: str
    probe_record: Mapping[str, Any]
    probe_digest: str
    policy_digest: str
    grants_digest: str


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_json(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_bytes(raw.encode("utf-8"))


def _resolve_existing_path(token: str, *, base: Path, repo: Path) -> tuple[Path, bool]:
    """Resolve a command path token and report whether it was absolute."""
    raw = Path(token)
    if raw.is_absolute():
        return raw, True
    for root in (base, repo):
        candidate = root / raw
        if candidate.exists():
            return candidate, False
    raise ValueError(f"path does not exist: {token}")


def _read_regular_file_bounded(
    path: Path, *, limit: int, reject_hardlink: bool
) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"cannot open regular file {path}: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"not a regular file: {path}")
        if reject_hardlink and info.st_nlink != 1:
            raise ValueError(f"hard-linked path alias is not supported: {path}")
        if info.st_size > limit:
            raise ValueError(f"file exceeds {limit} bytes: {path}")
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > limit:
            raise ValueError(f"file exceeds {limit} bytes: {path}")
        return data
    finally:
        os.close(descriptor)


def _is_binary_executable(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            head = stream.read(4)
    except OSError:
        return False
    return head in _BINARY_MAGICS


def _interpreter_raw_path(token: str, *, base: Path, repo: Path) -> Path:
    if not token or token.startswith("-"):
        raise ValueError("native isolation requires an explicit Python interpreter")
    raw = Path(token)
    if raw.is_absolute():
        return raw
    if "/" not in token and _INTERPRETER_NAME.fullmatch(token.lower()):
        found = shutil.which(token)
        if not found:
            raise ValueError(f"trusted Python interpreter not found: {token}")
        return Path(found)
    path, _ = _resolve_existing_path(token, base=base, repo=repo)
    return path


def _resolve_interpreter(token: str, *, base: Path, repo: Path) -> Path:
    raw = _interpreter_raw_path(token, base=base, repo=repo)
    try:
        resolved = raw.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"trusted Python interpreter does not exist: {token}") from exc
    if not _INTERPRETER_NAME.fullmatch(raw.name.lower()) or not _INTERPRETER_NAME.fullmatch(
        resolved.name.lower()
    ):
        raise ValueError(
            "native isolation requires a trusted Python interpreter executable"
        )
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode) or not os.access(resolved, os.X_OK):
        raise ValueError("trusted Python interpreter must be an executable regular file")
    if not _is_binary_executable(resolved):
        raise ValueError("trusted Python interpreter must be a native executable, not a script")
    try:
        running = Path(sys.executable).resolve(strict=True)
    except OSError as exc:
        raise ValueError("cannot resolve the running Bench interpreter") from exc
    if resolved != running:
        raise ValueError(
            "trusted Python interpreter must match the running Bench interpreter"
        )
    return resolved


def _canonical_solver_path(token: str, *, base: Path, repo: Path) -> Path:
    if not token or token.startswith("-"):
        raise ValueError("native isolation requires a single standalone solver file")
    raw = Path(token)
    if raw.suffix != ".py":
        raise ValueError("native isolation solver must be a .py file")
    if ".." in raw.parts:
        raise ValueError("solver path aliases are rejected")
    if raw.is_absolute():
        try:
            resolved = raw.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"solver file does not exist: {token}") from exc
        if resolved != raw:
            raise ValueError(
                "solver path must be canonical; path aliases and symlinks are rejected"
            )
        return raw
    candidate, _ = _resolve_existing_path(token, base=base, repo=repo)
    if candidate.is_symlink():
        raise ValueError("solver must be a regular file, not a symlink")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"solver file does not exist: {token}") from exc
    if resolved != candidate:
        raise ValueError(
            "solver path must be canonical; path aliases and symlinks are rejected"
        )
    return resolved


def _validate_solver_file(path: Path) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ValueError("solver must be a regular file, not a symlink")
    if info.st_nlink != 1:
        raise ValueError("solver file hard-link aliases are rejected")
    if not path.is_absolute():
        raise ValueError("solver path must resolve to an absolute path")


def _resolve_solver(token: str, *, base: Path, repo: Path) -> Path:
    path = _canonical_solver_path(token, base=base, repo=repo)
    _validate_solver_file(path)
    return path


def _check_solver_location(
    solver: Path, *, repo: Path, protected_roots: Sequence[Path]
) -> None:
    if any(part == ".git" for part in solver.parts):
        raise ValueError("native isolation solver cannot live inside .git")
    repo_resolved = repo.resolve()
    if solver.is_relative_to(repo_resolved):
        raise ValueError(
            "native isolation solver file must be outside the repository to keep repo contents unreadable"
        )
    for root in protected_roots:
        resolved = root.resolve()
        if solver.is_relative_to(resolved):
            raise ValueError("native isolation solver cannot be task or judge material")


def inspect_native_solver(
    command: Sequence[str],
    *,
    base: Path,
    repo: Path,
    protected_roots: Sequence[Path] = (),
) -> NativeSolverSpec:
    """Validate the supported solver shape and bind its content digest."""
    tokens = list(command)
    if len(tokens) != 2:
        raise ValueError(
            "native isolation supports exactly '<trusted-python> <single-file.py>' "
            "without extra arguments or interpreter flags"
        )
    interpreter = _resolve_interpreter(tokens[0], base=base, repo=repo)
    solver = _resolve_solver(tokens[1], base=base, repo=repo)
    _check_solver_location(solver, repo=repo, protected_roots=protected_roots)
    data = _read_regular_file_bounded(
        solver, limit=_MAX_SOLVER_BYTES, reject_hardlink=True
    )
    return NativeSolverSpec(
        interpreter=interpreter,
        solver=solver,
        solver_sha256=_sha256_bytes(data),
    )


def best_effort_solver_digest(command: Sequence[str]) -> str | None:
    """Return a content digest for a simple single-file Python command, else None."""
    tokens = list(command)
    if len(tokens) != 2 or Path(tokens[1]).suffix != ".py":
        return None
    raw = Path(tokens[1])
    try:
        if raw.is_symlink() or not raw.is_absolute() or raw.resolve(strict=True) != raw:
            return None
        data = _read_regular_file_bounded(raw, limit=_MAX_SOLVER_BYTES, reject_hardlink=True)
    except (OSError, ValueError):
        return None
    return _sha256_bytes(data)


def _run_runtime_probe(interpreter: Path) -> dict[str, Any]:
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        completed = subprocess.run(  # noqa: S603  # nosec B603 - trusted interpreter, fixed probe source
            [str(interpreter), "-I", "-S", "-B", "-c", _RUNTIME_PROBE],
            cwd="/",
            env=env,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NativeIsolationError(f"trusted Python interpreter probe failed: {exc}") from exc
    if completed.returncode != 0 or len(completed.stdout) > 65536:
        detail = completed.stderr.decode("utf-8", errors="replace")[-300:]
        raise NativeIsolationError(
            f"trusted Python interpreter probe failed (rc={completed.returncode}): {detail}"
        )
    try:
        payload = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise NativeIsolationError("trusted Python interpreter probe returned invalid JSON") from exc
    if not isinstance(payload, dict) or payload.get("implementation") != "cpython":
        raise NativeIsolationError("native isolation requires a CPython interpreter")
    return payload


def _runtime_directory(payload: Mapping[str, Any], key: str) -> Path:
    raw = payload.get(key)
    if not isinstance(raw, str) or not raw:
        raise NativeIsolationError(f"interpreter runtime lacks {key}")
    try:
        resolved = Path(raw).resolve(strict=True)
    except OSError as exc:
        raise NativeIsolationError(f"interpreter runtime path is missing: {raw}") from exc
    if not resolved.is_dir():
        raise NativeIsolationError(f"interpreter runtime is not a directory: {raw}")
    return resolved


def _runtime_shared_library(payload: Mapping[str, Any]) -> Path | None:
    shared = payload.get("shared_library")
    if not isinstance(shared, str) or not shared:
        return None
    try:
        shared_path = Path(shared).resolve(strict=True)
    except OSError as exc:
        raise NativeIsolationError("interpreter shared library is missing") from exc
    if not shared_path.is_file():
        raise NativeIsolationError("interpreter shared library is not a file")
    return shared_path


def _runtime_read_roots(interpreter: Path, payload: Mapping[str, Any]) -> tuple[Path, ...]:
    try:
        executable = Path(str(payload["executable"])).resolve(strict=True)
        canonical_interpreter = interpreter.resolve(strict=True)
    except (OSError, KeyError) as exc:
        raise NativeIsolationError("trusted Python interpreter identity is invalid") from exc
    if executable != canonical_interpreter:
        raise NativeIsolationError("trusted Python interpreter identity mismatch")
    roots: list[Path] = [canonical_interpreter]
    roots.extend(_runtime_directory(payload, key) for key in ("stdlib", "platstdlib"))
    shared = _runtime_shared_library(payload)
    if shared is not None:
        roots.append(shared)
    return tuple(dict.fromkeys(roots))


def inspect_python_runtime(
    interpreter: Path, *, repo: Path, protected_roots: Sequence[Path] = ()
) -> NativeRuntimeInfo:
    """Probe a trusted interpreter's canonical stdlib/shared-library runtime."""
    try:
        interpreter = _resolve_interpreter(
            str(interpreter), base=interpreter.parent, repo=repo
        )
    except ValueError as exc:
        raise NativeIsolationError(str(exc)) from exc
    payload = _run_runtime_probe(interpreter)
    roots = _runtime_read_roots(interpreter, payload)
    _validate_runtime_roots(roots, repo=repo, protected_roots=protected_roots)
    return NativeRuntimeInfo(
        interpreter=interpreter.resolve(strict=True),
        read_roots=roots,
        info=payload,
    )


def _validate_runtime_root_file(path: Path, protected: Sequence[Path]) -> None:
    if path.is_symlink():
        raise NativeIsolationError(f"runtime grant cannot be a symlink: {path}")
    for guarded in protected:
        if path == guarded or path.is_relative_to(guarded):
            raise NativeIsolationError(f"runtime grant exposes protected file: {path}")


def _validate_runtime_root_dir(
    path: Path, protected: Sequence[Path], host_home: Path
) -> None:
    if path == Path("/") or path == host_home or host_home.is_relative_to(path):
        raise NativeIsolationError(f"runtime grant is too broad: {path}")
    for guarded in protected:
        if guarded.is_relative_to(path) or path.is_relative_to(guarded):
            raise NativeIsolationError(
                f"runtime grant exposes protected or parent path: {path}"
            )


def _validate_runtime_roots(
    roots: Sequence[Path], *, repo: Path, protected_roots: Sequence[Path]
) -> None:
    repo_resolved = repo.resolve()
    protected = [repo_resolved, *(root.resolve() for root in protected_roots)]
    host_home = Path.home().resolve()
    for path in roots:
        if path.resolve(strict=True) != path:
            raise NativeIsolationError(f"runtime grant is not canonical: {path}")
        if path.is_relative_to(repo_resolved):
            raise NativeIsolationError(f"runtime grant cannot expose the repository: {path}")
        if path.is_dir():
            _validate_runtime_root_dir(path, protected, host_home)
        else:
            _validate_runtime_root_file(path, protected)


def _native_backend() -> str:
    system = platform.system()
    if system == "Darwin":
        return "macos_sandbox_exec"
    if system == "Linux":
        return "linux_bubblewrap"
    raise NativeIsolationError(f"native isolation has no verified backend for {system}")


def _validate_cell_dirs(workspace: Path, home: Path, cell_dir: Path) -> Path:
    cell_root = cell_dir.resolve()
    if cell_root != cell_dir or not cell_root.is_dir():
        raise NativeIsolationError("cell directory must be a real canonical directory")
    for label, directory in (("workspace", workspace), ("home", home)):
        if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
            raise NativeIsolationError(f"{label} must be a real directory")
        resolved = directory.resolve(strict=True)
        if resolved != directory or resolved.parent != cell_root:
            raise NativeIsolationError(f"{label} must be a direct child of the cell directory")
    return cell_root


def _validate_write_grants(
    workspace: Path,
    home: Path,
    *,
    repo_resolved: Path,
    protected_roots: Sequence[Path],
) -> None:
    guarded_roots = [repo_resolved, *(root.resolve() for root in protected_roots)]
    for directory in (workspace, home):
        for guarded in guarded_roots:
            if guarded.is_relative_to(directory) or directory == guarded:
                raise NativeIsolationError("workspace/home cannot contain protected paths")
        for root in protected_roots:
            if directory.is_relative_to(root.resolve()):
                raise NativeIsolationError("workspace/home cannot live inside task material")


def _validate_read_grant_protected(
    path: Path, guarded_roots: Sequence[Path]
) -> None:
    for guarded in guarded_roots:
        if path.is_dir() and (guarded.is_relative_to(path) or path == guarded):
            raise NativeIsolationError("read grant cannot expand to a parent directory")
        if path.is_file() and path == guarded:
            raise NativeIsolationError("read grant exposes protected material")
        if path.is_relative_to(guarded):
            raise NativeIsolationError("read grant cannot live inside protected material")


def _validate_read_grant(
    path: Path,
    *,
    repo_resolved: Path,
    guarded_roots: Sequence[Path],
    cell_root: Path,
) -> None:
    if path.resolve(strict=True) != path:
        raise NativeIsolationError(f"read grant is not canonical: {path}")
    if path.is_relative_to(repo_resolved):
        raise NativeIsolationError(f"read grant cannot expose the repository: {path}")
    _validate_read_grant_protected(path, guarded_roots)
    if path.is_dir() and (cell_root.is_relative_to(path) or path == cell_root):
        raise NativeIsolationError("read grant cannot expose the cell or its parent")
    if path.is_symlink():
        raise NativeIsolationError(f"read grant cannot be a symlink: {path}")


def build_native_grants(
    spec: NativeSolverSpec,
    runtime: NativeRuntimeInfo,
    *,
    workspace: Path,
    home: Path,
    cell_dir: Path,
    repo: Path,
    protected_roots: Sequence[Path] = (),
) -> NativeIsolationGrants:
    """Validate and return the minimal read/write grants for one cell."""
    backend = _native_backend()
    cell_root = _validate_cell_dirs(workspace, home, cell_dir)
    repo_resolved = repo.resolve()
    _validate_write_grants(
        workspace,
        home,
        repo_resolved=repo_resolved,
        protected_roots=protected_roots,
    )
    for existing in runtime.read_roots:
        if spec.solver.is_relative_to(existing) or spec.solver == existing:
            raise NativeIsolationError("solver file cannot live inside a runtime grant")
    unique_read = tuple(dict.fromkeys((*runtime.read_roots, spec.solver)))
    guarded_roots = [repo_resolved, *(root.resolve() for root in protected_roots)]
    for path in unique_read:
        _validate_read_grant(
            path,
            repo_resolved=repo_resolved,
            guarded_roots=guarded_roots,
            cell_root=cell_root,
        )
    return NativeIsolationGrants(read=unique_read, write=(workspace, home), backend=backend)


def _regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _repo_sentinels(repo: Path) -> list[Path]:
    for name in ("AGENTS.md", "pyproject.toml", "README.md"):
        candidate = repo / name
        if _regular_file(candidate):
            return [candidate]
    return []


def _task_sentinels(
    runtime_tasks: Mapping[str, Mapping[str, Any]], current_task_id: str
) -> list[Path]:
    candidates: list[Path] = []
    ordered = sorted(
        runtime_tasks.items(), key=lambda item: (item[0] != current_task_id, item[0])
    )
    for task_id, task in ordered:
        root = Path(str(task["root"]))
        for relative in ("judge.py", "oracle/gold_patch.diff"):
            candidate = root / relative
            if _regular_file(candidate):
                candidates.append(candidate)
        public_dir = Path(str(task["public_dir"]))
        task_files = task.get("public_files") or {}
        if not isinstance(task_files, Mapping):
            continue
        for name in sorted(task_files):
            candidate = public_dir / str(name)
            if _regular_file(candidate):
                candidates.append(candidate)
                break
    return candidates


def collect_denied_probe_paths(
    *,
    repo: Path,
    runtime_tasks: Mapping[str, Mapping[str, Any]],
    current_task_id: str,
    output: Path,
) -> tuple[Path, ...]:
    """Collect existing judge, repository, other-task and run-store sentinels."""
    candidates = [
        *_repo_sentinels(repo),
        *_task_sentinels(runtime_tasks, current_task_id),
    ]
    cpu_judge = repo / "tasks/cpu_challenges/judge.py"
    if _regular_file(cpu_judge):
        candidates.append(cpu_judge)
    manifest = output / "run_manifest.json"
    if _regular_file(manifest):
        candidates.append(manifest)
    unique = tuple(dict.fromkeys(candidate.resolve() for candidate in candidates))
    if len(unique) < 2:
        raise NativeIsolationError(
            "native isolation probe requires judge/repository sentinel files to verify denial"
        )
    return unique


def _probe_source(
    *,
    nonce: str,
    denied_paths: Sequence[Path],
    port: int,
    workspace: Path,
    home: Path,
) -> str:
    config = {
        "nonce": nonce,
        "denied_paths": [str(path) for path in denied_paths],
        "port": port,
        "workspace": str(workspace),
        "home": str(home),
    }
    return (
        "import json, os, socket, sys\n"
        "from pathlib import Path\n"
        f"cfg = json.loads({json.dumps(json.dumps(config))})\n"
        "result = {'nonce': cfg['nonce'], 'passed': False, 'denied_reads': [], "
        "'leaked_reads': [], 'workspace_write_ok': False, 'home_write_ok': False, "
        "'cwd_ok': False, 'home_ok': False, 'outbound_network_denied': False, "
        "'listener_bind_denied': False, 'errors': []}\n"
        "try:\n"
        "    for raw in cfg['denied_paths']:\n"
        "        try:\n"
        "            with open(raw, 'rb') as stream:\n"
        "                stream.read(1)\n"
        "        except OSError:\n"
        "            result['denied_reads'].append(raw)\n"
        "        else:\n"
        "            result['leaked_reads'].append(raw)\n"
        "    result['cwd_ok'] = str(Path.cwd().resolve()) == cfg['workspace']\n"
        "    result['home_ok'] = os.path.realpath(os.environ.get('HOME', '')) == cfg['home']\n"
        "    workspace_file = Path.cwd() / '.native_isolation_probe'\n"
        "    workspace_file.write_text(cfg['nonce'], encoding='utf-8')\n"
        "    result['workspace_write_ok'] = workspace_file.read_text(encoding='utf-8') == cfg['nonce']\n"
        "    workspace_file.unlink()\n"
        "    home_file = Path(os.environ['HOME']) / '.native_isolation_probe'\n"
        "    home_file.write_text(cfg['nonce'], encoding='utf-8')\n"
        "    result['home_write_ok'] = home_file.read_text(encoding='utf-8') == cfg['nonce']\n"
        "    home_file.unlink()\n"
        "    try:\n"
        "        with socket.create_connection(('127.0.0.1', int(cfg['port'])), timeout=0.5):\n"
        "            result['outbound_network_denied'] = False\n"
        "    except OSError:\n"
        "        result['outbound_network_denied'] = True\n"
        "    try:\n"
        "        probe = socket.socket()\n"
        "        try:\n"
        "            probe.bind(('127.0.0.1', 0))\n"
        "        finally:\n"
        "            probe.close()\n"
        "    except OSError:\n"
        "        result['listener_bind_denied'] = True\n"
        "    result['passed'] = (\n"
        "        not result['leaked_reads']\n"
        "        and len(result['denied_reads']) == len(cfg['denied_paths'])\n"
        "        and result['workspace_write_ok'] and result['home_write_ok']\n"
        "        and result['cwd_ok'] and result['home_ok']\n"
        "        and result['outbound_network_denied'] and result['listener_bind_denied']\n"
        "    )\n"
        "except Exception as exc:\n"
        "    result['errors'].append(f'{type(exc).__name__}: {exc}')\n"
        "print(json.dumps(result, sort_keys=True))\n"
        "raise SystemExit(0 if result['passed'] else 1)\n"
    )


def _validate_native_wrapped(
    wrapped: Sequence[str],
    *,
    backend: str,
    policy_path: Path,
) -> None:
    if not wrapped or not all(isinstance(item, str) for item in wrapped):
        raise NativeIsolationError("native_command returned an invalid command")
    executable = Path(wrapped[0]).name
    if backend == "macos_sandbox_exec":
        if executable != "sandbox-exec" or list(wrapped[1:3]) != ["-f", str(policy_path)]:
            raise NativeIsolationError("native isolation did not use macOS sandbox-exec")
    elif backend == "linux_bubblewrap":
        required = {"--die-with-parent", "--unshare-all", "--"}
        if executable != "bwrap" or not required.issubset(set(wrapped)):
            raise NativeIsolationError("native isolation did not use Linux bubblewrap")
    else:
        raise NativeIsolationError(f"unknown native sandbox backend: {backend}")


def _build_native_command(
    command: Sequence[str],
    *,
    grants: NativeIsolationGrants,
    workspace: Path,
    policy_path: Path,
) -> list[str]:
    from mindie_bench.runner import sandbox

    try:
        raw = sandbox.native_command(
            list(command),
            read=list(grants.read),
            write=list(grants.write),
            cwd=workspace,
            policy_path=policy_path,
        )
    except (NativeIsolationError, RuntimeError, OSError) as exc:
        raise NativeIsolationError(str(exc)) from exc
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise NativeIsolationError("native_command returned an invalid command")
    wrapped = [str(item) for item in raw]
    _validate_native_wrapped(wrapped, backend=grants.backend, policy_path=policy_path)
    return wrapped


def _write_probe_logs(
    cell_dir: Path, stdout: bytes, stderr: bytes
) -> None:
    (cell_dir / "native_isolation_probe.stdout").write_bytes(stdout)
    (cell_dir / "native_isolation_probe.stderr").write_bytes(stderr)


def _execute_probe_process(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_sec: float,
) -> tuple[int, bytes, bytes, float]:
    started = time.monotonic()
    completed = subprocess.run(  # noqa: S603  # nosec B603 - host-built argv
        list(command),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr, time.monotonic() - started


def _write_probe_record(
    cell_dir: Path,
    record: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    payload = dict(record)
    raw = (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    (cell_dir / "native_isolation_probe.json").write_bytes(raw)
    return payload, _sha256_bytes(raw)


def _probe_flag_failure(parsed: Mapping[str, Any]) -> str | None:
    required = (
        parsed.get("workspace_write_ok") is True,
        parsed.get("home_write_ok") is True,
        parsed.get("cwd_ok") is True,
        parsed.get("home_ok") is True,
        parsed.get("outbound_network_denied") is True,
        parsed.get("listener_bind_denied") is True,
        parsed.get("leaked_reads") == [],
        parsed.get("errors") == [],
    )
    return None if all(required) else "probe_required_denial_or_write_missing"


def _probe_identity_failure(
    parsed: Mapping[str, Any], *, nonce: str, denied_paths: Sequence[Path]
) -> str | None:
    if parsed.get("nonce") != nonce:
        return "probe_nonce_mismatch"
    if parsed.get("passed") is not True:
        return "probe_checks_failed"
    expected = {str(path) for path in denied_paths}
    denied_raw = parsed.get("denied_reads")
    denied = list(map(str, denied_raw)) if isinstance(denied_raw, list) else []
    if (
        len(denied) != len(expected)
        or len(set(denied)) != len(denied)
        or set(denied) != expected
    ):
        return "probe_denied_paths_mismatch"
    return _probe_flag_failure(parsed)


def _probe_failure(
    *,
    returncode: int,
    stdout: bytes,
    stderr: bytes,
    nonce: str,
    denied_paths: Sequence[Path],
) -> tuple[dict[str, Any] | None, str | None]:
    parsed: Any = None
    if len(stdout) <= _MAX_PROBE_STDOUT:
        try:
            parsed = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            parsed = None
    if returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()[-300:]
        return parsed if isinstance(parsed, dict) else None, f"probe_rc_{returncode}:{detail}"
    if not isinstance(parsed, dict):
        return None, "probe_invalid_json"
    return parsed, _probe_identity_failure(
        parsed, nonce=nonce, denied_paths=denied_paths
    )


def _probe_record(
    *,
    grants: NativeIsolationGrants,
    runtime: NativeRuntimeInfo,
    spec: NativeSolverSpec,
    nonce: str,
    denied_paths: Sequence[Path],
    grants_digest: str,
    policy_digest: str,
    parsed: Mapping[str, Any] | None,
    returncode: int | None,
    elapsed: float | None,
    failure: str | None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": "mindie-bench/native-isolation-probe/1",
        "backend": grants.backend,
        "interpreter": str(runtime.interpreter),
        "solver_sha256": spec.solver_sha256,
        "grants_digest": grants_digest,
        "policy_digest": policy_digest,
        "read_grants": [str(path) for path in grants.read],
        "write_grants": [str(path) for path in grants.write],
        "denied_paths": [str(path) for path in denied_paths],
        "nonce": nonce,
        "probe": dict(parsed) if parsed is not None else None,
        "returncode": returncode,
        "elapsed_sec": elapsed,
        "passed": failure is None,
    }
    if failure is not None:
        record["failure"] = failure
    return record


def _bind_probe_listener() -> tuple[socket.socket, int]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
    except OSError as exc:
        listener.close()
        raise NativeIsolationError(f"cannot bind loopback probe listener: {exc}") from exc
    return listener, int(listener.getsockname()[1])


def _run_probe_command(
    wrapped_probe: Sequence[str],
    *,
    workspace: Path,
    cell_dir: Path,
    env: Mapping[str, str],
    timeout_sec: float,
    nonce: str,
    denied_paths: Sequence[Path],
) -> tuple[int | None, dict[str, Any] | None, str | None, float | None]:
    try:
        returncode, stdout, stderr, elapsed = _execute_probe_process(
            wrapped_probe,
            cwd=workspace,
            env=env,
            timeout_sec=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        _write_probe_logs(
            cell_dir,
            exc.stdout if isinstance(exc.stdout, bytes) else b"",
            exc.stderr if isinstance(exc.stderr, bytes) else b"",
        )
        return None, None, "probe_timeout", None
    except OSError as exc:
        _write_probe_logs(cell_dir, b"", str(exc).encode("utf-8"))
        raise NativeIsolationError(f"native isolation probe could not start: {exc}") from exc
    _write_probe_logs(cell_dir, stdout, stderr)
    parsed, failure = _probe_failure(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        nonce=nonce,
        denied_paths=denied_paths,
    )
    return returncode, parsed, failure, elapsed


def _wrapped_solver_command(
    *,
    grants: NativeIsolationGrants,
    spec: NativeSolverSpec,
    runtime: NativeRuntimeInfo,
    workspace: Path,
    policy_path: Path,
    policy_digest: str,
) -> tuple[str, ...]:
    solver_inner = [str(runtime.interpreter), "-I", "-S", "-B", str(spec.solver)]
    wrapped_solver = _build_native_command(
        solver_inner,
        grants=grants,
        workspace=workspace,
        policy_path=policy_path,
    )
    if policy_path.is_file():
        if _sha256_bytes(policy_path.read_bytes()) != policy_digest:
            raise NativeIsolationError("native isolation policy changed after probe")
    return tuple(wrapped_solver)


def run_native_isolation_probe(
    *,
    grants: NativeIsolationGrants,
    spec: NativeSolverSpec,
    runtime: NativeRuntimeInfo,
    workspace: Path,
    home: Path,
    cell_dir: Path,
    env: Mapping[str, str],
    timeout_sec: float,
    denied_paths: Sequence[Path],
) -> NativeCellIsolation:
    """Verify denied reads/network and allowed writes under the exact solver policy."""
    policy_path = cell_dir / "native_isolation.sb"
    nonce = os.urandom(16).hex()
    grants_digest = _digest_json(
        {
            "backend": grants.backend,
            "read": [str(path) for path in grants.read],
            "write": [str(path) for path in grants.write],
            "cwd": str(workspace),
        }
    )
    listener, port = _bind_probe_listener()
    try:
        probe_inner = [
            str(runtime.interpreter),
            "-I",
            "-S",
            "-B",
            "-c",
            _probe_source(
                nonce=nonce,
                denied_paths=denied_paths,
                port=port,
                workspace=workspace,
                home=home,
            ),
        ]
        wrapped_probe = _build_native_command(
            probe_inner,
            grants=grants,
            workspace=workspace,
            policy_path=policy_path,
        )
        policy_bytes = policy_path.read_bytes() if policy_path.is_file() else b""
        policy_digest = _sha256_bytes(policy_bytes) if policy_bytes else grants_digest
        probe_timeout = min(30.0, max(5.0, float(timeout_sec)))
        returncode, parsed, failure, elapsed = _run_probe_command(
            wrapped_probe,
            workspace=workspace,
            cell_dir=cell_dir,
            env=env,
            timeout_sec=probe_timeout,
            nonce=nonce,
            denied_paths=denied_paths,
        )
        record = _probe_record(
            grants=grants,
            runtime=runtime,
            spec=spec,
            nonce=nonce,
            denied_paths=denied_paths,
            grants_digest=grants_digest,
            policy_digest=policy_digest,
            parsed=parsed,
            returncode=returncode,
            elapsed=elapsed,
            failure=failure,
        )
        if failure is not None:
            _write_probe_record(cell_dir, record)
            raise NativeIsolationError(f"native isolation verification failed: {failure}")
        _, probe_digest = _write_probe_record(cell_dir, record)
        wrapped_solver = _wrapped_solver_command(
            grants=grants,
            spec=spec,
            runtime=runtime,
            workspace=workspace,
            policy_path=policy_path,
            policy_digest=policy_digest,
        )
        return NativeCellIsolation(
            solver_command=wrapped_solver,
            solver_sha256=spec.solver_sha256,
            backend=grants.backend,
            probe_record=record,
            probe_digest=probe_digest,
            policy_digest=policy_digest,
            grants_digest=grants_digest,
        )
    finally:
        listener.close()


def native_sandbox_launch_failure_in(stderr: bytes) -> bool:
    """Detect sandbox wrapper startup/apply failures, not solver code crashes."""
    text = stderr.decode("utf-8", errors="replace")
    return (
        "sandbox_apply:" in text
        or "sandbox-exec:" in text
        or text.startswith("bwrap:")
    )


def native_sandbox_violation_in(stderr: bytes) -> bool:
    """Detect a denied native sandbox operation surfaced by the solver."""
    text = stderr.decode("utf-8", errors="replace")
    return any(
        marker in text
        for marker in (
            "PermissionError",
            "Operation not permitted",
            "Read-only file system",
        )
    )
