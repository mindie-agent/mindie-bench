"""Appendix A service-90 development task controls and observable replay."""

from __future__ import annotations

import copy
import json
import random
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmarks/engineering/field/service-90"


def load(name: str):
    return runpy.run_path(str(TASK / f"{name}.py"))


def test_service90_controls_and_counterexample():
    judge = load("judge")
    fixed = judge["cases"]()
    rng = random.Random(9847)
    keys = rng.sample(range(1 << 31), 24)
    holdout = [judge["_trace"](key) for key in keys]
    assert holdout == [judge["_trace"](key) for key in keys]
    assert len({json.dumps(case, sort_keys=True) for case in fixed + holdout}) == len(fixed) + 24
    solvers = {
        arm: load(arm)["solve"]
        for arm in ("public/solution", "gold", "equivalent", "partial", "wrong")
    }
    for batch in (fixed, holdout):
        passed = {arm: 0 for arm in solvers}
        different = 0
        for case in batch:
            outputs = {}
            for arm, solve in solvers.items():
                result = solve(copy.deepcopy(case))
                result = json.loads(json.dumps(result, allow_nan=False))
                verdict = judge["verify"](case, result)
                assert type(verdict) is bool
                passed[arm] += verdict
                outputs[arm] = result
            different += outputs["gold"] != outputs["equivalent"]
            for malformed in (True, "ok", {"reward": 1.0}, [None]):
                assert judge["verify"](case, malformed) is False
        assert passed["gold"] == passed["equivalent"] == len(batch)
        for arm in ("public/solution", "partial", "wrong"):
            assert passed[arm] < len(batch), (arm, passed)
        if batch is fixed:
            assert 0 < passed["partial"] < len(batch)
        assert different > 0


def test_service90_cross_page_discontiguous_write_is_rejected():
    judge = load("judge")
    case = judge["cases"]()[0]
    reference = load("gold")["solve"](copy.deepcopy(case))
    assert judge["verify"](case, reference) is True
    # First token right, second page wrongly treated as contiguous from start page.
    tampered = copy.deepcopy(reference)
    tampered["writes"][-1]["page"] = tampered["writes"][0]["page"] + 1
    assert judge["verify"](case, tampered) is False
    bad_queue = copy.deepcopy(reference)
    bad_queue["queue"] = list(reversed(case["queue"]))
    assert judge["verify"](case, bad_queue) is False


def test_service90_public_replay_stands_alone(tmp_path: Path):
    service = shutil.copytree(TASK / "public", tmp_path / "incident")
    records = json.loads((service / "traffic.json").read_text(encoding="utf-8"))
    assert len(records) == 5
    assert len({record["id"] for record in records}) == len(records)

    def replay(*args, inputs=None):
        proc = subprocess.run(
            [sys.executable, "-E", "-B", "service.py", *args],
            cwd=service,
            text=True,
            input=inputs,
            capture_output=True,
            check=True,
            timeout=10,
        )
        return [json.loads(line) for line in proc.stdout.splitlines()]

    live = replay()
    assert [row["id"] for row in live] == [row["id"] for row in records]
    assert live[::-1] == replay("--stdin", inputs=json.dumps(records[::-1]))
    judge = load("judge")
    assert all(record["input"] not in judge["cases"]() for record in records)
    baseline = load("public/solution")["solve"]
    verdicts = [
        judge["verify"](record["input"], baseline(copy.deepcopy(record["input"])))
        for record in records
    ]
    assert any(verdicts) and not all(verdicts)
    assert any(row["current_mapping"] != row["recorded_trace"] for row in live)
    for arm in ("gold", "equivalent"):
        fix = load(arm)["solve"]
        assert all(
            judge["verify"](record["input"], fix(copy.deepcopy(record["input"])))
            for record in records
        )
        shutil.copyfile(TASK / f"{arm}.py", service / "solution.py")
        patched = replay()
        for left, right in zip(patched, live, strict=True):
            assert {**left, "current_mapping": None} == {
                **right,
                "current_mapping": None,
            }
        assert any(
            left["current_mapping"] != right["current_mapping"]
            for left, right in zip(patched, live, strict=True)
        )


def test_service90_is_development_only_not_formal_acceptance():
    acceptance = (ROOT / "benchmarks/engineering/acceptance.toml").read_text(encoding="utf-8")
    assert "service-90" not in acceptance
    assert "service-90" not in (ROOT / "benchmarks/engineering/field/evidence.json").read_text(
        encoding="utf-8"
    )
    source = (TASK / "SOURCE.md").read_text(encoding="utf-8")
    assert "not in" in source and "acceptance.toml" in source


def test_service90_malformed_queue_is_rejected_without_crashing():
    judge = load("judge")
    case = judge["cases"]()[0]
    malformed = {
        "pool": case["pool"],
        "queue": [case["queue"][0], 1],
        "requests": case["requests"],
    }
    prediction = {"queue": malformed["queue"], "writes": []}
    assert judge["verify"](malformed, prediction) is False
    assert judge["verify"](malformed, None) is True
