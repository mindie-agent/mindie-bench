"""Offline MindIE-Agent compatible JSON exchange format checks."""

from __future__ import annotations

import json

import pytest

from mindie_bench.integrations.evolution_exchange import (
    BenchmarkSpec,
    CaseAssignment,
    CaseSpec,
    CaseVerdict,
    ResourceUsage,
    Submission,
    canonical_digest,
    case_digest,
    manifest_document,
    submission_digest,
    validate_exchange_manifest,
    validate_exchange_report,
    validate_exchange_submission,
    verdict_document,
)


def sample_exchange():
    spec = BenchmarkSpec(
        benchmark_id="evolution-dev",
        revision="1.0@test",
        dataset_digest=canonical_digest("dataset", {"tasks": ["t1"]}),
        evaluator_digest=canonical_digest("evaluator", {"judge": "cpu"}),
    )
    case = CaseSpec(
        task_id="t1",
        dataset_digest=spec.dataset_digest,
        source_digest=canonical_digest("task", {"t1": "source"}),
        scenario="cpu-replay",
        instructions="Fix the fixture bug.",
        required_metrics=(("reward", "ratio"),),
    )
    assignment = CaseAssignment(case=case, group_id="group-1", split="holdout", critical=False)
    return spec, case, assignment


def test_manifest_submission_and_verdict_round_trip():
    spec, case, assignment = sample_exchange()
    manifest = manifest_document(spec, (assignment,))
    assert set(manifest) == {"benchmark", "assignments"}
    assert set(manifest["assignments"][0]) == {"case", "group_id", "split", "critical"}
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    loaded = validate_exchange_manifest(spec, raw)
    assert loaded[0].case == case
    submission = Submission(
        observation_id=canonical_digest("obs", {"cell": "c1"}),
        attempt_id=1,
        version_id=canonical_digest("version", {"digest": "v1"}),
        environment_digest=canonical_digest("env", {"plan": "p"}),
        case_digest=case_digest(case),
        source_digest=case.source_digest,
        status="delivered",
        artifact_digest=canonical_digest("artifact", {"solution": "x"}),
    )
    artifact = json.dumps(
        {
            "observation_id": submission.observation_id,
            "attempt_id": submission.attempt_id,
            "version_id": submission.version_id,
            "environment_digest": submission.environment_digest,
            "case_digest": submission.case_digest,
            "source_digest": submission.source_digest,
            "status": submission.status,
            "artifact_digest": submission.artifact_digest,
        }
    ).encode()
    parsed = validate_exchange_submission(case, artifact)
    assert parsed == submission
    verdict = CaseVerdict(
        submission_digest=submission_digest(case, submission),
        status="passed",
        metrics=(("reward", "ratio", 1.0),),
        evaluation_cost=ResourceUsage(0.25, 0.0, 0),
        evidence_digest=canonical_digest("evidence", {"report": "r"}),
    )
    report = verdict_document(spec, case, submission, verdict)
    assert set(report) == {"evaluator_digest", "verdict"}
    assert report["evaluator_digest"] == spec.evaluator_digest
    report_raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    assert validate_exchange_report(spec, case, submission, report_raw) == verdict


def test_exchange_rejects_identity_drift_and_dishonest_non_delivery():
    spec, case, assignment = sample_exchange()
    raw = json.dumps(manifest_document(spec, (assignment,))).encode()
    wrong_spec = BenchmarkSpec(
        benchmark_id=spec.benchmark_id,
        revision=spec.revision,
        dataset_digest=spec.dataset_digest,
        evaluator_digest=canonical_digest("other", {"judge": "different"}),
    )
    with pytest.raises(ValueError, match="does not match"):
        validate_exchange_manifest(wrong_spec, raw)
    submission = Submission(
        observation_id=canonical_digest("obs", {"cell": "c1"}),
        attempt_id=1,
        version_id=canonical_digest("version", {"digest": "v1"}),
        environment_digest=canonical_digest("env", {"plan": "p"}),
        case_digest=case_digest(case),
        source_digest=case.source_digest,
        status="no_delivery",
        artifact_digest=None,
    )
    bad_verdict = CaseVerdict(
        submission_digest=submission_digest(case, submission),
        status="passed",
        metrics=(("reward", "ratio", 1.0),),
        evaluation_cost=ResourceUsage(0.1, 0.0, 0),
        evidence_digest=canonical_digest("evidence", {"report": "r"}),
    )
    with pytest.raises(ValueError, match="undelivered"):
        verdict_document(spec, case, submission, bad_verdict)
    failed_verdict = CaseVerdict(
        submission_digest=submission_digest(case, submission),
        status="failed",
        metrics=(),
        evaluation_cost=ResourceUsage(0.1, 0.0, 0),
        evidence_digest=canonical_digest("evidence", {"report": "r"}),
    )
    report = verdict_document(spec, case, submission, failed_verdict)
    validate_exchange_report(
        spec,
        case,
        submission,
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode(),
    )
    malformed_report = {
        "evaluator_digest": spec.evaluator_digest,
        "verdict": {
            **report["verdict"],
            "submission_digest": "0" * 64,
        },
    }
    with pytest.raises(ValueError, match="submission digest mismatch"):
        validate_exchange_report(
            spec,
            case,
            submission,
            json.dumps(malformed_report).encode(),
        )
