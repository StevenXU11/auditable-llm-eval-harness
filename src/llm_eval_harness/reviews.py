from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping


REVIEW_FIELDS = {
    "human_overall_label",
    "human_rationale",
    "corrected_rubric_route",
    "additional_error_tags",
    "rubric_candidate_text",
    "review_status",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode("utf-8")).hexdigest()


def review_trigger_reasons(
    *,
    case: Mapping[str, Any],
    routing: Mapping[str, Any],
    result_record: Mapping[str, Any],
    evidence: Mapping[str, Any],
    parsing_confidence_threshold: float = 0.70,
    judge_confidence_threshold: str = "medium",
) -> list[dict[str, str]]:
    reasons: list[dict[str, str]] = []

    def add(code: str, detail: str) -> None:
        if not any(item["code"] == code for item in reasons):
            reasons.append({"code": code, "detail": detail})

    metadata = case.get("parsing_metadata", case.get("parse_metadata", {}))
    parsing_confidence = metadata.get("confidence", case.get("parsing_confidence", 1.0)) if isinstance(metadata, Mapping) else 1.0
    if isinstance(parsing_confidence, (int, float)) and parsing_confidence < parsing_confidence_threshold:
        add("parsing_confidence_low", f"Parsing confidence {parsing_confidence:.4f} is below {parsing_confidence_threshold:.4f}.")
    if routing.get("routing_confidence", 0) < routing.get("confidence_threshold", 0.65):
        add("rubric_route_review", "Rubric routing fell back to the mandatory general rubric.")
    if routing.get("candidate_new_coverage_gap"):
        add("rubric_coverage_gap", "Published specialist rubrics may not cover this Case.")

    status = result_record.get("status")
    result = result_record.get("judge_result", {})
    confidence_rank = {"low": 0, "medium": 1, "high": 2}
    if isinstance(result, Mapping) and confidence_rank.get(str(result.get("confidence")), -1) < confidence_rank[judge_confidence_threshold]:
        add("judge_confidence_low", f"Judge confidence is {result.get('confidence')!r}.")
    if status != "success":
        error = result_record.get("error", {})
        add("provider_or_structure_fallback", f"Case ended with status {status!r}: {error.get('code', 'unknown')}.")
    provider = result_record.get("provider_metadata", {})
    if isinstance(provider, Mapping) and any(
        provider.get(key) for key in ("application_fallback", "quote_repair_applied", "structure_fallback")
    ):
        add("provider_or_structure_fallback", "A Provider or structural fallback affected interpretation reliability.")
    if isinstance(provider, Mapping) and provider.get("repeat_consistent") is False:
        add("judge_repeat_inconsistent", "Repeated Judge results were materially inconsistent.")

    coverage = evidence.get("coverage")
    needs_external = bool(evidence.get("required"))
    if needs_external and coverage in {None, "none", "missing", "failed"}:
        add("evidence_missing", "External Evidence was required but no usable coverage was available.")
    if evidence.get("conflict") or coverage == "conflicting":
        add("evidence_conflict", "Evidence contains a material conflict.")
    if evidence.get("failure_reason"):
        add("evidence_missing", f"Evidence resolution failed: {evidence['failure_reason']}.")
    if isinstance(result, Mapping) and result.get("rubric_change_candidate"):
        add("rubric_coverage_gap", "Judge proposed a Rubric Candidate for later governance.")
    return reasons


def build_review_queue_item(
    *,
    run_id: str,
    case: Mapping[str, Any],
    routing: Mapping[str, Any],
    result_record: Mapping[str, Any],
    evidence: Mapping[str, Any],
    trigger_reasons: list[Mapping[str, str]],
) -> dict[str, Any]:
    result = result_record.get("judge_result", {})
    return {
        "schema_version": "1.0",
        "review_id": f"review_{uuid.uuid4().hex}",
        "run_id": run_id,
        "case_id": str(case.get("case_id") or result_record.get("case_id") or ""),
        "created_at": utc_now(),
        "review_status": "pending",
        "trigger_reasons": [dict(item) for item in trigger_reasons],
        "routing": dict(routing),
        "evidence": dict(evidence),
        "case": dict(case),
        "automatic_result": dict(result) if isinstance(result, Mapping) else None,
        "automatic_result_sha256": canonical_sha256(result_record),
    }


def _acquire_lock(lock_path: Path, timeout_seconds: float = 5.0) -> int:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for review lock: {lock_path}")
            time.sleep(0.02)


def append_review_record(
    *,
    artifacts_root: str | Path,
    run_id: str,
    case_id: str,
    review: Mapping[str, Any],
    automatic_result_sha256: str,
    operator_id: str = "local-reviewer",
    submission_id: str | None = None,
) -> dict[str, Any]:
    """Append an idempotent human review without changing automatic results."""
    missing = sorted(REVIEW_FIELDS - set(review))
    if missing:
        raise ValueError(f"Review is missing fields: {missing}")
    if review.get("human_overall_label") not in {"pass", "partial", "fail", "unjudgeable", None}:
        raise ValueError("human_overall_label is invalid")
    if review.get("review_status") not in {"pending", "in_progress", "resolved", "dismissed"}:
        raise ValueError("review_status is invalid")
    if not isinstance(review.get("human_rationale"), str) or not review["human_rationale"].strip():
        raise ValueError("human_rationale must be non-empty")
    if not isinstance(automatic_result_sha256, str) or not re_full_sha256(automatic_result_sha256):
        raise ValueError("automatic_result_sha256 must be a lowercase SHA-256 digest")
    submission_id = submission_id or f"submission_{uuid.uuid4().hex}"
    record = {
        "schema_version": "1.0",
        "submission_id": submission_id,
        "submitted_at": utc_now(),
        "operator_id": operator_id or "local-reviewer",
        "run_id": run_id,
        "case_id": case_id,
        "automatic_result_sha256": automatic_result_sha256,
        **{field: review[field] for field in sorted(REVIEW_FIELDS)},
    }
    path = Path(artifacts_root).resolve() / "reviews" / run_id / "review_records.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_fd = _acquire_lock(lock_path)
    try:
        existing: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    value = json.loads(line)
                    if isinstance(value, dict):
                        existing.append(value)
        duplicate = next((item for item in existing if item.get("submission_id") == submission_id), None)
        if duplicate is not None:
            if canonical_sha256({k: v for k, v in duplicate.items() if k != "submitted_at"}) != canonical_sha256({k: v for k, v in record.items() if k != "submitted_at"}):
                raise ValueError("submission_id already exists with different content")
            return duplicate
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record
    finally:
        os.close(lock_fd)
        lock_path.unlink(missing_ok=True)


def re_full_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)
