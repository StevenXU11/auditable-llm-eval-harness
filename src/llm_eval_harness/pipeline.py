from __future__ import annotations

import inspect
import json
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

from .evidence import evidence_for_case
from .judge import apply_deterministic_decision_policy, normalize_judge_protocol, validate_judge_result
from .models import CaseSource
from .reviews import build_review_queue_item, review_trigger_reasons
from .routing import RubricRouter, RoutingConfig, canonical_sha256, load_rubric_registry


EvidenceResolverCallable = Callable[[CaseSource, Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class PipelineSummary:
    run_id: str
    output_dir: str
    total: int
    success: int
    provider_error: int
    validation_error: int
    skipped: int
    review_required: int
    results_path: str
    manifest_path: str
    review_queue_path: str
    evidence_snapshot_path: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_jsonl(path: Path, values: Sequence[Mapping[str, Any]]) -> None:
    """Atomically replace a JSONL current-state view."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path.name} line {line_number} is not an object")
        records.append(value)
    return records


def _dialogue(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        turns: list[str] = []
        for turn in value:
            if not isinstance(turn, Mapping):
                raise ValueError("Dialogue turns must be objects")
            role = str(turn.get("role") or "unknown")
            content = turn.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Dialogue turns require non-empty content")
            turns.append(f"{role}: {content.strip()}")
        return "\n".join(turns)
    raise ValueError("Case dialogue/context must be a string or a list of turns")


def _normalise_case(value: Mapping[str, Any], fallback_path: str = "") -> dict[str, Any]:
    case_id = value.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("Case requires a non-empty case_id")
    dialogue_value = value.get("dialogue", value.get("context", value.get("conversation")))
    dialogue = _dialogue(dialogue_value)
    target = value.get("response_under_evaluation", value.get("target_response"))
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"Case {case_id} has an empty response_under_evaluation")
    source = value.get("source", {})
    if not isinstance(source, Mapping):
        source = {}
    parsing = value.get("parsing_metadata", value.get("parse_metadata", value.get("parsing", {})))
    if not isinstance(parsing, Mapping):
        parsing = {}
    safe = {
        key: item
        for key, item in value.items()
        if key not in {"human_overall_label", "human_label", "human_reference", "gold_label", "expected_label"}
    }
    safe.update(
        {
            "case_id": case_id.strip(),
            "dialogue": dialogue,
            "response_under_evaluation": target.strip(),
            "source": dict(source) or {"path": fallback_path},
            "parsing_metadata": dict(parsing),
        }
    )
    return safe


def _load_case_file(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() in {".md", ".markdown"}:
        from .datasets import load_case_markdown

        return [_normalise_case(load_case_markdown(path).to_dict(), str(path.resolve()))]
    if path.suffix.casefold() == ".jsonl":
        return [_normalise_case(item, str(path.resolve())) for item in _read_jsonl(path)]
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return [_normalise_case(item, str(path.resolve())) for item in value]
    if isinstance(value, dict) and isinstance(value.get("cases"), list):
        return [_normalise_case(item, str(path.resolve())) for item in value["cases"]]
    if isinstance(value, dict):
        return [_normalise_case(value, str(path.resolve()))]
    raise ValueError(f"Unsupported Case JSON shape: {path}")


def load_pipeline_dataset(dataset: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a Dataset directory, Manifest, one Case dict, or a Case sequence."""
    manifest: dict[str, Any]
    cases: list[dict[str, Any]] = []
    if isinstance(dataset, (str, Path)):
        input_path = Path(dataset).resolve()
        manifest_path = input_path / "manifest.json" if input_path.is_dir() else input_path
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Dataset Manifest does not exist: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Dataset Manifest must be an object")
        base = manifest_path.parent
        entries = manifest.get("cases", manifest.get("case_list", []))
        if isinstance(entries, Mapping):
            entries = list(entries.values())
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, Mapping) and any(key in entry for key in ("dialogue", "context", "conversation")):
                    cases.append(_normalise_case(entry, str(manifest_path)))
                    continue
                relative = entry.get("path") if isinstance(entry, Mapping) else entry
                if isinstance(relative, str):
                    case_path = (base / relative).resolve()
                    cases.extend(_load_case_file(case_path))
        if not cases and input_path.is_dir():
            for case_path in sorted((input_path / "cases").glob("*.json")):
                cases.extend(_load_case_file(case_path))
    elif isinstance(dataset, Mapping):
        if isinstance(dataset.get("cases"), list):
            manifest = {key: value for key, value in dataset.items() if key != "cases"}
            cases = [_normalise_case(item) for item in dataset["cases"]]
        else:
            manifest = {"dataset_id": "inline_dataset", "version": "1.0", "schema_version": "1.0"}
            cases = [_normalise_case(dataset)]
    elif isinstance(dataset, Sequence):
        manifest = {"dataset_id": "inline_dataset", "version": "1.0", "schema_version": "1.0"}
        cases = [_normalise_case(item) for item in dataset]
    else:
        raise TypeError("dataset must be a directory, Manifest, Case dict, or Case sequence")
    if not cases:
        raise ValueError("Dataset contains no valid Case records")
    case_ids = [case["case_id"] for case in cases]
    if len(case_ids) != len(set(case_ids)):
        duplicates = sorted({case_id for case_id in case_ids if case_ids.count(case_id) > 1})
        raise ValueError(f"Dataset contains duplicate Case IDs: {duplicates}")
    cases.sort(key=lambda item: item["case_id"])
    return manifest, cases


def _case_source(case: Mapping[str, Any]) -> CaseSource:
    source = case.get("source", {})
    pages = source.get("pages", source.get("source_pages", [])) if isinstance(source, Mapping) else []
    if isinstance(pages, int):
        pages = [pages]
    return CaseSource(
        case_id=str(case["case_id"]),
        path=str(source.get("path", "")) if isinstance(source, Mapping) else "",
        source_pages=[int(page) for page in pages if isinstance(page, int)],
        dialogue=str(case["dialogue"]),
        target_response=str(case["response_under_evaluation"]),
    )


def _requires_external_evidence(case: Mapping[str, Any], route: Mapping[str, Any]) -> bool:
    explicit = case.get("requires_external_evidence")
    if isinstance(explicit, bool):
        return explicit
    categories = {item.get("category") for item in route.get("candidate_categories", [])}
    return bool(categories & {"external_factual", "temporal_reasoning", "policy_and_simulation"})


def _normalise_evidence(case_id: str, required: bool, raw: Mapping[str, Any] | None, failure: str | None = None) -> dict[str, Any]:
    raw = dict(raw or {})
    raw_sources = raw.get("sources", [])
    if isinstance(raw_sources, Mapping):
        raw_sources = list(raw_sources.values())
    sources: list[dict[str, Any]] = []
    for source in raw_sources if isinstance(raw_sources, list) else []:
        if not isinstance(source, Mapping):
            continue
        quote = source.get("verbatim_quotes", source.get("quotes", source.get("quote", [])))
        if isinstance(quote, str):
            quote = [quote]
        sources.append(
            {
                "url": source.get("url"),
                "accessed_at": source.get("accessed_at", source.get("fetched_at")),
                "content_sha256": source.get("content_sha256"),
                "verbatim_quotes": quote if isinstance(quote, list) else [],
                "temporal_applicability": source.get("temporal_applicability", "unknown"),
                "failure_reason": source.get("failure_reason"),
            }
        )
    coverage = raw.get("coverage")
    if not required:
        coverage = "not_required"
    elif coverage is None:
        coverage = "none" if failure or not sources else "partial"
    return {
        "case_id": case_id,
        "required": required,
        "coverage": coverage,
        "conflict": bool(raw.get("conflict", coverage == "conflicting")),
        "claims": raw.get("claims", []) if isinstance(raw.get("claims", []), list) else [],
        "sources": sources,
        "failure_reason": failure or raw.get("failure_reason"),
    }


def _build_evidence_snapshot(
    *,
    run_id: str,
    cases: list[dict[str, Any]],
    routes: Mapping[str, Mapping[str, Any]],
    evidence_mode: str,
    evidence_resolver: EvidenceResolverCallable | None,
    frozen_evidence: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if evidence_mode not in {"run_snapshot", "frozen_benchmark"}:
        raise ValueError("evidence_mode must be run_snapshot or frozen_benchmark")
    if evidence_mode == "frozen_benchmark" and (
        not isinstance(frozen_evidence, Mapping) or frozen_evidence.get("status") != "frozen"
    ):
        raise ValueError("frozen_benchmark mode requires an explicitly frozen Evidence Bundle")
    evidence_cases: dict[str, Any] = {}
    for case in cases:
        case_id = case["case_id"]
        required = _requires_external_evidence(case, routes[case_id])
        if evidence_mode == "frozen_benchmark":
            raw = evidence_for_case(dict(frozen_evidence or {}), case_id)
            evidence_cases[case_id] = _normalise_evidence(case_id, required, raw)
            continue
        if not required:
            evidence_cases[case_id] = _normalise_evidence(case_id, False, None)
            continue
        if evidence_resolver is None:
            evidence_cases[case_id] = _normalise_evidence(case_id, True, None, "evidence_resolver_not_configured")
            continue
        try:
            raw = evidence_resolver(_case_source(case), case)
            if not isinstance(raw, Mapping):
                raise TypeError("Evidence resolver returned a non-object")
            evidence_cases[case_id] = _normalise_evidence(case_id, True, raw)
        except Exception as exc:
            evidence_cases[case_id] = _normalise_evidence(case_id, True, None, f"{type(exc).__name__}: {exc}")
    return {
        "schema_version": "1.0",
        "snapshot_id": f"{run_id}_evidence_snapshot",
        "run_id": run_id,
        "mode": evidence_mode,
        "immutable": True,
        "created_at": utc_now(),
        "cases": evidence_cases,
    }


def _call_judge(judge: Callable[..., Any], case: CaseSource, rubric: Mapping[str, Any], evidence: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    parameters = inspect.signature(judge).parameters
    returned = judge(case, dict(rubric), dict(evidence)) if len(parameters) >= 3 else judge(case, dict(rubric))
    if isinstance(returned, tuple) and len(returned) == 2:
        result, metadata = returned
    else:
        result, metadata = returned, {}
    if not isinstance(result, dict) or not isinstance(metadata, dict):
        raise TypeError("Judge must return a result object or (result, metadata)")
    return result, metadata


def _write_report(path: Path, manifest: Mapping[str, Any], records: list[Mapping[str, Any]]) -> None:
    latest = {record["case_id"]: record for record in records if isinstance(record.get("case_id"), str)}
    lines = [
        f"# Pipeline Run {manifest['run_id']}",
        "",
        f"- Status: `{manifest['run_status']}`",
        f"- Evidence mode: `{manifest['evidence']['mode']}`",
        f"- Routing threshold: `{manifest['routing']['confidence_threshold']}`",
        f"- Success: `{manifest['counts']['success']}/{manifest['counts']['total']}`",
        f"- Review required: `{manifest['counts']['review_required']}`",
        "",
        "| Case | Status | Overall | Severity | Confidence |",
        "|---|---|---|---|---|",
    ]
    for case_id, record in sorted(latest.items()):
        result = record.get("judge_result", {})
        lines.append(
            f"| {case_id} | {record.get('status')} | {result.get('overall_label', '')} | "
            f"{result.get('severity', '')} | {result.get('confidence', '')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(
    *,
    dataset: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    rubric_registry: str | Path | Mapping[str, Any],
    judge: Callable[..., Any],
    output_dir: str | Path,
    run_id: str | None = None,
    route_confidence_threshold: float = 0.65,
    parsing_confidence_threshold: float = 0.70,
    judge_confidence_threshold: str = "medium",
    evidence_mode: str = "run_snapshot",
    evidence_resolver: EvidenceResolverCallable | None = None,
    frozen_evidence: Mapping[str, Any] | None = None,
    judge_provider: str = "mock",
    judge_model: str = "mock-judge",
    resume: bool = True,
) -> PipelineSummary:
    """Run routing, Evidence, Judge, aggregation, persistence, report, and review queue."""
    dataset_manifest, cases = load_pipeline_dataset(dataset)
    registry = load_rubric_registry(rubric_registry) if isinstance(rubric_registry, (str, Path)) else dict(rubric_registry)
    router = RubricRouter(registry, RoutingConfig(route_confidence_threshold))
    routes = {case["case_id"]: router.route(case) for case in cases}
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    results_path = output / "results.jsonl"
    routes_path = output / "rubric_routes.jsonl"
    snapshot_path = output / "evidence_snapshot.json"
    review_queue_path = output / "review_queue.jsonl"
    attempt_history_path = output / "attempt_history.jsonl"
    report_path = output / "report.md"
    active_run_id = run_id or f"pipeline_{uuid.uuid4().hex}"
    dataset_hash = canonical_sha256(cases)
    registry_hash = canonical_sha256(registry)
    config_hash = canonical_sha256(
        {
            "dataset_sha256": dataset_hash,
            "rubric_registry_sha256": registry_hash,
            "route_confidence_threshold": route_confidence_threshold,
            "parsing_confidence_threshold": parsing_confidence_threshold,
            "judge_confidence_threshold": judge_confidence_threshold,
            "evidence_mode": evidence_mode,
            "judge_provider": judge_provider,
            "judge_model": judge_model,
        }
    )
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        active_run_id = str(manifest.get("run_id") or "")
        if not resume:
            raise FileExistsError("Run directory already exists; choose a new output_dir or enable resume")
        if run_id is not None and run_id != active_run_id:
            raise ValueError("Requested run_id differs from the existing Run")
        if manifest.get("configuration_sha256") != config_hash:
            raise ValueError("Pipeline resume configuration drift")
    else:
        manifest = {
            "schema_version": "2.0",
            "run_id": active_run_id,
            "run_status": "running",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "finished_at": None,
            "configuration_sha256": config_hash,
            "dataset": {
                "id": dataset_manifest.get("dataset_id", "dataset"),
                "version": dataset_manifest.get("version", "unknown"),
                "sha256": dataset_hash,
                "case_ids": [case["case_id"] for case in cases],
            },
            "rubric_registry": {"version": registry.get("version"), "sha256": registry_hash},
            "routing": {"confidence_threshold": route_confidence_threshold, "routes_jsonl": routes_path.name},
            "evidence": {"mode": evidence_mode, "snapshot_json": snapshot_path.name, "snapshot_sha256": None},
            "judge": {"provider": judge_provider, "model": judge_model, "confidence_threshold": judge_confidence_threshold},
            "artifacts": {
                "results_jsonl": results_path.name,
                "attempt_history_jsonl": attempt_history_path.name,
                "review_queue_jsonl": review_queue_path.name,
                "report_markdown": report_path.name,
            },
            "counts": {"total": len(cases), "success": 0, "provider_error": 0, "validation_error": 0, "skipped": 0, "review_required": 0},
            "warnings": [],
        }
        _write_json(manifest_path, manifest)

    routes_bytes = "".join(json.dumps(routes[case_id], ensure_ascii=False, separators=(",", ":")) + "\n" for case_id in sorted(routes)).encode("utf-8")
    if routes_path.exists() and routes_path.read_bytes() != routes_bytes:
        raise ValueError("Stored Rubric routes differ from the current deterministic routes")
    if not routes_path.exists():
        routes_path.write_bytes(routes_bytes)

    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if snapshot.get("run_id") != active_run_id or snapshot.get("mode") != evidence_mode:
            raise ValueError("Stored Evidence Snapshot belongs to a different Run or mode")
    else:
        snapshot = _build_evidence_snapshot(
            run_id=active_run_id,
            cases=cases,
            routes=routes,
            evidence_mode=evidence_mode,
            evidence_resolver=evidence_resolver,
            frozen_evidence=frozen_evidence,
        )
        _write_json(snapshot_path, snapshot)
    snapshot_hash = sha256(snapshot_path.read_bytes()).hexdigest()
    stored_snapshot_hash = manifest.get("evidence", {}).get("snapshot_sha256")
    if stored_snapshot_hash not in {None, snapshot_hash}:
        raise ValueError("Run Evidence Snapshot hash drift")
    manifest["evidence"]["snapshot_sha256"] = snapshot_hash

    existing = _read_jsonl(results_path)
    # Older Runs used results.jsonl as an append-only attempt log. Migrate that
    # history once, while keeping results.jsonl as the one-record-per-Case fact
    # source expected by reports and downstream users.
    if existing and not attempt_history_path.exists():
        _write_jsonl(attempt_history_path, existing)
    completed = {
        record["case_id"] for record in existing
        if record.get("run_id") == active_run_id and record.get("status") == "success"
    }
    skipped = 0
    for case in cases:
        case_id = case["case_id"]
        if resume and case_id in completed:
            skipped += 1
            continue
        started_at = utc_now()
        timer = time.monotonic()
        evidence = snapshot["cases"][case_id]
        provider_metadata: dict[str, Any] = {}
        try:
            source = _case_source(case)
            rubric = router.combined_rubric(routes[case_id])
            raw_result, provider_metadata = _call_judge(judge, source, rubric, evidence)
            if provider_metadata.get("pipeline_result_prevalidated") is True:
                result = raw_result
            else:
                normalized_result, normalizations = normalize_judge_protocol(raw_result, source)
                if normalizations:
                    provider_metadata["protocol_normalizations"] = normalizations
                result, adjustments = apply_deterministic_decision_policy(normalized_result, source, rubric, evidence)
                if adjustments:
                    provider_metadata["decision_policy_adjustments"] = adjustments
            issues = validate_judge_result(result, source, evidence)
            if issues:
                status = "validation_error"
                record_result = None
                error = {"kind": "validation_error", "code": "JUDGE_RESULT_INVALID", "message": "Judge result validation failed.", "validation_issues": issues}
            else:
                status = "success"
                record_result = result
                error = None
        except Exception as exc:
            status = "provider_error"
            record_result = None
            error = {"kind": "provider_error", "code": type(exc).__name__.upper(), "message": str(exc), "retryable": True}
        record: dict[str, Any] = {
            "schema_version": "1.0",
            "run_id": active_run_id,
            "case_id": case_id,
            "status": status,
            "attempt_count": 1 + sum(item.get("case_id") == case_id for item in existing),
            "started_at": started_at,
            "finished_at": utc_now(),
            "duration_ms": max(0, round((time.monotonic() - timer) * 1000)),
            "routing": routes[case_id],
            "evidence_snapshot_sha256": snapshot_hash,
            "provider_metadata": provider_metadata,
        }
        if record_result is not None:
            record["judge_result"] = record_result
        if error is not None:
            record["error"] = error
        _append_jsonl(attempt_history_path, record)
        existing = [item for item in existing if item.get("case_id") != case_id]
        existing.append(record)
        _write_jsonl(results_path, sorted(existing, key=lambda item: str(item.get("case_id", ""))))
        reasons = review_trigger_reasons(
            case=case,
            routing=routes[case_id],
            result_record=record,
            evidence=evidence,
            parsing_confidence_threshold=parsing_confidence_threshold,
            judge_confidence_threshold=judge_confidence_threshold,
        )
        queue = [item for item in _read_jsonl(review_queue_path) if item.get("case_id") != case_id]
        if reasons:
            queue.append(
                build_review_queue_item(
                    run_id=active_run_id,
                    case=case,
                    routing=routes[case_id],
                    result_record=record,
                    evidence=evidence,
                    trigger_reasons=reasons,
                )
            )
        _write_jsonl(review_queue_path, sorted(queue, key=lambda item: str(item.get("case_id", ""))))

    latest = {record["case_id"]: record for record in existing if record.get("run_id") == active_run_id}
    counts = {
        "total": len(cases),
        "success": sum(item.get("status") == "success" for item in latest.values()),
        "provider_error": sum(item.get("status") == "provider_error" for item in latest.values()),
        "validation_error": sum(item.get("status") == "validation_error" for item in latest.values()),
        "skipped": skipped,
        "review_required": len({item.get("case_id") for item in _read_jsonl(review_queue_path)}),
    }
    manifest["counts"] = counts
    manifest["run_status"] = "completed_with_errors" if counts["provider_error"] or counts["validation_error"] else "completed"
    manifest["updated_at"] = utc_now()
    manifest["finished_at"] = manifest["updated_at"]
    manifest["artifacts"]["results_sha256"] = sha256(results_path.read_bytes()).hexdigest()
    _write_json(manifest_path, manifest)
    _write_report(report_path, manifest, existing)
    return PipelineSummary(
        run_id=active_run_id,
        output_dir=str(output),
        results_path=str(results_path),
        manifest_path=str(manifest_path),
        review_queue_path=str(review_queue_path),
        evidence_snapshot_path=str(snapshot_path),
        **counts,
    )


def summary_dict(summary: PipelineSummary) -> dict[str, Any]:
    return asdict(summary)
