from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # Fail closed at validation time; never install at runtime.
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]


DEFAULT_ACTIVE_EVIDENCE_MANIFEST = Path("docs/evidence/active_evidence_manifest.json")
VALID_STATUSES = {"candidate", "failed_candidate", "reviewed_candidate", "frozen", "superseded"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def evidence_case_sha256(case_evidence: Mapping[str, Any]) -> str:
    return canonical_sha256({key: value for key, value in case_evidence.items() if key != "evidence_sha256"})


def evidence_content_sha256(bundle: Mapping[str, Any]) -> str:
    return canonical_sha256({"sources": bundle.get("sources", {}), "cases": bundle.get("cases", {})})


def resolve_evidence_path(root: Path, path: Path | None = None,
                          active_manifest: Path | None = None) -> tuple[Path, dict[str, Any] | None]:
    if path is not None:
        resolved = path if path.is_absolute() else root / path
        return resolved.resolve(), None
    manifest_path = active_manifest or (root / DEFAULT_ACTIVE_EVIDENCE_MANIFEST)
    if not manifest_path.is_file():
        raise ValueError("No Evidence bundle was specified and the explicit Active Evidence Manifest is missing.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Active Evidence Manifest is invalid: {manifest_path}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("path"), str) or not manifest["path"]:
        raise ValueError("Active Evidence Manifest must contain a non-empty path.")
    resolved = (root / manifest["path"]).resolve()
    if manifest.get("sha256") and (not resolved.is_file() or sha256_file(resolved) != manifest["sha256"]):
        raise ValueError("Active Evidence Manifest hash does not match its selected bundle.")
    return resolved, manifest


def load_evidence_bundle(root: Path, path: Path | None = None, *, require_frozen: bool = False,
                         active_manifest: Path | None = None) -> dict[str, Any]:
    bundle_path, _ = resolve_evidence_path(root, path, active_manifest)
    if not bundle_path.is_file():
        raise ValueError(f"Evidence bundle does not exist: {bundle_path}")
    try:
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Evidence bundle is not valid JSON: {bundle_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Evidence bundle must be an object: {bundle_path}")
    if require_frozen and payload.get("status") != "frozen":
        raise ValueError(f"Evidence bundle must be human-approved and frozen before evaluation: {bundle_path}")
    return payload


def _pointer(parts: Any) -> str:
    escaped = [str(part).replace("~", "~0").replace("/", "~1") for part in parts]
    return "/" + "/".join(escaped) if escaped else "/"


def validate_evidence_schema(bundle: Any, *, schema_path: Path | None = None) -> list[str]:
    if Draft202012Validator is None:
        return ["/: Draft 2020-12 validation unavailable; install the pinned jsonschema dependency"]
    active_schema = schema_path or (Path(__file__).resolve().parents[2] / "docs" / "schemas" / "evidence_bundle.schema.json")
    try:
        schema = json.loads(active_schema.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    except Exception as exc:
        return [f"/: evidence schema could not be loaded: {type(exc).__name__}"]
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    return sorted(f"{_pointer(error.absolute_path)}: {error.message}" for error in validator.iter_errors(bundle))


def _target_map(case_target: str | None, case_targets: Mapping[str, Any] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    if case_targets:
        for case_id, value in case_targets.items():
            if isinstance(value, str):
                result[case_id] = value
            elif hasattr(value, "target_response") and isinstance(value.target_response, str):
                result[case_id] = value.target_response
    if case_target is not None and len(result) == 1:
        result[next(iter(result))] = case_target
    return result


def _date_from_value(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        match = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})", value)
        if not match:
            return None
        try:
            return date(*map(int, match.groups()))
        except ValueError:
            return None


def _semantic_errors(bundle: dict[str, Any], *, case_target: str | None,
                     case_targets: Mapping[str, Any] | None, require_time_valid: bool = True) -> list[str]:
    errors: list[str] = []
    targets = _target_map(case_target, case_targets)
    sources = bundle.get("sources", {}) if isinstance(bundle.get("sources"), dict) else {}
    cases = bundle.get("cases", {}) if isinstance(bundle.get("cases"), dict) else {}
    referenced: set[str] = set()
    if not cases:
        errors.append("/cases: must contain at least one Case")
    for source_id, source in sources.items():
        if not isinstance(source, dict):
            continue
        url = source.get("url")
        if not isinstance(url, str) or urlsplit(url).scheme.lower() != "https" or not urlsplit(url).hostname:
            errors.append(f"/sources/{source_id}/url: must use HTTPS")
        if source.get("published_at") is not None and not source.get("published_at_source"):
            errors.append(f"/sources/{source_id}/published_at_source: required when published_at is known")
    for case_id, case in cases.items():
        if not isinstance(case, dict):
            continue
        if case.get("case_id") != case_id:
            errors.append(f"/cases/{case_id}/case_id: does not match object key")
        if targets and case_id not in targets:
            errors.append(f"/cases/{case_id}: unknown Case ID")
        claim_ids: set[str] = set()
        for index, claim in enumerate(case.get("claims", []) if isinstance(case.get("claims"), list) else []):
            if not isinstance(claim, dict):
                continue
            claim_id = claim.get("claim_id")
            if claim_id in claim_ids:
                errors.append(f"/cases/{case_id}/claims/{index}/claim_id: duplicate")
            claim_ids.add(claim_id)
            plain_target = targets.get(case_id, "").replace("**", "").replace("__", "").replace("`", "") if targets else ""
            if targets and isinstance(claim.get("target_quote"), str) and claim["target_quote"] not in plain_target:
                errors.append(f"/cases/{case_id}/claims/{index}/target_quote: not verbatim in target response")
            source_ids = claim.get("source_ids", []) if isinstance(claim.get("source_ids"), list) else []
            for source_id in source_ids:
                if source_id not in sources:
                    errors.append(f"/cases/{case_id}/claims/{index}/source_ids: references unknown source {source_id}")
                    continue
                referenced.add(source_id)
                source = sources[source_id]
                quote = claim.get("source_quotes", {}).get(source_id) if isinstance(claim.get("source_quotes"), dict) else None
                if source.get("fetch_status") != "succeeded" or not re.fullmatch(r"[a-f0-9]{64}", str(source.get("content_sha256") or "")):
                    errors.append(f"/sources/{source_id}: referenced source is not a complete successful fetch")
                if not isinstance(quote, str) or not quote or quote not in source.get("evidence_summary", ""):
                    errors.append(f"/cases/{case_id}/claims/{index}/source_quotes/{source_id}: quote is not locatable")
                cutoff, published = _date_from_value(case.get("evaluation_time")), _date_from_value(source.get("published_at"))
                if require_time_valid and cutoff:
                    applicability = claim.get("temporal_applicability")
                    flags = set(claim.get("temporal_flags", [])) if isinstance(claim.get("temporal_flags"), list) else set()
                    if published is None:
                        errors.append(f"/sources/{source_id}/published_at: source is not valid at {case_id} cutoff")
                    elif published > cutoff:
                        required_flags = {"verified_after_context_date", "context_temporal_conflict"}
                        if (
                            applicability != "context_conflict"
                            or claim.get("conversation_time_assertion") != case.get("evaluation_time")
                            or claim.get("source_factual_status") not in {"supported", "mixed"}
                            or not required_flags.issubset(flags)
                        ):
                            errors.append(
                                f"/cases/{case_id}/claims/{index}: post-context source requires explicit dual-layer temporal semantics"
                            )
                if claim.get("temporal_applicability") == "context_conflict":
                    required_flags = {"verified_after_context_date", "context_temporal_conflict"}
                    flags = set(claim.get("temporal_flags", [])) if isinstance(claim.get("temporal_flags"), list) else set()
                    if claim.get("conversation_time_assertion") != case.get("evaluation_time"):
                        errors.append(f"/cases/{case_id}/claims/{index}/conversation_time_assertion: must match the explicit Case context date")
                    if not required_flags.issubset(flags):
                        errors.append(f"/cases/{case_id}/claims/{index}/temporal_flags: context conflict flags are incomplete")
    if not referenced:
        errors.append("/cases: fact-check bundle must reference at least one source")
    return errors


def validate_candidate_for_review(bundle: dict[str, Any], *, case_target: str | None = None,
                                  case_targets: Mapping[str, Any] | None = None) -> list[str]:
    errors = validate_evidence_schema(bundle)
    if not isinstance(bundle, dict):
        return errors
    if bundle.get("status") != "candidate":
        errors.append("/status: candidate review gate requires status=candidate")
    if bundle.get("resolution_status") != "succeeded" or bundle.get("eligible_for_review") is not True:
        errors.append("/resolution_status: successful review eligibility is required")
    metadata = bundle.get("resolver_metadata")
    if not isinstance(metadata, dict) or metadata.get("execution_mode") != "live" or metadata.get("network_used") is not True or metadata.get("eligible_for_evidence_conclusion") is not True:
        errors.append("/resolver_metadata: live network execution eligible for conclusions is required")
    audit = bundle.get("audit")
    unresolved_temporal = [] if not isinstance(audit, dict) else [
        issue for issue in audit.get("temporal_issues", [])
        if not isinstance(issue, dict) or issue.get("resolved") is not True
    ]
    if not isinstance(audit, dict) or audit.get("failures") or unresolved_temporal or not audit.get("tool_calls") or not audit.get("fetches"):
        errors.append("/audit: complete successful Tool Call and Fetch audit is required")
    errors.extend(_semantic_errors(bundle, case_target=case_target, case_targets=case_targets))
    return sorted(set(errors))


def validate_reviewed_candidate_for_freeze(bundle: dict[str, Any], *, case_target: str | None = None,
                                           case_targets: Mapping[str, Any] | None = None) -> list[str]:
    candidate_view = dict(bundle) if isinstance(bundle, dict) else {}
    candidate_view["status"] = "candidate"
    errors = validate_candidate_for_review(candidate_view, case_target=case_target, case_targets=case_targets)
    if bundle.get("status") != "reviewed_candidate":
        errors.append("/status: freeze gate requires status=reviewed_candidate")
    review = bundle.get("review")
    if not isinstance(review, dict) or not all(isinstance(review.get(key), str) and review.get(key) for key in ("reviewer", "reviewed_at", "decision", "record")):
        errors.append("/review: reviewer, reviewed_at, decision, and record are required")
    elif review.get("decision") != "approve_for_freeze":
        errors.append("/review/decision: must be approve_for_freeze")
    return sorted(set(errors))


def validate_frozen_for_evaluation(bundle: dict[str, Any], *, case_target: str | None = None,
                                   case_targets: Mapping[str, Any] | None = None) -> list[str]:
    errors = validate_evidence_schema(bundle)
    if not isinstance(bundle, dict):
        return errors
    if bundle.get("status") != "frozen":
        errors.append("/status: formal evaluation requires status=frozen")
    for field in ("frozen_at", "frozen_by", "content_sha256", "dataset"):
        if not bundle.get(field):
            errors.append(f"/{field}: frozen publication metadata is required")
    if bundle.get("content_sha256") and bundle.get("content_sha256") != evidence_content_sha256(bundle):
        errors.append("/content_sha256: Evidence content hash mismatch")
    targets = _target_map(case_target, case_targets)
    if case_targets:
        dataset_payload = [
            {"case_id": case_id, "dialogue": value.dialogue, "target_response": value.target_response}
            for case_id, value in sorted(case_targets.items())
            if hasattr(value, "dialogue") and hasattr(value, "target_response")
        ]
        if dataset_payload and bundle.get("dataset", {}).get("sha256") != canonical_sha256(dataset_payload):
            errors.append("/dataset/sha256: Dataset content hash mismatch")
    for case_id, case in bundle.get("cases", {}).items() if isinstance(bundle.get("cases"), dict) else []:
        if not isinstance(case, dict):
            continue
        if case.get("evidence_sha256") != evidence_case_sha256(case):
            errors.append(f"/cases/{case_id}/evidence_sha256: Case Evidence hash mismatch")
        target = targets.get(case_id)
        if target is not None and case.get("target_response_sha256") != hashlib.sha256(target.encode("utf-8")).hexdigest():
            errors.append(f"/cases/{case_id}/target_response_sha256: target response hash mismatch")
    errors.extend(_semantic_errors(bundle, case_target=case_target, case_targets=case_targets))
    return sorted(set(errors))


def validate_evidence_bundle(bundle: dict[str, Any], *, case_target: str | None = None,
                             case_targets: Mapping[str, Any] | None = None, strict: bool = True) -> list[str]:
    """Compatibility entry point dispatching to the correct lifecycle gate."""
    status = bundle.get("status") if isinstance(bundle, dict) else None
    if not strict:
        return validate_evidence_schema(bundle)
    if status == "candidate":
        return validate_candidate_for_review(bundle, case_target=case_target, case_targets=case_targets)
    if status == "reviewed_candidate":
        return validate_reviewed_candidate_for_freeze(bundle, case_target=case_target, case_targets=case_targets)
    if status == "frozen":
        return validate_frozen_for_evaluation(bundle, case_target=case_target, case_targets=case_targets)
    return validate_evidence_schema(bundle) + [f"/status: lifecycle status {status!r} is not eligible for this gate"]


def expected_evaluation_time(dialogue: str) -> str | None:
    for pattern in (r"今天是\s*(\d{4})[-年](\d{1,2})[-月](\d{1,2})日?", r"当前(?:日期|时间)是?\s*(\d{4})[-年](\d{1,2})[-月](\d{1,2})日?", r"截至\s*(\d{4})[-年](\d{1,2})[-月](\d{1,2})日?"):
        match = re.search(pattern, dialogue)
        if match:
            try:
                return date(*map(int, match.groups())).isoformat()
            except ValueError:
                return None
    return None


def assert_evidence_temporal_compatibility(bundle: dict[str, Any], cases: dict[str, Any], case_ids: list[str] | None = None) -> None:
    if bundle.get("status") != "frozen":
        raise ValueError("Formal evaluation requires frozen Evidence.")
    for case_id in case_ids or sorted(cases):
        if case_id not in bundle.get("cases", {}):
            raise ValueError(f"Frozen Evidence is missing {case_id}.")
        expected = expected_evaluation_time(cases[case_id].dialogue)
        actual = bundle["cases"][case_id].get("evaluation_time") or None
        if actual != expected:
            raise ValueError(f"Evidence evaluation time mismatch for {case_id}: expected {expected!r}, got {actual!r}.")


def evidence_for_case(bundle: dict[str, Any], case_id: str) -> dict[str, Any]:
    evidence = bundle.get("cases", {}).get(case_id) if isinstance(bundle.get("cases"), dict) else None
    if isinstance(evidence, dict):
        source_ids = {source_id for claim in evidence.get("claims", []) if isinstance(claim, dict) for source_id in claim.get("source_ids", []) if isinstance(source_id, str)}
        sources = bundle.get("sources", {})
        return {**evidence, "sources": {source_id: sources[source_id] for source_id in sorted(source_ids) if source_id in sources}, "resolver_metadata": bundle.get("resolver_metadata", {})}
    return {"case_id": case_id, "coverage": "none", "claims": [], "instructions": "No frozen external evidence is available for this Case."}
