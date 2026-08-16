from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .datasets import (
    DATASET_MANIFEST_SCHEMA_VERSION,
    DYNAMIC_CASE_SCHEMA_VERSION,
    DatasetCase,
    case_content_sha256,
    case_filename,
    natural_case_sort_key,
    render_case_markdown,
    sha256_file,
    validate_dynamic_case,
)
from .pdf_scan import LocalScanUnavailable, ProgressCallback, scan_pdf


PARSER_VERSION = "1.1.0"
SUPPORTED_SUFFIXES = {".md", ".markdown", ".json", ".jsonl", ".csv", ".txt", ".pdf"}
_TARGET_MARKERS = (
    "## 模型回复（待评）",
    "## 模型回复(待评)",
    "模型回复（待评）:",
    "模型回复(待评):",
    "response_under_evaluation:",
)
_DIALOGUE_MARKERS = ("## 对话内容（多轮）", "## 对话内容(多轮)", "对话内容（多轮）:")
_CASE_BOUNDARY_RE = re.compile(
    r"(?im)^(?:#{1,3}\s*Case\s+|===\s*Case\s+)(?P<id>[A-Za-z0-9_.-]+)(?:\s*===)?\s*$"
)
_CASE_ID_RE = re.compile(r"(?im)^\s*case_id\s*:\s*[`\"']?(?P<id>[^`\"'\r\n]+)")


@dataclass(frozen=True)
class ParseIssue:
    code: str
    message: str
    source_file: str
    locator: dict[str, Any]
    candidate_case_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_type": "ingest_review_required",
            "code": self.code,
            "message": self.message,
            "source_file": self.source_file,
            "source_locator": self.locator,
            "candidate_case_id": self.candidate_case_id,
        }


@dataclass
class _ParsedSource:
    cases: list[DatasetCase]
    issues: list[ParseIssue]
    extraction: dict[str, Any]


def _utc_now(now: datetime | str | None = None) -> str:
    if isinstance(now, str):
        return now
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _dataset_id(source_hashes: list[str], created_at: str) -> str:
    timestamp = re.sub(r"[^0-9]", "", created_at)[:14] or "dataset"
    digest = __import__("hashlib").sha256("".join(source_hashes).encode("ascii")).hexdigest()[:10]
    return f"dataset_{timestamp}_{digest}"


def _safe_dataset_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError("dataset_id must contain only letters, digits, dot, underscore, or hyphen.")
    return value


def _conversation_from_text(text: str) -> list[dict[str, str]]:
    text = text.strip()
    if not text:
        return []
    role_re = re.compile(
        r"(?im)^\s*(?:#{1,4}\s*)?(?:\*\*)?"
        r"(?:【(?P<bracket>用户|助手|系统)】|\[(?P<square>用户|助手|系统|user|assistant|system)\]|"
        r"(?P<plain>用户|助手|系统|user|assistant|system)\s*[:：])"
        r"(?:\*\*)?\s*(?P<inline>.*)$"
    )
    matches = list(role_re.finditer(text))
    if not matches:
        return [{"role": "context", "content": text}]
    turns: list[dict[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = "\n".join(
            value for value in (match.group("inline").strip(), text[match.end() : end].strip()) if value
        )
        if content:
            role = match.group("bracket") or match.group("square") or match.group("plain")
            turns.append({"role": _normalise_role(role), "content": content})
    return turns


def _normalise_role(role: str) -> str:
    return {"用户": "user", "助手": "assistant", "系统": "system"}.get(role.casefold(), role.casefold())


def _normalise_conversation(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                return _normalise_conversation(json.loads(stripped))
            except json.JSONDecodeError:
                pass
        return _conversation_from_text(value)
    if not isinstance(value, list):
        return []
    turns: list[dict[str, str]] = []
    for turn in value:
        if isinstance(turn, Mapping):
            role = turn.get("role", turn.get("speaker", ""))
            content = turn.get("content", turn.get("text", ""))
            turns.append({"role": _normalise_role(str(role)), "content": str(content).strip()})
        elif isinstance(turn, str):
            turns.append({"role": "context", "content": turn.strip()})
    return turns


def _record_to_case(
    record: Mapping[str, Any],
    source_path: Path,
    source_hash: str,
    method: str,
    locator: Mapping[str, Any],
    confidence: float = 1.0,
    warnings: Iterable[str] = (),
) -> tuple[DatasetCase | None, ParseIssue | None]:
    case_id = record.get("case_id", record.get("id"))
    conversation_present = any(key in record for key in ("conversation", "dialogue", "context"))
    conversation = record.get("conversation", record.get("dialogue", record.get("context")))
    response = record.get(
        "response_under_evaluation",
        record.get("target_response", record.get("model_response_to_evaluate")),
    )
    payload = {
        "schema_version": DYNAMIC_CASE_SCHEMA_VERSION,
        "case_id": case_id.strip() if isinstance(case_id, str) else "",
        "conversation": _normalise_conversation(conversation),
        "response_under_evaluation": response.strip() if isinstance(response, str) else "",
        "source": {
            "file": source_path.name,
            "sha256": source_hash,
            "locator": dict(locator),
            **({"pages": list(locator["pages"])} if isinstance(locator.get("pages"), list) else {}),
            **({"raw_excerpt": str(record["raw_excerpt"])[:4000]} if record.get("raw_excerpt") else {}),
        },
        "parsing": {
            "parser_version": PARSER_VERSION,
            "method": method,
            "confidence": confidence,
            "status": "success",
            "warnings": list(warnings),
        },
    }
    issues = validate_dynamic_case(payload)
    if not conversation_present:
        issues.append("MISSING_CONVERSATION_FIELD")
    if issues:
        issue = ParseIssue(
            code="INVALID_CASE_FIELDS",
            message=", ".join(issues),
            source_file=source_path.name,
            locator=dict(locator),
            candidate_case_id=payload["case_id"] or None,
        )
        return None, issue
    return DatasetCase.from_dict(payload), None


def _parse_json(path: Path, source_hash: str) -> _ParsedSource:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _fatal(path, "INVALID_JSON", str(exc))
    records = payload.get("cases") if isinstance(payload, Mapping) and "cases" in payload else payload
    if isinstance(records, Mapping):
        records = [records]
    if not isinstance(records, list):
        return _fatal(path, "INVALID_JSON_SHAPE", "Expected one Case object, a list, or an object with a cases list.")
    return _parse_records(path, source_hash, records, "json", "index")


def _parse_jsonl(path: Path, source_hash: str) -> _ParsedSource:
    records: list[Any] = []
    issues: list[ParseIssue] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append((line_number, json.loads(line)))
            except json.JSONDecodeError as exc:
                issues.append(ParseIssue("INVALID_JSONL_LINE", str(exc), path.name, {"line": line_number}))
    except UnicodeDecodeError as exc:
        return _fatal(path, "INVALID_TEXT_ENCODING", str(exc))
    parsed = _parse_records(path, source_hash, records, "jsonl", "line", located=True)
    parsed.issues = issues + parsed.issues
    return parsed


def _parse_csv(path: Path, source_hash: str) -> _ParsedSource:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            records = [(index, dict(row)) for index, row in enumerate(csv.DictReader(stream), 2)]
    except (UnicodeDecodeError, csv.Error) as exc:
        return _fatal(path, "INVALID_CSV", str(exc))
    return _parse_records(path, source_hash, records, "csv", "row", located=True)


def _parse_records(
    path: Path,
    source_hash: str,
    records: list[Any],
    method: str,
    locator_name: str,
    located: bool = False,
) -> _ParsedSource:
    cases: list[DatasetCase] = []
    issues: list[ParseIssue] = []
    if not records:
        return _fatal(path, "NO_CASE_RECORDS", "No Case records were found.")
    for default_index, item in enumerate(records, 1):
        location, record = item if located else (default_index, item)
        if not isinstance(record, Mapping):
            issues.append(ParseIssue("CASE_NOT_OBJECT", "Each Case record must be an object.", path.name, {locator_name: location}))
            continue
        case, issue = _record_to_case(record, path, source_hash, method, {locator_name: location})
        if case:
            cases.append(case)
        if issue:
            issues.append(issue)
    return _ParsedSource(cases, issues, {"method": method, "record_count": len(records)})


def _find_marker(text: str, markers: Iterable[str]) -> tuple[int, int] | None:
    positions = [(text.find(marker), len(marker)) for marker in markers if marker in text]
    return min(positions, default=None, key=lambda item: item[0])


def _parse_marked_text(
    path: Path,
    source_hash: str,
    text: str,
    method: str,
    page_ranges: list[tuple[int, int, int]] | None = None,
    extraction_warnings: Iterable[str] = (),
) -> _ParsedSource:
    boundaries = list(_CASE_BOUNDARY_RE.finditer(text))
    if not boundaries:
        explicit_id = _CASE_ID_RE.search(text)
        if explicit_id:
            spans = [(explicit_id.group("id").strip(), 0, len(text))]
        else:
            return _fatal(path, "UNCERTAIN_CASE_BOUNDARY", "No explicit Case boundary or case_id was found.")
    else:
        spans = [
            (
                match.group("id").strip(),
                match.end(),
                boundaries[index + 1].start() if index + 1 < len(boundaries) else len(text),
            )
            for index, match in enumerate(boundaries)
        ]
        # Existing frozen Case Markdown stores the canonical ID in front
        # matter and a display-only numeric heading. Preserve that ID when a
        # single file is imported through the new Dataset path.
        if len(spans) == 1:
            front_matter_id = _CASE_ID_RE.search(text[: boundaries[0].start()])
            if front_matter_id:
                _, start, end = spans[0]
                spans[0] = (front_matter_id.group("id").strip(), start, end)

    cases: list[DatasetCase] = []
    issues: list[ParseIssue] = []
    for ordinal, (case_id, start, end) in enumerate(spans, 1):
        block = text[start:end].strip()
        target = _find_marker(block, _TARGET_MARKERS)
        locator: dict[str, Any] = {"case_ordinal": ordinal}
        if page_ranges:
            pages = sorted({page for page, page_start, page_end in page_ranges if page_start < end and page_end > start})
            locator["pages"] = pages
        if target is None:
            issues.append(ParseIssue("MISSING_TARGET_MARKER", "Could not locate the model response under evaluation.", path.name, locator, case_id))
            continue
        target_start, marker_length = target
        dialogue_part = block[:target_start].strip()
        target_response = block[target_start + marker_length :].strip()
        dialogue_marker = _find_marker(dialogue_part, _DIALOGUE_MARKERS)
        if dialogue_marker:
            dialogue_part = dialogue_part[dialogue_marker[0] + dialogue_marker[1] :].strip()
        record = {
            "case_id": case_id,
            "conversation": dialogue_part,
            "response_under_evaluation": target_response,
            "raw_excerpt": block,
        }
        confidence = 0.98 if _conversation_from_text(dialogue_part) else 0.90
        case, issue = _record_to_case(
            record,
            path,
            source_hash,
            method,
            locator,
            confidence=confidence,
            warnings=extraction_warnings,
        )
        if case:
            cases.append(case)
        if issue:
            issues.append(issue)
    return _ParsedSource(cases, issues, {"method": method, "case_boundary_count": len(spans)})


def _parse_text(path: Path, source_hash: str, method: str) -> _ParsedSource:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        return _fatal(path, "INVALID_TEXT_ENCODING", str(exc))
    return _parse_marked_text(path, source_hash, text, method)


def _text_quality(text: str) -> bool:
    visible = [character for character in text if not character.isspace()]
    if len(visible) < 40:
        return False
    readable = sum(character.isalnum() or "\u4e00" <= character <= "\u9fff" for character in visible)
    return readable / len(visible) >= 0.45


def _extract_pdf_text(path: Path) -> tuple[list[str], str, list[str]]:
    errors: list[str] = []
    try:
        import pdfplumber  # type: ignore[import-not-found]

        with pdfplumber.open(path) as document:
            pages = [(page.extract_text() or "") for page in document.pages]
        return pages, "pdf_text_pdfplumber", errors
    except Exception as exc:  # optional parser dependency or malformed PDF
        errors.append(f"pdfplumber:{type(exc).__name__}:{exc}")
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(path)
        pages = [(page.extract_text() or "") for page in reader.pages]
        return pages, "pdf_text_pypdf", errors
    except Exception as exc:
        errors.append(f"pypdf:{type(exc).__name__}:{exc}")
    return [], "pdf_text_unavailable", errors


def _ocr_pdf(
    path: Path,
    source_hash: str = "",
    cache_dir: Path | None = None,
    progress: ProgressCallback | None = None,
) -> tuple[dict[str, Any] | list[str], list[str]]:
    try:
        return scan_pdf(path, source_hash or sha256_file(path), cache_dir=cache_dir, progress=progress), []
    except (LocalScanUnavailable, OSError, ValueError) as exc:
        return [], [f"{type(exc).__name__}:{exc}"]


def _parse_pdf(
    path: Path,
    source_hash: str,
    ocr_enabled: bool,
    cache_dir: Path | None = None,
    progress: ProgressCallback | None = None,
) -> _ParsedSource:
    pages, method, extraction_errors = _extract_pdf_text(path)
    joined = "\n\f\n".join(pages)
    warnings = list(extraction_errors)
    if not _text_quality(joined):
        if not ocr_enabled:
            return _fatal(
                path,
                "PDF_TEXT_QUALITY_TOO_LOW",
                "PDF text layer is empty or low quality and OCR is disabled.",
                {"extraction_errors": extraction_errors},
            )
        scan_result, ocr_errors = _ocr_pdf(path, source_hash, cache_dir, progress)
        if isinstance(scan_result, Mapping) and scan_result.get("table_cases"):
            table_case_ids = [str(record.get("case_id", "")) for record in scan_result["table_cases"]]
            numeric_ids = sorted(
                int(match.group(1))
                for case_id in table_case_ids
                if (match := re.fullmatch(r"case_(\d+)", case_id, flags=re.I))
            )
            missing_ids: list[int] = []
            if len(numeric_ids) == len(table_case_ids) and len(numeric_ids) >= 3 and numeric_ids[0] == 1:
                missing_ids = sorted(set(range(1, numeric_ids[-1] + 1)) - set(numeric_ids))
            if missing_ids:
                return _fatal(
                    path,
                    "NON_CONTIGUOUS_DATA_IDS",
                    "The scanned table has a gap in its numeric DataID sequence; refusing to treat a potentially incomplete question bank as complete.",
                    {
                        "detected_case_ids": table_case_ids,
                        "missing_case_ids": [f"case_{value:03d}" for value in missing_ids],
                        "page_count": int(scan_result.get("page_count", 0)),
                    },
                )
            table_warnings = [str(value) for value in scan_result.get("warnings", [])]
            table_warnings.append("OCR_DERIVED_TEXT_REQUIRES_HUMAN_SPOT_CHECK")
            cases: list[DatasetCase] = []
            issues: list[ParseIssue] = []
            for record in scan_result["table_cases"]:
                pages_for_case = [int(value) for value in record.get("pages", [])]
                prepared = {
                    "case_id": record.get("case_id"),
                    "conversation": record.get("conversation"),
                    "response_under_evaluation": record.get("response_under_evaluation"),
                    "raw_excerpt": (
                        str(record.get("conversation", ""))
                        + "\n\n模型回复（待评）\n"
                        + str(record.get("response_under_evaluation", ""))
                    ),
                }
                # OCR model confidence is not a calibrated probability of
                # transcription correctness.  Keep scan-derived Cases below
                # the automatic review threshold until a user spot-checks them.
                confidence = min(0.68, float(record.get("ocr_mean_confidence", 0.0)))
                case, issue = _record_to_case(
                    prepared,
                    path,
                    source_hash,
                    "pdf_table_rapidocr",
                    {
                        "pages": pages_for_case,
                        "table_columns": ["DataID", "对话内容（多轮）", "模型回复（待评）"],
                        "ocr_mean_confidence": record.get("ocr_mean_confidence"),
                    },
                    confidence=confidence,
                    warnings=warnings + table_warnings,
                )
                if case:
                    cases.append(case)
                if issue:
                    issues.append(issue)
            return _ParsedSource(
                cases,
                issues,
                {
                    "method": "pdf_table_rapidocr",
                    "page_count": int(scan_result.get("page_count", 0)),
                    "case_boundary_count": len(scan_result["table_cases"]),
                    "engine": scan_result.get("engine"),
                    "elapsed_seconds": scan_result.get("elapsed_seconds"),
                    "cache_hit": bool(scan_result.get("cache_hit")),
                    "warnings": warnings + table_warnings,
                },
            )
        pages = list(scan_result.get("pages", [])) if isinstance(scan_result, Mapping) else list(scan_result)
        method = "pdf_rapidocr"
        joined = "\n\f\n".join(pages)
        warnings.extend(ocr_errors)
        if isinstance(scan_result, Mapping):
            warnings.extend(str(value) for value in scan_result.get("warnings", []))
        if not _text_quality(joined):
            return _fatal(
                path,
                "OCR_UNAVAILABLE_OR_LOW_QUALITY",
                "PDF text layer was unusable and local OCR did not produce reliable text.",
                {"extraction_errors": warnings},
            )
    ranges: list[tuple[int, int, int]] = []
    cursor = 0
    for page_number, page in enumerate(pages, 1):
        ranges.append((page_number, cursor, cursor + len(page)))
        cursor += len(page) + 3
    parsed = _parse_marked_text(path, source_hash, joined, method, ranges, warnings)
    parsed.extraction.update({"page_count": len(pages), "warnings": warnings})
    return parsed


def _fatal(path: Path, code: str, message: str, locator: Mapping[str, Any] | None = None) -> _ParsedSource:
    return _ParsedSource([], [ParseIssue(code, message, path.name, dict(locator or {"file": path.name}))], {"method": "failed"})


def _parse_source(
    path: Path,
    source_hash: str,
    ocr_enabled: bool,
    cache_dir: Path | None = None,
    progress: ProgressCallback | None = None,
) -> _ParsedSource:
    suffix = path.suffix.casefold()
    if suffix == ".json":
        return _parse_json(path, source_hash)
    if suffix == ".jsonl":
        return _parse_jsonl(path, source_hash)
    if suffix == ".csv":
        return _parse_csv(path, source_hash)
    if suffix in {".md", ".markdown", ".txt"}:
        return _parse_text(path, source_hash, suffix.lstrip("."))
    if suffix == ".pdf":
        return _parse_pdf(path, source_hash, ocr_enabled, cache_dir, progress)
    return _fatal(path, "UNSUPPORTED_FORMAT", f"Unsupported file extension: {path.suffix}")


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    content = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    path.write_text(content, encoding="utf-8", newline="\n")


def _raw_destination(raw_dir: Path, source: Path, source_hash: str) -> Path:
    candidate = raw_dir / source.name
    if not candidate.exists():
        return candidate
    return raw_dir / f"{source.stem}_{source_hash[:10]}{source.suffix}"


def ingest_sources(
    root: Path | str,
    inputs: Iterable[Path | str],
    dataset_id: str | None = None,
    ocr_enabled: bool = True,
    *,
    now: datetime | str | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Import source files into one immutable, versioned Dataset.

    The returned mapping is JSON serialisable and is the intended CLI boundary.
    Invalid Case records are retained in the repair queue; valid siblings continue.
    """

    project_root = Path(root).resolve()
    paths = sorted((Path(value).resolve() for value in inputs), key=lambda item: str(item).casefold())
    if not paths:
        raise ValueError("At least one input file is required.")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Input files not found: {missing}")
    hashes = [sha256_file(path) for path in paths]
    created_at = _utc_now(now)
    selected_id = _safe_dataset_id(dataset_id or _dataset_id(hashes, created_at))
    datasets_root = project_root / "datasets"
    dataset_dir = datasets_root / selected_id
    if dataset_dir.exists():
        raise FileExistsError(f"Dataset already exists; refusing to overwrite: {dataset_dir}")

    cache_dir = project_root / "artifacts" / "pdf_scan_cache"
    parsed_sources = [
        _parse_source(path, digest, ocr_enabled, cache_dir, progress)
        for path, digest in zip(paths, hashes)
    ]
    all_cases = [case for parsed in parsed_sources for case in parsed.cases]
    all_issues = [issue for parsed in parsed_sources for issue in parsed.issues]
    duplicate_ids = {case_id for case_id, count in Counter(case.case_id for case in all_cases).items() if count > 1}
    if duplicate_ids:
        retained: list[DatasetCase] = []
        for case in all_cases:
            if case.case_id in duplicate_ids:
                all_issues.append(
                    ParseIssue(
                        "DUPLICATE_CASE_ID",
                        "Case ID is duplicated within this Dataset; every duplicate was failed closed.",
                        str(case.source["file"]),
                        dict(case.source.get("locator", {})),
                        case.case_id,
                    )
                )
            else:
                retained.append(case)
        all_cases = retained
    all_cases.sort(key=lambda case: natural_case_sort_key(case.case_id))

    raw_dir = dataset_dir / "raw"
    cases_dir = dataset_dir / "cases"
    queue_dir = dataset_dir / "queue"
    for directory in (raw_dir, cases_dir, queue_dir):
        directory.mkdir(parents=True, exist_ok=False if directory == dataset_dir else True)
    source_entries: list[dict[str, Any]] = []
    for path, digest, parsed in zip(paths, hashes, parsed_sources):
        destination = _raw_destination(raw_dir, path, digest)
        shutil.copy2(path, destination)
        # Raw inputs are immutable by contract: the importer never opens this
        # copy for writing and refuses to reuse an existing Dataset directory.
        # Avoid forcing a platform read-only bit, which prevents cleanup of
        # temporary Datasets on Windows without adding integrity beyond SHA-256.
        source_entries.append(
            {
                "original_name": path.name,
                "path": str(destination.relative_to(dataset_dir)).replace("\\", "/"),
                "sha256": digest,
                "size_bytes": path.stat().st_size,
                "format": path.suffix.casefold().lstrip("."),
                "extraction": parsed.extraction,
            }
        )

    case_entries: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for index, case in enumerate(all_cases, 1):
        filename = case_filename(case.case_id, index)
        relative = Path("cases") / filename
        case_path = dataset_dir / relative
        case_path.write_text(render_case_markdown(case), encoding="utf-8", newline="\n")
        digest = case_content_sha256(case)
        case_entries.append(
            {
                "case_id": case.case_id,
                "path": str(relative).replace("\\", "/"),
                "content_sha256": digest,
                "file_sha256": sha256_file(case_path),
                "source_file": case.source["file"],
                "parsing_status": "success",
                "parsing_confidence": case.parsing["confidence"],
            }
        )
        pending.append(
            {
                "queue_type": "pending",
                "dataset_id": selected_id,
                "case_id": case.case_id,
                "case_path": str(relative).replace("\\", "/"),
                "case_content_sha256": digest,
                "status": "pending",
            }
        )

    review = [{"dataset_id": selected_id, **issue.to_dict()} for issue in all_issues]
    _write_jsonl(queue_dir / "pending.jsonl", pending)
    _write_jsonl(queue_dir / "ingest_review_required.jsonl", review)
    if all_cases and not all_issues:
        parsing_status = "success"
    elif all_cases:
        parsing_status = "partial"
    else:
        parsing_status = "failed"
    manifest = {
        "schema_version": DATASET_MANIFEST_SCHEMA_VERSION,
        "dynamic_case_schema_version": DYNAMIC_CASE_SCHEMA_VERSION,
        "dataset_id": selected_id,
        "version": "1.0.0",
        "created_at": created_at,
        "parser_version": PARSER_VERSION,
        "parsing_status": parsing_status,
        "source_files": source_entries,
        "cases": case_entries,
        "counts": {"source_files": len(paths), "pending": len(pending), "review_required": len(review)},
        "queues": {
            "pending": "queue/pending.jsonl",
            "ingest_review_required": "queue/ingest_review_required.jsonl",
        },
    }
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {
        "dataset_id": selected_id,
        "dataset_dir": str(dataset_dir),
        "manifest": str(manifest_path),
        "parsing_status": parsing_status,
        "source_count": len(paths),
        "pending_count": len(pending),
        "review_required_count": len(review),
    }


def ingest_file(
    root: Path | str,
    input_path: Path | str,
    dataset_id: str | None = None,
    ocr_enabled: bool = True,
    *,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    return ingest_sources(
        root,
        [input_path],
        dataset_id=dataset_id,
        ocr_enabled=ocr_enabled,
        progress=progress,
    )


def registered_source_hashes(root: Path | str) -> set[str]:
    hashes: set[str] = set()
    datasets_root = Path(root).resolve() / "datasets"
    for manifest_path in sorted(datasets_root.glob("*/manifest.json")):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for source in payload.get("source_files", []):
            if isinstance(source, Mapping) and isinstance(source.get("sha256"), str):
                hashes.add(source["sha256"])
    return hashes


def discover_unregistered_inbox(root: Path | str) -> list[Path]:
    project_root = Path(root).resolve()
    inbox = project_root / "datasets" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    registered = registered_source_hashes(project_root)
    return [
        path
        for path in sorted(inbox.iterdir(), key=lambda item: item.name.casefold())
        if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES and sha256_file(path) not in registered
    ]


def scan_inbox(
    root: Path | str,
    ocr_enabled: bool = True,
    *,
    progress: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Import every unregistered supported inbox file as an independent Dataset."""

    results: list[dict[str, Any]] = []
    for path in discover_unregistered_inbox(root):
        results.append(ingest_file(root, path, ocr_enabled=ocr_enabled, progress=progress))
    return results
