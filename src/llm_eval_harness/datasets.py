from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .models import CaseSource


DYNAMIC_CASE_SCHEMA_VERSION = "1.0.0"
DATASET_MANIFEST_SCHEMA_VERSION = "1.0.0"
_CASE_JSON_RE = re.compile(
    r"(?ms)^```json dynamic-case\s*\r?\n(?P<payload>.*?)\r?\n```\s*$"
)


class DatasetValidationError(ValueError):
    """Raised when a dynamic Dataset or Case fails closed validation."""

    def __init__(self, issues: Iterable[str]):
        self.issues = tuple(str(issue) for issue in issues)
        super().__init__("; ".join(self.issues))


@dataclass(frozen=True)
class DatasetCase:
    case_id: str
    conversation: tuple[dict[str, str], ...]
    response_under_evaluation: str
    source: dict[str, Any]
    parsing: dict[str, Any]
    schema_version: str = DYNAMIC_CASE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "conversation": [dict(turn) for turn in self.conversation],
            "response_under_evaluation": self.response_under_evaluation,
            "source": dict(self.source),
            "parsing": dict(self.parsing),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DatasetCase":
        issues = validate_dynamic_case(payload)
        if issues:
            raise DatasetValidationError(issues)
        return cls(
            schema_version=str(payload.get("schema_version", DYNAMIC_CASE_SCHEMA_VERSION)),
            case_id=str(payload["case_id"]).strip(),
            conversation=tuple(dict(turn) for turn in payload["conversation"]),
            response_under_evaluation=str(payload["response_under_evaluation"]).strip(),
            source=dict(payload["source"]),
            parsing=dict(payload["parsing"]),
        )


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def case_content_sha256(case: DatasetCase | Mapping[str, Any]) -> str:
    payload = case.to_dict() if isinstance(case, DatasetCase) else dict(case)
    return sha256_bytes(canonical_json_bytes(payload))


def natural_case_sort_key(case_id: str) -> tuple[tuple[int, object], ...]:
    """Return a stable natural sort key without imposing a fixed ID shape."""

    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", case_id)
        if part
    )


def validate_dynamic_case(payload: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    if not isinstance(payload, Mapping):
        return ["CASE_NOT_OBJECT"]
    case_id = payload.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        issues.append("MISSING_CASE_ID")
    elif any(ord(character) < 32 for character in case_id):
        issues.append("INVALID_CASE_ID_CONTROL_CHARACTER")

    conversation = payload.get("conversation")
    if not isinstance(conversation, list):
        issues.append("MISSING_CONVERSATION")
    else:
        for index, turn in enumerate(conversation):
            if not isinstance(turn, Mapping):
                issues.append(f"INVALID_CONVERSATION_TURN:{index}")
                continue
            if not isinstance(turn.get("role"), str) or not str(turn.get("role", "")).strip():
                issues.append(f"MISSING_TURN_ROLE:{index}")
            if not isinstance(turn.get("content"), str) or not str(turn.get("content", "")).strip():
                issues.append(f"EMPTY_TURN_CONTENT:{index}")

    response = payload.get("response_under_evaluation")
    if not isinstance(response, str) or not response.strip():
        issues.append("EMPTY_RESPONSE_UNDER_EVALUATION")

    source = payload.get("source")
    if not isinstance(source, Mapping):
        issues.append("MISSING_SOURCE_METADATA")
    else:
        if not isinstance(source.get("file"), str) or not str(source.get("file", "")).strip():
            issues.append("MISSING_SOURCE_FILE")
        if not isinstance(source.get("sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", str(source.get("sha256", ""))
        ):
            issues.append("INVALID_SOURCE_SHA256")

    parsing = payload.get("parsing")
    if not isinstance(parsing, Mapping):
        issues.append("MISSING_PARSING_METADATA")
    else:
        confidence = parsing.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            issues.append("INVALID_PARSING_CONFIDENCE")
        if parsing.get("status") != "success":
            issues.append("PARSING_STATUS_NOT_SUCCESS")
        if not isinstance(parsing.get("method"), str) or not parsing.get("method"):
            issues.append("MISSING_PARSING_METHOD")
        warnings = parsing.get("warnings", [])
        if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
            issues.append("INVALID_PARSING_WARNINGS")
    return issues


def validate_case_collection(cases: Iterable[DatasetCase]) -> list[str]:
    issues: list[str] = []
    seen: set[str] = set()
    for case in cases:
        issues.extend(f"{case.case_id}:{issue}" for issue in validate_dynamic_case(case.to_dict()))
        if case.case_id in seen:
            issues.append(f"DUPLICATE_CASE_ID:{case.case_id}")
        seen.add(case.case_id)
    if not seen:
        issues.append("EMPTY_DATASET")
    return issues


def render_case_markdown(case: DatasetCase) -> str:
    """Render a human-readable Case with a lossless embedded JSON payload."""

    lines = [f"# Case {case.case_id}", "", "## 对话内容（多轮）", ""]
    for index, turn in enumerate(case.conversation, 1):
        lines.extend(
            [f"### Turn {index}: {turn['role']}", "", turn["content"].strip(), ""]
        )
    lines.extend(
        [
            "## 模型回复（待评）",
            "",
            case.response_under_evaluation.strip(),
            "",
            "## 结构化记录",
            "",
            "```json dynamic-case",
            json.dumps(case.to_dict(), ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def load_case_markdown(path: Path) -> DatasetCase:
    text = path.read_text(encoding="utf-8")
    match = _CASE_JSON_RE.search(text)
    if not match:
        raise DatasetValidationError([f"MISSING_DYNAMIC_CASE_PAYLOAD:{path}"])
    try:
        payload = json.loads(match.group("payload"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError([f"INVALID_DYNAMIC_CASE_JSON:{path}:{exc}"]) from exc
    return DatasetCase.from_dict(payload)


def load_dataset_cases(dataset_dir: Path) -> dict[str, DatasetCase]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetValidationError([f"MISSING_DATASET_MANIFEST:{manifest_path}"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    issues = validate_dataset_manifest(manifest, dataset_dir=dataset_dir)
    if issues:
        raise DatasetValidationError(issues)
    loaded: dict[str, DatasetCase] = {}
    for entry in sorted(
        manifest["cases"], key=lambda item: natural_case_sort_key(str(item["case_id"]))
    ):
        case_path = dataset_dir / str(entry["path"])
        if sha256_file(case_path) != entry["file_sha256"]:
            raise DatasetValidationError([f"CASE_FILE_HASH_MISMATCH:{entry['case_id']}"])
        case = load_case_markdown(case_path)
        if case.case_id in loaded:
            raise DatasetValidationError([f"DUPLICATE_CASE_ID:{case.case_id}"])
        if case_content_sha256(case) != entry["content_sha256"]:
            raise DatasetValidationError([f"CASE_HASH_MISMATCH:{case.case_id}"])
        loaded[case.case_id] = case
    return loaded


def load_dataset_case_sources(dataset_dir: Path, root: Path | None = None) -> dict[str, CaseSource]:
    """Compatibility adapter for the existing runner's ``CaseSource`` API."""

    base = root or dataset_dir
    result: dict[str, CaseSource] = {}
    for case_id, case in load_dataset_cases(dataset_dir).items():
        source_path = dataset_dir / "cases" / _case_filename(case_id, None)
        manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        entry = next(item for item in manifest["cases"] if item["case_id"] == case_id)
        source_path = dataset_dir / entry["path"]
        try:
            display_path = str(source_path.relative_to(base)).replace("\\", "/")
        except ValueError:
            display_path = str(source_path)
        pages = case.source.get("pages", [])
        result[case_id] = CaseSource(
            case_id=case_id,
            path=display_path,
            source_pages=[int(page) for page in pages if isinstance(page, int)],
            dialogue="\n\n".join(
                f"{turn['role']}: {turn['content']}" for turn in case.conversation
            ),
            target_response=case.response_under_evaluation,
        )
    return result


def validate_dataset_manifest(
    manifest: Mapping[str, Any], dataset_dir: Path | None = None
) -> list[str]:
    issues: list[str] = []
    required_strings = (
        "schema_version",
        "dataset_id",
        "version",
        "created_at",
        "parser_version",
        "parsing_status",
    )
    for field in required_strings:
        if not isinstance(manifest.get(field), str) or not str(manifest.get(field, "")).strip():
            issues.append(f"MISSING_MANIFEST_FIELD:{field}")
    sources = manifest.get("source_files")
    if not isinstance(sources, list) or not sources:
        issues.append("MISSING_SOURCE_FILES")
    else:
        for source in sources:
            if not isinstance(source, Mapping):
                issues.append("INVALID_SOURCE_FILE_ENTRY")
                continue
            if not isinstance(source.get("path"), str):
                issues.append("INVALID_SOURCE_PATH")
            if not re.fullmatch(r"[0-9a-f]{64}", str(source.get("sha256", ""))):
                issues.append("INVALID_SOURCE_HASH")
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        issues.append("MISSING_CASE_LIST")
        return issues
    ids: set[str] = set()
    order: list[str] = []
    for entry in cases:
        if not isinstance(entry, Mapping):
            issues.append("INVALID_CASE_MANIFEST_ENTRY")
            continue
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            issues.append("INVALID_MANIFEST_CASE_ID")
            continue
        if case_id in ids:
            issues.append(f"DUPLICATE_CASE_ID:{case_id}")
        ids.add(case_id)
        order.append(case_id)
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("content_sha256", ""))):
            issues.append(f"INVALID_CASE_HASH:{case_id}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("file_sha256", ""))):
            issues.append(f"INVALID_CASE_FILE_HASH:{case_id}")
        relative_path = entry.get("path")
        if not isinstance(relative_path, str) or not relative_path.startswith("cases/"):
            issues.append(f"INVALID_CASE_PATH:{case_id}")
        elif dataset_dir is not None and not (dataset_dir / relative_path).is_file():
            issues.append(f"MISSING_CASE_FILE:{case_id}")
    if order != sorted(order, key=natural_case_sort_key):
        issues.append("NON_DETERMINISTIC_CASE_ORDER")
    counts = manifest.get("counts")
    if not isinstance(counts, Mapping):
        issues.append("MISSING_COUNTS")
    elif counts.get("pending") != len(cases):
        issues.append("PENDING_COUNT_MISMATCH")
    return issues


def _case_filename(case_id: str, index: int | None) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id).strip("._") or "case"
    return f"{index:04d}_{safe}.md" if index is not None else f"{safe}.md"


def case_filename(case_id: str, index: int) -> str:
    return _case_filename(case_id, index)
