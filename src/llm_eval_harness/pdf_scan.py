from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable


SCAN_CACHE_SCHEMA_VERSION = "1.2"
SCAN_ENGINE_ID = "rapidocr_onnxruntime_1.4.4"
RENDER_SCALE = 2.2
ProgressCallback = Callable[[dict[str, Any]], None]


class LocalScanUnavailable(RuntimeError):
    """Raised when the bundled Python scan stack has not been installed."""


@dataclass(frozen=True)
class ScanLine:
    page: int
    column: str
    text: str
    confidence: float
    x: float
    y: float
    height: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "column": self.column,
            "text": self.text,
            "confidence": self.confidence,
            "x": self.x,
            "y": self.y,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ScanLine":
        return cls(
            page=int(value["page"]),
            column=str(value["column"]),
            text=str(value["text"]),
            confidence=float(value["confidence"]),
            x=float(value["x"]),
            y=float(value["y"]),
            height=float(value["height"]),
        )


def _notify(callback: ProgressCallback | None, event: str, **values: Any) -> None:
    if callback is not None:
        callback({"event": event, **values})


def _groups(values: Iterable[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    for value in values:
        if groups and value <= groups[-1][-1] + 1:
            groups[-1].append(value)
        else:
            groups.append([value])
    return groups


def _centres(values: Iterable[int]) -> list[int]:
    return [round(sum(group) / len(group)) for group in _groups(values)]


def _select_table_columns(positions: list[int], width: int) -> tuple[int, int, int, int] | None:
    """Select ID/dialogue/response table boundaries from long vertical rules."""

    expected = (0.05, 0.115, 0.52, 0.95)
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    for chosen in combinations(positions, 4):
        x0, x1, x2, x3 = chosen
        ratios = tuple(value / width for value in chosen)
        if not (
            0.01 <= ratios[0] <= 0.18
            and 0.05 <= ratios[1] <= 0.28
            and 0.35 <= ratios[2] <= 0.70
            and 0.75 <= ratios[3] <= 0.995
        ):
            continue
        if not (0.025 * width <= x1 - x0 <= 0.18 * width):
            continue
        if x2 - x1 < 0.22 * width or x3 - x2 < 0.22 * width:
            continue
        score = sum(abs(actual - target) for actual, target in zip(ratios, expected))
        candidates.append((score, (x0, x1, x2, x3)))
    return min(candidates, default=(0.0, None), key=lambda item: item[0])[1]


def _table_geometry(image: Any) -> tuple[tuple[int, int, int, int] | None, list[int]]:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - installed with scan dependency
        raise LocalScanUnavailable("Local scan dependency 'numpy' is missing.") from exc

    grayscale = np.asarray(image.convert("L"))
    height, width = grayscale.shape
    dark = grayscale < 235
    vertical = _centres(int(value) for value in np.where(dark.sum(axis=0) > height * 0.45)[0])
    horizontal = _centres(int(value) for value in np.where(dark.sum(axis=1) > width * 0.75)[0])
    return _select_table_columns(vertical, width), horizontal


def _line_records(result: Any, page: int, column: str, offset_x: int = 0) -> list[ScanLine]:
    lines: list[ScanLine] = []
    for item in result or []:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        box, text, confidence = item[:3]
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            score = float(confidence)
        except (TypeError, ValueError, IndexError):
            continue
        lines.append(
            ScanLine(
                page=page,
                column=column,
                text=text.strip(),
                confidence=max(0.0, min(1.0, score)),
                x=min(xs) + offset_x,
                y=(min(ys) + max(ys)) / 2,
                height=max(1.0, max(ys) - min(ys)),
            )
        )
    return sorted(lines, key=lambda line: (line.y, line.x))


def _recognise_case_id(engine: Any, image: Any, columns: tuple[int, int, int, int], y: int) -> str | None:
    x0, x1, _, _ = columns
    bottom = min(image.height, y + 90)
    if bottom <= y + 4:
        return None
    crop = image.crop((x0 + 5, y + 4, x1 - 5, bottom))
    crop = crop.resize((max(80, crop.width * 4), max(120, crop.height * 4)))
    result, _ = engine(crop, use_det=False, use_cls=False, use_rec=True, text_score=0.10)
    if not result:
        return None
    value = str(result[0][0]).strip()
    confidence = float(result[0][1]) if len(result[0]) > 1 else 0.0
    # Recognition confidence for isolated one- or two-digit cells is much
    # lower than for natural text, even when the digit is visually clear.
    # The crop is restricted to the dedicated DataID column, so a permissive
    # threshold plus a strict numeric shape is safer than dropping Case rows.
    if confidence < 0.10:
        return None
    value = value.translate(
        str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0", "o": "0", "S": "5", "s": "5"})
    )
    value = re.sub(r"[^0-9]", "", value)
    match = re.fullmatch(r"0*(\d{1,5})", value)
    if not match:
        return None
    number = int(match.group(1))
    return f"case_{number:03d}"


def _plain_page_text(lines: list[ScanLine]) -> str:
    return "\n".join(line.text for line in sorted(lines, key=lambda line: (line.y, line.x)))


def _normalise_role_marker(text: str) -> str:
    """Repair a small, explicit set of common CJK OCR errors in speaker tags."""

    match = re.match(r"^\s*[【『「\[](?P<label>[^】』」\]]{1,4})[】』」\]]\s*", text)
    if not match:
        return text
    label = re.sub(r"\s+", "", match.group("label"))
    variants = {
        "用户": "用户",
        "用戶": "用户",
        "田户": "用户",
        "用尸": "用户",
        "甩户": "用户",
        "助手": "助手",
        "助于": "助手",
        "系统": "系统",
        "系統": "系统",
    }
    canonical = variants.get(label)
    if canonical is None:
        return text
    return f"【{canonical}】{text[match.end():].lstrip()}"


def _segments(
    active_case: str | None,
    boundaries: list[tuple[int, str]],
    height: int,
) -> list[tuple[int, int, str | None]]:
    segments: list[tuple[int, int, str | None]] = []
    start = 0
    current = active_case
    for y, case_id in sorted(boundaries):
        segments.append((start, y, current))
        start = y
        current = case_id
    segments.append((start, height + 1, current))
    return segments


def _repair_sandwiched_boundary_ids(pages: list[dict[str, Any]]) -> None:
    """Repair an OCR-corrupted ID only when adjacent table rows prove it."""

    entries: list[tuple[int, int, int, int]] = []
    for page_index, page in enumerate(pages):
        for boundary_index, (raw_y, case_id) in enumerate(page.get("boundaries", [])):
            match = re.fullmatch(r"case_(\d+)", str(case_id), flags=re.I)
            if match:
                entries.append((page_index, boundary_index, int(raw_y), int(match.group(1))))
    for index in range(1, len(entries) - 1):
        page_index, boundary_index, y, observed = entries[index]
        expected = entries[index - 1][3] + 1
        if entries[index + 1][3] != expected + 1 or observed == expected:
            continue
        page = pages[page_index]
        next_same_page_y = next(
            (
                candidate_y
                for candidate_page, _, candidate_y, _ in entries[index + 1 :]
                if candidate_page == page_index and candidate_y > y
            ),
            int(page.get("height", y + 1)) + 1,
        )
        has_payload = False
        for raw_line in page.get("lines", []):
            line = raw_line if isinstance(raw_line, ScanLine) else ScanLine.from_dict(raw_line)
            if y <= line.y < next_same_page_y and line.column in {"dialogue", "response"}:
                has_payload = True
                break
        if not has_payload:
            continue
        repaired = f"case_{expected:03d}"
        page["boundaries"][boundary_index][1] = repaired
        page.setdefault("boundary_repairs", []).append(
            {
                "y": y,
                "observed_case_id": f"case_{observed:03d}",
                "repaired_case_id": repaired,
                "reason": "sandwiched_numeric_id_with_row_payload",
            }
        )
        entries[index] = (page_index, boundary_index, y, expected)


def _recover_unreadable_boundary_ids(pages: list[dict[str, Any]]) -> None:
    """Recover an unreadable ID from one unambiguous physical table row."""

    entries: list[tuple[int, int, int, int]] = []
    for page_index, page in enumerate(pages):
        for boundary_index, (raw_y, case_id) in enumerate(page.get("boundaries", [])):
            match = re.fullmatch(r"case_(\d+)", str(case_id), flags=re.I)
            if match:
                entries.append((page_index, boundary_index, int(raw_y), int(match.group(1))))
    for current, following in zip(entries, entries[1:]):
        current_page, _, current_y, current_number = current
        following_page, _, following_y, following_number = following
        if following_number != current_number + 2:
            continue
        candidates: list[tuple[int, int]] = []
        for page_index in range(current_page, following_page + 1):
            page = pages[page_index]
            recognised_y = {int(boundary[0]) for boundary in page.get("boundaries", [])}
            for raw_y in page.get("row_candidates", []):
                y = int(raw_y)
                after_current = page_index > current_page or y > current_y
                before_following = page_index < following_page or y < following_y
                if after_current and before_following and y not in recognised_y:
                    candidates.append((page_index, y))
        viable: list[tuple[int, int]] = []
        for page_index, y in candidates:
            page = pages[page_index]
            later_y = min(
                [
                    int(value)
                    for value in page.get("row_candidates", [])
                    if int(value) > y
                ]
                or [int(page.get("height", y + 1)) + 1]
            )
            for raw_line in page.get("lines", []):
                line = raw_line if isinstance(raw_line, ScanLine) else ScanLine.from_dict(raw_line)
                if y <= line.y < later_y and line.column in {"dialogue", "response"}:
                    viable.append((page_index, y))
                    break
        if len(viable) != 1:
            continue
        page_index, y = viable[0]
        repaired = f"case_{current_number + 1:03d}"
        page = pages[page_index]
        page.setdefault("boundaries", []).append([y, repaired])
        page["boundaries"].sort(key=lambda value: int(value[0]))
        page.setdefault("boundary_repairs", []).append(
            {
                "y": y,
                "observed_case_id": None,
                "repaired_case_id": repaired,
                "reason": "unreadable_numeric_id_with_physical_row_and_payload",
            }
        )


def _filter_monotonic_boundaries(pages: list[dict[str, Any]]) -> None:
    """Drop header false positives by keeping the longest increasing DataID sequence."""

    entries: list[tuple[int, int, int]] = []
    for page_index, page in enumerate(pages):
        for boundary_index, (_, case_id) in enumerate(page.get("boundaries", [])):
            match = re.search(r"\d+", str(case_id))
            if match:
                entries.append((page_index, boundary_index, int(match.group())))
    if len(entries) < 2:
        return
    lengths = [1] * len(entries)
    previous = [-1] * len(entries)
    for index, (_, _, number) in enumerate(entries):
        for candidate in range(index):
            if entries[candidate][2] < number and lengths[candidate] + 1 > lengths[index]:
                lengths[index] = lengths[candidate] + 1
                previous[index] = candidate
    cursor = max(range(len(entries)), key=lambda index: lengths[index])
    retained: set[tuple[int, int]] = set()
    while cursor >= 0:
        retained.add((entries[cursor][0], entries[cursor][1]))
        cursor = previous[cursor]
    for page_index, page in enumerate(pages):
        page["boundaries"] = [
            boundary
            for boundary_index, boundary in enumerate(page.get("boundaries", []))
            if (page_index, boundary_index) in retained
        ]


def assemble_table_cases(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join table columns and page continuations using recognised DataID cells."""

    _repair_sandwiched_boundary_ids(pages)
    _recover_unreadable_boundary_ids(pages)
    _filter_monotonic_boundaries(pages)
    accumulated: dict[str, dict[str, Any]] = {}
    active_case: str | None = None
    for page in sorted(pages, key=lambda item: int(item["page"])):
        boundaries = [(int(y), str(case_id)) for y, case_id in page.get("boundaries", [])]
        segments = _segments(active_case, boundaries, int(page["height"]))
        for raw_line in page.get("lines", []):
            line = raw_line if isinstance(raw_line, ScanLine) else ScanLine.from_dict(raw_line)
            case_id = next(
                (candidate for start, end, candidate in segments if start <= line.y < end),
                None,
            )
            if case_id is None:
                continue
            item = accumulated.setdefault(
                case_id,
                {"case_id": case_id, "dialogue_lines": [], "response_lines": [], "pages": set(), "confidences": []},
            )
            key = "dialogue_lines" if line.column == "dialogue" else "response_lines"
            item[key].append((line.page, line.y, line.x, _normalise_role_marker(line.text)))
            item["pages"].add(line.page)
            item["confidences"].append(line.confidence)
        if boundaries:
            active_case = sorted(boundaries)[-1][1]

    cases: list[dict[str, Any]] = []
    for case_id, item in accumulated.items():
        dialogue = "\n".join(value[3] for value in sorted(item["dialogue_lines"]))
        response = "\n".join(value[3] for value in sorted(item["response_lines"]))
        confidences = item["confidences"]
        mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        cases.append(
            {
                "case_id": case_id,
                "conversation": dialogue,
                "response_under_evaluation": response,
                "pages": sorted(item["pages"]),
                "ocr_mean_confidence": round(mean_confidence, 6),
            }
        )
    return sorted(cases, key=lambda item: int(re.search(r"\d+", item["case_id"]).group()))


def _cache_path(cache_dir: Path, source_hash: str) -> Path:
    return cache_dir / f"{source_hash}.json"


def _load_cache(cache_dir: Path | None, source_hash: str) -> dict[str, Any] | None:
    if cache_dir is None:
        return None
    path = _cache_path(cache_dir, source_hash)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        value.get("schema_version") != SCAN_CACHE_SCHEMA_VERSION
        or value.get("engine") != SCAN_ENGINE_ID
        or value.get("source_sha256") != source_hash
    ):
        return None
    return value


def _write_cache(cache_dir: Path | None, source_hash: str, value: dict[str, Any]) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, source_hash)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def scan_pdf(
    path: Path,
    source_hash: str,
    *,
    cache_dir: Path | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run local, offline OCR and recover a common three-column question-bank table."""

    cached = _load_cache(cache_dir, source_hash)
    if cached is not None:
        cached = dict(cached)
        if isinstance(cached.get("scanned_pages"), list):
            cached["table_cases"] = assemble_table_cases(cached["scanned_pages"])
        cached["cache_hit"] = True
        _notify(progress, "scan_cache_hit", page_count=cached.get("page_count", 0))
        return cached

    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
    except (ImportError, OSError) as exc:
        raise LocalScanUnavailable(
            "Local scan support is not installed. Run 'python -m pip install --target "
            "artifacts/.runtime_deps -r requirements.txt' once; "
            "no Tesseract, Poppler, model download, or system installer is required."
        ) from exc

    started = time.monotonic()
    try:
        document = pdfium.PdfDocument(str(path))
        engine = RapidOCR()
    except Exception as exc:
        raise LocalScanUnavailable(f"Local scan engine failed to initialise: {type(exc).__name__}: {exc}") from exc

    page_count = len(document)
    scanned_pages: list[dict[str, Any]] = []
    plain_pages: list[str] = []
    warnings: list[str] = []
    table_page_count = 0
    _notify(progress, "scan_started", page_count=page_count, engine=SCAN_ENGINE_ID)

    for page_index, page in enumerate(document, 1):
        page_started = time.monotonic()
        image = page.render(scale=RENDER_SCALE).to_pil()
        columns, horizontal = _table_geometry(image)
        lines: list[ScanLine] = []
        boundaries: list[tuple[int, str]] = []
        if columns is not None:
            table_page_count += 1
            _, x1, x2, x3 = columns
            dialogue_result, _ = engine(image.crop((x1 + 3, 0, x2 - 3, image.height)))
            response_result, _ = engine(image.crop((x2 + 3, 0, x3 - 3, image.height)))
            lines.extend(_line_records(dialogue_result, page_index, "dialogue", x1 + 3))
            lines.extend(_line_records(response_result, page_index, "response", x2 + 3))
            seen_ids: set[str] = set()
            for y in horizontal:
                case_id = _recognise_case_id(engine, image, columns, y)
                if case_id is not None and case_id not in seen_ids:
                    boundaries.append((y, case_id))
                    seen_ids.add(case_id)
            plain_pages.append(
                "## 对话内容（多轮）\n"
                + _plain_page_text([line for line in lines if line.column == "dialogue"])
                + "\n## 模型回复（待评）\n"
                + _plain_page_text([line for line in lines if line.column == "response"])
            )
        else:
            result, _ = engine(image)
            lines = _line_records(result, page_index, "page")
            plain_pages.append(_plain_page_text(lines))
        scanned_pages.append(
            {
                "page": page_index,
                "height": image.height,
                "width": image.width,
                "columns": list(columns) if columns else None,
                "row_candidates": horizontal if columns is not None else [],
                "boundaries": [[y, case_id] for y, case_id in boundaries],
                "lines": [line.to_dict() for line in lines],
            }
        )
        _notify(
            progress,
            "scan_page_complete",
            page=page_index,
            page_count=page_count,
            seconds=round(time.monotonic() - page_started, 2),
        )

    table_cases = assemble_table_cases(scanned_pages) if table_page_count == page_count else []
    boundary_repairs = [
        repair
        for scanned_page in scanned_pages
        for repair in scanned_page.get("boundary_repairs", [])
    ]
    if boundary_repairs:
        warnings.append("OCR_DATA_ID_REPAIRED_FROM_ADJACENT_ROWS")
    if table_page_count and table_page_count != page_count:
        warnings.append("TABLE_LAYOUT_INCONSISTENT_ACROSS_PAGES")
    if table_page_count == page_count and not table_cases:
        warnings.append("TABLE_LAYOUT_DETECTED_BUT_NO_CASE_IDS_RECOGNISED")
    value = {
        "schema_version": SCAN_CACHE_SCHEMA_VERSION,
        "engine": SCAN_ENGINE_ID,
        "source_sha256": source_hash,
        "page_count": page_count,
        "render_scale": RENDER_SCALE,
        "table_page_count": table_page_count,
        "pages": plain_pages,
        "scanned_pages": scanned_pages,
        "table_cases": table_cases,
        "boundary_repairs": boundary_repairs,
        "warnings": warnings,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "cache_hit": False,
    }
    _write_cache(cache_dir, source_hash, value)
    _notify(
        progress,
        "scan_complete",
        page_count=page_count,
        case_count=len(table_cases),
        seconds=value["elapsed_seconds"],
    )
    return value
