from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .reporting import run_record_case_id


@dataclass
class RunArtifact:
    path: Path
    run_id: str
    manifest: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    read_errors: list[str] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)


def discover_runs(root: Path) -> list[Path]:
    """Discover only local run directories; never executes or repairs a run."""
    runs_root = root / "artifacts" / "runs"
    if not runs_root.is_dir():
        return []
    candidates: list[Path] = []
    try:
        children = list(runs_root.iterdir())
    except OSError:
        return []
    for child in children:
        if not child.is_dir():
            continue
        if any((child / name).is_file() for name in ("run_manifest.json", "manifest.json", "results.jsonl")):
            candidates.append(child)
            continue
        try:
            if any(path.name.startswith("case_") for path in child.glob("case_*.json")):
                candidates.append(child)
        except OSError:
            continue
    return sorted(candidates, key=_safe_mtime, reverse=True)


def load_run(path: Path) -> RunArtifact:
    artifact = RunArtifact(path=path, run_id=path.name)
    manifest_path = _first_file(path, ("run_manifest.json", "manifest.json"))
    if manifest_path:
        manifest = _read_json_object(manifest_path, artifact.read_errors)
        if manifest is not None:
            artifact.manifest = manifest
            artifact.run_id = str(manifest.get("run_id") or path.name)
            artifact.source_files.append(manifest_path.name)

    results_path = path / "results.jsonl"
    if results_path.is_file():
        artifact.source_files.append(results_path.name)
        _read_jsonl(results_path, artifact)
    else:
        try:
            case_files = sorted(path.glob("case_*.json"))
        except OSError as exc:
            artifact.read_errors.append(f"无法列出单 Case 文件：{exc}")
            case_files = []
        for case_path in case_files:
            record = _read_json_object(case_path, artifact.read_errors)
            if record is None:
                continue
            record.setdefault("case_id", case_path.stem)
            artifact.records.append(record)
            artifact.source_files.append(case_path.name)

    for index, record in enumerate(artifact.records, start=1):
        record.setdefault("case_id", run_record_case_id(record, f"record_{index:03d}"))
    return artifact


def _read_jsonl(path: Path, artifact: RunArtifact) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        artifact.read_errors.append(f"{path.name}: 无法读取：{exc}")
        return
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            artifact.read_errors.append(f"{path.name}:{line_number}: JSON 无效：{exc.msg}")
            continue
        if not isinstance(value, dict):
            artifact.read_errors.append(f"{path.name}:{line_number}: 记录不是 JSON object")
            continue
        artifact.records.append(value)


def _read_json_object(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(f"{path.name}: 无法读取 JSON：{exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{path.name}: 顶层不是 JSON object")
        return None
    return value


def _first_file(path: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = path / name
        if candidate.is_file():
            return candidate
    return None


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
