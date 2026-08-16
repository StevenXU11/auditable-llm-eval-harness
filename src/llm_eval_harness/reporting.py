from __future__ import annotations

import html
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from .models import Annotation, CaseSource, ValidationResult
from .calibration import compute_calibration


SUCCESS_STATUSES = {"completed", "ok", "success", "succeeded"}
FAILURE_STATUSES = {"error", "failed", "failure"}


def run_record_case_id(record: Mapping[str, Any], fallback: str = "unknown") -> str:
    """Return a Case ID without discarding an otherwise readable record."""
    case_id = record.get("case_id")
    result = record.get("judge_result", record.get("result"))
    if not case_id and isinstance(result, Mapping):
        case_id = result.get("case_id")
    return str(case_id or fallback)


def run_record_status(record: Mapping[str, Any]) -> str:
    """Normalize execution status; validation failures remain a separate signal."""
    status = str(record.get("status", "")).strip().lower()
    if status in SUCCESS_STATUSES:
        return "success"
    if status in FAILURE_STATUSES or status in {"provider_error", "validation_error"}:
        return "failed"
    if record.get("error"):
        return "failed"
    return "success" if isinstance(record.get("judge_result", record.get("result")), Mapping) else "unknown"


def validation_error_messages(record: Mapping[str, Any]) -> list[str]:
    """Flatten common validation error shapes for reports and dashboards."""
    value = record.get("validation_errors", [])
    if not value and isinstance(record.get("error"), Mapping):
        value = record["error"].get("validation_issues", [])
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [json.dumps(value, ensure_ascii=False, sort_keys=True)]
    if isinstance(value, list):
        messages: list[str] = []
        for item in value:
            if isinstance(item, str):
                messages.append(item)
            else:
                messages.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
        return messages
    return [str(value)]


def summarize_run(
    manifest: Mapping[str, Any],
    records: list[Mapping[str, Any]],
    read_errors: list[str] | None = None,
) -> dict[str, int]:
    """Build stable dashboard counts while accepting evolving manifest schemas."""
    statuses = [run_record_status(record) for record in records]
    computed = {
        "total": len(records),
        "success": sum(status == "success" for status in statuses),
        "failed": sum(status == "failed" for status in statuses),
        "unknown": sum(status == "unknown" for status in statuses),
        "validation_errors": sum(len(validation_error_messages(record)) for record in records),
        "read_errors": len(read_errors or []),
    }
    counts = manifest.get("counts", {})
    if not isinstance(counts, Mapping):
        return computed

    aliases = {
        "total": ("total", "expected", "case_count", "total_cases"),
        "success": ("success", "succeeded", "successful", "completed"),
        "failed": ("failed", "failure", "errors", "failed_cases"),
    }
    for output_key, candidates in aliases.items():
        for candidate in candidates:
            value = counts.get(candidate)
            if isinstance(value, int) and not isinstance(value, bool):
                computed[output_key] = value
                break
    provider_errors = counts.get("provider_error")
    validation_errors = counts.get("validation_error")
    if isinstance(provider_errors, int) and isinstance(validation_errors, int):
        computed["failed"] = provider_errors + validation_errors
    return computed


def write_run_report(
    path: Path,
    manifest: Mapping[str, Any],
    records: list[Mapping[str, Any]],
    human: Mapping[str, Annotation],
) -> Path:
    latest: dict[str, Mapping[str, Any]] = {}
    for record in records:
        case_id = run_record_case_id(record)
        if case_id != "unknown":
            latest[case_id] = record
    calibration = compute_calibration(latest, human)
    token_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}
    duration_ms = 0
    quote_repairs = 0
    application_retries = 0
    application_fallbacks = 0
    policy_adjustments = 0
    for record in latest.values():
        duration_ms += int(record.get("duration_ms", 0) or 0)
        metadata = record.get("provider_metadata", {})
        if isinstance(metadata, Mapping):
            quote_repairs += int(bool(metadata.get("quote_repair_applied")))
            application_retries += int(bool(metadata.get("application_retry")))
            application_fallbacks += int(bool(metadata.get("application_fallback")))
            adjustments = metadata.get("decision_policy_adjustments", [])
            if isinstance(adjustments, list):
                policy_adjustments += len(adjustments)
            for usage in _usage_blocks(metadata):
                token_totals["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
                token_totals["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
                token_totals["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
                details = usage.get("completion_tokens_details", {})
                if isinstance(details, Mapping):
                    token_totals["reasoning_tokens"] += int(details.get("reasoning_tokens", 0) or 0)

    mismatches: list[tuple[str, str, str, str, str]] = []
    for case_id, record in sorted(latest.items()):
        result = record.get("judge_result", {})
        reference = human.get(case_id)
        if not isinstance(result, Mapping) or reference is None:
            continue
        auto_overall = str(result.get("overall_label"))
        auto_severity = str(result.get("severity"))
        human_overall = reference.score.overall_label
        human_severity = str(reference.score.severity)
        if auto_overall != human_overall or auto_severity != human_severity:
            mismatches.append((case_id, human_overall, auto_overall, human_severity, auto_severity))

    overall = calibration["overall_label"]
    severity = calibration["severity"]
    dimensions = calibration["dimensions"]
    lines = [
        "# DeepSeek Judge 正式基线报告",
        "",
        f"> Run ID：`{manifest.get('run_id', 'unknown')}`  ",
        f"> 模型：`{manifest.get('judge', {}).get('model', 'unknown')}`  ",
        "> 人工对照为 AI 辅助后的单人人工参考标签，不是独立多人仲裁 Gold Standard。",
        "",
        "## 1. 运行结果",
        "",
        f"- Case：{len(latest)}；成功：{sum(run_record_status(r) == 'success' for r in latest.values())}。",
        f"- 总耗时：{duration_ms / 1000:.1f} 秒；逐字引文修复：{quote_repairs} 次；空内容应用层重试：{application_retries} 次；非思考 JSON 回退：{application_fallbacks} 次；确定性聚合调整：{policy_adjustments} 条。",
        f"- Token：prompt {token_totals['prompt_tokens']}，completion {token_totals['completion_tokens']}，其中 reasoning {token_totals['reasoning_tokens']}，合计 {token_totals['total_tokens']}。",
        "",
        "## 2. 人工参考校准",
        "",
        f"- 总体标签一致率：{overall['agreed']}/{overall['comparable']}（{overall['rate']:.1%}）。",
        f"- 严重度一致率：{severity['agreed']}/{severity['comparable']}（{severity['rate']:.1%}）。",
        f"- 五维微平均一致率：{dimensions['micro']['agreed']}/{dimensions['micro']['comparable']}（{dimensions['micro']['rate']:.1%}）。",
        "",
        "| 维度 | 一致率 |",
        "|---|---:|",
    ]
    for name, metric in dimensions["by_dimension"].items():
        lines.append(f"| `{name}` | {metric['rate']:.1%} |")
    lines.extend([
        "",
        "## 3. 人机分歧队列",
        "",
        "| Case | Human overall | Judge overall | Human severity | Judge severity |",
        "|---|---|---|---|---|",
    ])
    if mismatches:
        for row in mismatches:
            lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |")
    else:
        lines.append("| — | — | — | — | — |")
    lines.extend([
        "",
        "## 4. 使用边界",
        "",
        "- 本结果用于样本内探索性校准，不能证明对未来 Case 的泛化准确率。",
        "- Overall 标签与人工参考完全一致是本项目的硬门槛；Severity 仅限制不可接受的极性跨级；Confidence 和维度分数只用于解释与复核排序。",
        "- Judge 高置信度不等于与人工一致；Confidence 不参与自动放行。",
        "- Rubric 在本 Run 中冻结；任何 `rubric_change_candidate` 只能进入下一版本人工治理流程。",
        "- 时间敏感事实应绑定冻结 Evidence；当前 Judge 未获得网页浏览工具。",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def compare_run_payloads(
    baseline_manifest: Mapping[str, Any],
    baseline_records: list[Mapping[str, Any]],
    candidate_manifest: Mapping[str, Any],
    candidate_records: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare two persisted Runs without changing either source of truth."""
    baseline = _latest_success_by_case(baseline_records)
    candidate = _latest_success_by_case(candidate_records)
    case_ids = sorted(set(baseline) | set(candidate))
    rows: list[dict[str, Any]] = []
    dimension_comparable = 0
    dimension_matches = 0

    for case_id in case_ids:
        left = baseline.get(case_id, {})
        right = candidate.get(case_id, {})
        left_dimensions = left.get("dimension_scores", {}) if isinstance(left, Mapping) else {}
        right_dimensions = right.get("dimension_scores", {}) if isinstance(right, Mapping) else {}
        dimension_names = sorted(set(left_dimensions) | set(right_dimensions))
        per_dimension: dict[str, bool] = {}
        for name in dimension_names:
            comparable = name in left_dimensions and name in right_dimensions
            matched = comparable and left_dimensions.get(name) == right_dimensions.get(name)
            per_dimension[name] = matched
            if comparable:
                dimension_comparable += 1
                dimension_matches += int(matched)
        rows.append(
            {
                "case_id": case_id,
                "baseline_present": case_id in baseline,
                "candidate_present": case_id in candidate,
                "baseline_overall": left.get("overall_label"),
                "candidate_overall": right.get("overall_label"),
                "overall_match": bool(left and right and left.get("overall_label") == right.get("overall_label")),
                "baseline_severity": left.get("severity"),
                "candidate_severity": right.get("severity"),
                "severity_match": bool(left and right and left.get("severity") == right.get("severity")),
                "baseline_confidence": left.get("confidence"),
                "candidate_confidence": right.get("confidence"),
                "confidence_match": bool(left and right and left.get("confidence") == right.get("confidence")),
                "dimension_matches": per_dimension,
            }
        )

    comparability_paths = {
        "dataset_sha256": ("dataset", "sha256"),
        "rubric_bundle_sha256": ("rubric_bundle", "sha256"),
        "evidence_bundle_sha256": ("evidence_bundle", "sha256"),
        "human_reference_sha256": ("human_reference", "sha256"),
        "judge_provider": ("judge", "provider"),
        "judge_model": ("judge", "model"),
        "judge_prompt_sha256": ("judge", "prompt_sha256"),
        "judge_parameters_sha256": ("judge", "parameters_sha256"),
        "source_tree_sha256": ("code", "source_tree_sha256"),
    }
    comparability: dict[str, Any] = {}
    for name, path in comparability_paths.items():
        left_value = _nested_value(baseline_manifest, path)
        right_value = _nested_value(candidate_manifest, path)
        comparability[name] = {
            "baseline": left_value,
            "candidate": right_value,
            "match": left_value is not None and left_value == right_value,
        }

    return {
        "baseline_run_id": baseline_manifest.get("run_id"),
        "candidate_run_id": candidate_manifest.get("run_id"),
        "comparable": all(item["match"] for item in comparability.values()),
        "comparability": comparability,
        "summary": {
            "case_count": len(case_ids),
            "overall_matches": sum(row["overall_match"] for row in rows),
            "severity_matches": sum(row["severity_match"] for row in rows),
            "confidence_matches": sum(row["confidence_match"] for row in rows),
            "dimension_matches": dimension_matches,
            "dimension_comparable": dimension_comparable,
        },
        "cases": rows,
    }


def write_run_comparison(json_path: Path, markdown_path: Path, comparison: Mapping[str, Any]) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = json_path.with_name(f".{json_path.name}.tmp")
    temporary.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(json_path)
    summary = comparison["summary"]
    lines = [
        "# 正式 Run 稳定性对比",
        "",
        f"- 基准：`{comparison.get('baseline_run_id')}`；复测：`{comparison.get('candidate_run_id')}`。",
        f"- 配置可比：`{comparison.get('comparable')}`。",
        f"- Overall 硬门槛一致：{summary['overall_matches']}/{summary['case_count']}。",
        f"- Severity 一致：{summary['severity_matches']}/{summary['case_count']}。",
        f"- Confidence 一致（仅诊断）：{summary['confidence_matches']}/{summary['case_count']}。",
        f"- 维度一致（仅诊断）：{summary['dimension_matches']}/{summary['dimension_comparable']}。",
        "",
        "| Case | Overall | Severity | Confidence |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison["cases"]:
        lines.append(
            f"| {row['case_id']} | {'一致' if row['overall_match'] else '不一致'} | "
            f"{'一致' if row['severity_match'] else '不一致'} | "
            f"{'一致' if row['confidence_match'] else '不一致'} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _latest_success_by_case(records: list[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if run_record_status(record) != "success":
            continue
        result = record.get("judge_result", record.get("result"))
        if isinstance(result, Mapping):
            latest[run_record_case_id(record)] = result
    return latest


def _nested_value(mapping: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = mapping
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _usage_blocks(value: Any) -> list[Mapping[str, Any]]:
    blocks: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        usage = value.get("usage")
        if isinstance(usage, Mapping):
            blocks.append(usage)
        for key, child in value.items():
            if key != "usage":
                blocks.extend(_usage_blocks(child))
    elif isinstance(value, list):
        for child in value:
            blocks.extend(_usage_blocks(child))
    return blocks


def comparison_rows(
    cases: dict[str, CaseSource],
    human: dict[str, Annotation],
    ai: dict[str, Annotation],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_id in sorted(cases):
        h = human.get(case_id)
        a = ai.get(case_id)
        rows.append(
            {
                "case_id": case_id,
                "human_overall": h.score.overall_label if h else "missing",
                "ai_overall": a.score.overall_label if a else "missing",
                "overall_match": bool(h and a and h.score.overall_label == a.score.overall_label),
                "human_severity": h.score.severity if h and h.score.severity is not None else "null",
                "ai_severity": a.score.severity if a and a.score.severity is not None else "null",
                "severity_match": bool(h and a and h.score.severity == a.score.severity),
                "human_confidence": h.confidence if h else "missing",
                "ai_confidence": a.confidence if a else "missing",
                "source_pages": cases[case_id].source_pages,
            }
        )
    return rows


def write_outputs(
    output_dir: Path,
    validation: ValidationResult,
    cases: dict[str, CaseSource],
    human: dict[str, Annotation],
    ai: dict[str, Annotation],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = comparison_rows(cases, human, ai)
    validation_path = output_dir / "annotation_validation.json"
    comparison_json_path = output_dir / "human_ai_comparison.json"
    comparison_md_path = output_dir / "human_ai_comparison.md"
    queue_path = output_dir / "adjudication_queue.md"
    html_path = output_dir / "index.html"

    validation_path.write_text(
        json.dumps(validation.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison_json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# 人工—AI 标注对照 v0.1",
        "",
        "> 人工列是 Agent 粗标后的人工精调结果，不宣称盲法独立。AI 列使用只评价待评回复的 v0.3 修正版。",
        "",
        "| Case | Human overall | AI overall | Human severity | AI severity | 总体一致 | 严重度一致 |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for row in rows:
        md.append(
            f"| {row['case_id']} | {row['human_overall']} | {row['ai_overall']} | "
            f"{row['human_severity']} | {row['ai_severity']} | "
            f"{'yes' if row['overall_match'] else 'no'} | {'yes' if row['severity_match'] else 'no'} |"
        )
    comparison_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    queue = [
        "# 人工仲裁队列 v0.1",
        "",
        "本队列只列出需要人工做最终决定的项，校验器不会自动覆盖人工标签。",
        "",
        "## 结构或逻辑问题",
        "",
    ]
    relevant = [issue for issue in validation.issues if issue.artifact == "human"]
    if relevant:
        for issue in relevant:
            queue.append(f"- **{issue.case_id or 'global'} / {issue.code}**：{issue.message}")
    else:
        queue.append("- 无。")
    queue.extend(["", "## 人工与 AI 结论分歧", ""])
    for row in rows:
        if not row["overall_match"] or not row["severity_match"]:
            queue.append(
                f"- **{row['case_id']}**：overall {row['human_overall']} vs {row['ai_overall']}；"
                f"severity {row['human_severity']} vs {row['ai_severity']}。"
            )
    queue_path.write_text("\n".join(queue) + "\n", encoding="utf-8")

    _write_html(html_path, validation, rows)
    return {
        "validation": validation_path,
        "comparison_json": comparison_json_path,
        "comparison_md": comparison_md_path,
        "adjudication_queue": queue_path,
        "html": html_path,
    }


def _write_html(path: Path, validation: ValidationResult, rows: list[dict[str, object]]) -> None:
    cards = (
        ("结构校验", "通过" if validation.passed else "待修复"),
        ("错误", str(len(validation.errors))),
        ("警告", str(len(validation.warnings))),
        ("总体一致", f"{sum(bool(r['overall_match']) for r in rows)}/16"),
        ("严重度一致", f"{sum(bool(r['severity_match']) for r in rows)}/16"),
    )
    card_html = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div></div>'
        for label, value in cards
    )
    row_html = "".join(
        "<tr>"
        f"<td>{html.escape(str(row['case_id']))}</td>"
        f"<td>{html.escape(str(row['human_overall']))}</td>"
        f"<td>{html.escape(str(row['ai_overall']))}</td>"
        f"<td>{html.escape(str(row['human_severity']))}</td>"
        f"<td>{html.escape(str(row['ai_severity']))}</td>"
        f"<td class={'ok' if row['overall_match'] and row['severity_match'] else 'diff'}>"
        f"{'一致' if row['overall_match'] and row['severity_match'] else '待仲裁'}</td>"
        "</tr>"
        for row in rows
    )
    issue_html = "".join(
        f"<li><b>{html.escape(issue.case_id or 'global')} / {html.escape(issue.code)}</b>：{html.escape(issue.message)}</li>"
        for issue in validation.issues
    ) or "<li>无问题。</li>"
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Eval 标注质量看板</title>
<style>
body{{font-family:Inter,"Microsoft YaHei",sans-serif;margin:0;background:#f5f7fb;color:#172033}}
main{{max-width:1100px;margin:36px auto;padding:0 20px}}h1{{margin-bottom:6px}}.sub{{color:#62708a;margin-bottom:24px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:24px}}
.card{{background:white;border:1px solid #e1e6ef;border-radius:12px;padding:18px;box-shadow:0 4px 12px #2030500a}}
.label{{font-size:13px;color:#6c7890}}.value{{font-size:26px;font-weight:700;margin-top:8px}}
section{{background:white;border:1px solid #e1e6ef;border-radius:12px;padding:20px;margin:16px 0}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:10px;border-bottom:1px solid #edf0f5;text-align:left}}
th{{font-size:13px;color:#5d6980}}.ok{{color:#087f5b;font-weight:600}}.diff{{color:#c2410c;font-weight:600}}li{{margin:8px 0}}
</style></head><body><main><h1>标注质量与人机对照</h1>
<div class="sub">同一份结构化结果同时驱动 CLI、Markdown 与本地可视化。</div>
<div class="cards">{card_html}</div>
<section><h2>人工与 AI 对照</h2><table><thead><tr><th>Case</th><th>Human</th><th>AI</th><th>Human severity</th><th>AI severity</th><th>状态</th></tr></thead><tbody>{row_html}</tbody></table></section>
<section><h2>校验问题</h2><ul>{issue_html}</ul></section>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")
