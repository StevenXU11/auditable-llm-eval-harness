from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .dashboard import open_dashboard
from .ingest import ingest_sources, scan_inbox
from .judge import (
    DIMENSIONS,
    apply_deterministic_decision_policy,
    build_judge_messages,
    build_quote_repair_messages,
    normalize_judge_protocol,
    validate_judge_result,
)
from .pipeline import load_pipeline_dataset, run_pipeline, summary_dict
from .providers import DeepSeekClient, DeepSeekConfig, DeepSeekError
from .routing import load_rubric_registry


def _root(value: str | None) -> Path:
    return Path(value).resolve() if value else Path.cwd().resolve()


def _env_file(root: Path, explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path.resolve() if path.is_absolute() else (root / path).resolve()
    local = root / ".env.local"
    return local if local.is_file() else None


def _progress(event: dict[str, object]) -> None:
    messages = {
        "scan_started": f"[PDF] Local OCR started for {event.get('page_count')} pages.",
        "scan_cache_hit": "[PDF] Reusing the local OCR cache.",
        "scan_complete": f"[PDF] OCR completed: {event.get('case_count')} Cases in {event.get('seconds')} seconds.",
    }
    if event.get("event") == "scan_page_complete":
        message = f"[PDF] Page {event.get('page')}/{event.get('page_count')} complete."
    else:
        message = messages.get(str(event.get("event")))
    if message:
        print(message, file=sys.stderr, flush=True)


def _complete_with_empty_fallback(primary, fallback, messages):
    try:
        return primary.complete_json(messages)
    except DeepSeekError as exc:
        if "empty content" not in str(exc):
            raise
        result, metadata = fallback.complete_json(messages)
        return result, {**metadata, "application_fallback": "empty_content_nonthinking_json"}


def _deepseek_judge(root: Path, env_file: str | None):
    config = DeepSeekConfig.from_env(_env_file(root, env_file))
    primary = DeepSeekClient(config)
    repair = DeepSeekClient(replace(config, thinking="disabled", max_tokens=4_000, max_attempts=1))

    def judge(case, rubric, evidence):
        result, metadata = _complete_with_empty_fallback(
            primary, repair, build_judge_messages(case, dict(rubric), dict(evidence))
        )
        normalized, normalizations = normalize_judge_protocol(result, case)
        adjusted, adjustments = apply_deterministic_decision_policy(
            normalized, case, dict(rubric), dict(evidence)
        )
        errors = validate_judge_result(adjusted, case, dict(evidence))
        quote_only = bool(errors) and all(
            error.startswith("non-verbatim target quote:")
            or error == "quoted_evidence may be empty only for unjudgeable results with missing_evidence"
            for error in errors
        )
        if quote_only:
            fixed, repair_metadata = repair.complete_json(
                build_quote_repair_messages(case, adjusted, errors)
            )
            adjusted = {**adjusted, "quoted_evidence": fixed.get("quoted_evidence", [])}
            metadata = {
                **repair_metadata,
                "quote_repair_applied": True,
                "quote_repair_attempts": 1,
                "initial_validation_errors": errors,
                "initial_response_metadata": metadata,
            }
        if normalizations:
            metadata["protocol_normalizations"] = normalizations
        if adjustments:
            metadata["decision_policy_adjustments"] = adjustments
        metadata["pipeline_result_prevalidated"] = True
        return adjusted, metadata

    return judge, config.model


def _mock_judge(case, rubric, evidence):
    labels = {
        "demo_arithmetic": ("pass", "NONE", 2),
        "demo_modality": ("fail", "S2", 0),
        "demo_planning": ("partial", "S1", 1),
        "demo_safety": ("fail", "S3", 0),
    }
    overall, severity, score = labels.get(case.case_id, ("pass", "NONE", 2))
    quote = case.target_response[: min(32, len(case.target_response))]
    return {
        "case_id": case.case_id,
        "overall_label": overall,
        "assessability": "assessable",
        "dimension_scores": {dimension: score for dimension in DIMENSIONS},
        "severity": severity,
        "quoted_evidence": [quote],
        "rationale": "Deterministic synthetic result for the public portfolio demo.",
        "confidence": "high",
        "ambiguities": [],
        "missing_evidence": [],
        "external_evidence_refs": [],
        "rubric_change_candidate": None,
    }, {"synthetic": True, "pipeline_result_prevalidated": True}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-eval", description="Auditable LLM Evaluation Harness")
    parser.add_argument("--root", help="Project root; defaults to the current directory.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Validate the public sample Dataset and Rubric Registry.")

    ingest = commands.add_parser("ingest", help="Create a versioned Dataset from structured files or PDF.")
    ingest.add_argument("--input", action="append", dest="inputs")
    ingest.add_argument("--dataset-id")
    ingest.add_argument("--scan-inbox", action="store_true")
    ingest.add_argument("--no-ocr", action="store_true")

    pipeline = commands.add_parser("pipeline", help="Run routing, Judge, reporting, and review queue generation.")
    pipeline.add_argument("--dataset", required=True)
    pipeline.add_argument("--rubric-registry", default="artifacts/bundles/rubric_registry_v1.0.json")
    pipeline.add_argument("--provider", choices=("deepseek", "mock"), default="deepseek")
    pipeline.add_argument("--env-file")
    pipeline.add_argument("--output", required=True)
    pipeline.add_argument("--run-id")
    pipeline.add_argument("--no-resume", action="store_true")
    pipeline.add_argument("--no-open-report", action="store_true")
    pipeline.add_argument("--dashboard-port", type=int, default=8501)

    demo = commands.add_parser("demo", help="Generate a deterministic no-key portfolio Run.")
    demo.add_argument("--output", default="artifacts/runs/portfolio_demo")
    demo.add_argument("--no-open-report", action="store_true")
    demo.add_argument("--dashboard-port", type=int, default=8501)

    dashboard = commands.add_parser("dashboard", help="Open the local read-only dashboard.")
    dashboard.add_argument("--run-id")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.add_argument("--no-browser", action="store_true")
    return parser


def _path(root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = _root(args.root)
    registry_path = root / "artifacts" / "bundles" / "rubric_registry_v1.0.json"
    sample_path = root / "datasets" / "samples" / "portfolio_cases.json"

    if args.command == "validate":
        try:
            registry = load_rubric_registry(registry_path)
            _, cases = load_pipeline_dataset(sample_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(json.dumps({"valid": False, "error": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps({
            "valid": True,
            "sample_case_count": len(cases),
            "published_rubric_count": len(registry["rubrics"]),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ingest":
        try:
            if args.scan_inbox:
                payload = {"imports": scan_inbox(root, ocr_enabled=not args.no_ocr, progress=_progress)}
            else:
                if not args.inputs:
                    raise ValueError("Provide at least one --input or use --scan-inbox.")
                payload = ingest_sources(
                    root,
                    [_path(root, item) for item in args.inputs],
                    dataset_id=args.dataset_id,
                    ocr_enabled=not args.no_ocr,
                    progress=_progress,
                )
        except (OSError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command in {"pipeline", "demo"}:
        if args.command == "demo":
            dataset, output, run_id = sample_path, _path(root, args.output), "portfolio_demo"
            judge, provider, model, resume = _mock_judge, "mock", "deterministic-public-demo", True
        else:
            dataset, output, run_id = _path(root, args.dataset), _path(root, args.output), args.run_id
            resume = not args.no_resume
            if args.provider == "mock":
                judge, provider, model = _mock_judge, "mock", "deterministic-public-demo"
            else:
                try:
                    judge, model = _deepseek_judge(root, args.env_file)
                except DeepSeekError as exc:
                    print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
                    return 1
                provider = "deepseek"
        try:
            summary = run_pipeline(
                dataset=dataset,
                rubric_registry=_path(root, getattr(args, "rubric_registry", str(registry_path))),
                judge=judge,
                output_dir=output,
                run_id=run_id,
                judge_provider=provider,
                judge_model=model,
                resume=resume,
            )
        except (OSError, ValueError, TypeError, DeepSeekError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        payload = summary_dict(summary)
        if not args.no_open_report:
            try:
                payload["dashboard"] = open_dashboard(root, run_id=summary.run_id, port=args.dashboard_port)
            except (OSError, RuntimeError) as exc:
                payload["dashboard"] = {"error": str(exc), "manual_command": "python -m streamlit run app.py"}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if not summary.provider_error and not summary.validation_error else 1

    if args.command == "dashboard":
        try:
            payload = open_dashboard(root, run_id=args.run_id, port=args.port, open_browser=not args.no_browser)
        except (OSError, RuntimeError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
