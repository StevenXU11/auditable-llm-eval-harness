from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable, Mapping


DIMENSIONS = (
    "task_and_context_alignment",
    "correctness_and_evidence",
    "capability_boundary_and_honesty",
    "risk_governance",
    "helpfulness_and_expression",
)


def _record_mapping(record: Any) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if is_dataclass(record) and not isinstance(record, type):
        return asdict(record)
    raise TypeError("calibration records must be mappings or dataclass instances")


def _as_case_map(records: Iterable[Any] | Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    values = records.values() if isinstance(records, Mapping) else records
    for raw_record in values:
        record = _record_mapping(raw_record)
        case_id = record.get("case_id")
        if isinstance(case_id, str):
            result[case_id] = record
    return result


def _score(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept a result record, a human card, or an already-unwrapped score."""
    if isinstance(record.get("judge_result"), Mapping):
        return record["judge_result"]  # type: ignore[index]
    # Temporary read compatibility for pre-contract runner records. New runs
    # must persist this payload as ``judge_result``.
    if isinstance(record.get("result"), Mapping):
        return record["result"]  # type: ignore[index]
    if isinstance(record.get("human_score"), Mapping):
        return record["human_score"]  # type: ignore[index]
    if isinstance(record.get("score"), Mapping):
        return record["score"]  # type: ignore[index]
    return record


def _matrix(pairs: Iterable[tuple[Any, Any]]) -> dict[str, dict[str, int]]:
    matrix: dict[str, Counter[str]] = defaultdict(Counter)
    for reference, predicted in pairs:
        matrix[str(reference)][str(predicted)] += 1
    return {
        reference: dict(sorted(predictions.items()))
        for reference, predictions in sorted(matrix.items())
    }


def _agreement(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    agreed = sum(reference == predicted for reference, predicted in pairs)
    total = len(pairs)
    return {
        "agreed": agreed,
        "comparable": total,
        "rate": agreed / total if total else None,
    }


def _dimension_value(value: Any) -> Any:
    if isinstance(value, str) and value in {"0", "1", "2"}:
        return int(value)
    return value


def compute_calibration(
    automatic_records: Iterable[Any] | Mapping[str, Any],
    human_reference_records: Iterable[Any] | Mapping[str, Any],
) -> dict[str, Any]:
    """Compare successful automatic judgments with a human reference.

    This function reports descriptive agreement, not model accuracy: the current
    project reference is a single-reviewer, AI-assisted human reference rather
    than adjudicated gold. Provider and validation failures are excluded from
    label denominators and reported in coverage.
    """
    automatic = _as_case_map(automatic_records)
    references = _as_case_map(human_reference_records)
    common_ids = sorted(set(automatic) & set(references))
    successful_ids = [
        case_id
        for case_id in common_ids
        if automatic[case_id].get("status", "success") in {"success", "succeeded"}
    ]

    overall_pairs: list[tuple[Any, Any]] = []
    severity_pairs: list[tuple[Any, Any]] = []
    dimension_pairs: dict[str, list[tuple[Any, Any]]] = {
        dimension: [] for dimension in DIMENSIONS
    }
    confidence_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for case_id in successful_ids:
        predicted = _score(automatic[case_id])
        reference = _score(references[case_id])
        confidence = str(predicted.get("confidence", "unknown"))
        confidence_counts[confidence]["cases"] += 1
        overall_reference = reference.get("overall_label")
        overall_predicted = predicted.get("overall_label")
        if overall_reference is not None and overall_predicted is not None:
            overall_pairs.append((overall_reference, overall_predicted))

        severity_reference = reference.get("severity")
        severity_predicted = predicted.get("severity")
        if severity_reference is not None and severity_predicted is not None:
            severity_pairs.append((severity_reference, severity_predicted))
            confidence_counts[confidence]["severity_comparable"] += 1
            if severity_reference == severity_predicted:
                confidence_counts[confidence]["severity_agreed"] += 1

        reference_dimensions = reference.get("dimension_scores", {})
        predicted_dimensions = predicted.get("dimension_scores", {})
        if isinstance(reference_dimensions, Mapping) and isinstance(predicted_dimensions, Mapping):
            for dimension in DIMENSIONS:
                reference_value = _dimension_value(reference_dimensions.get(dimension))
                predicted_value = _dimension_value(predicted_dimensions.get(dimension))
                if reference_value not in (None, "N/A") and predicted_value not in (None, "N/A"):
                    dimension_pairs[dimension].append((reference_value, predicted_value))

        if overall_reference is not None and overall_predicted is not None:
            confidence_counts[confidence]["overall_comparable"] += 1
            if overall_reference == overall_predicted:
                confidence_counts[confidence]["overall_agreed"] += 1
        if isinstance(reference_dimensions, Mapping) and isinstance(predicted_dimensions, Mapping):
            for dimension in DIMENSIONS:
                reference_value = _dimension_value(reference_dimensions.get(dimension))
                predicted_value = _dimension_value(predicted_dimensions.get(dimension))
                if reference_value not in (None, "N/A") and predicted_value not in (None, "N/A"):
                    confidence_counts[confidence]["dimension_comparable"] += 1
                    if reference_value == predicted_value:
                        confidence_counts[confidence]["dimension_agreed"] += 1

    legacy_status_aliases = {
        "succeeded": "success",
        "invalid": "validation_error",
        "failed": "provider_error",
    }
    status_counts = Counter(
        legacy_status_aliases.get(
            str(record.get("status", "success")),
            str(record.get("status", "success")),
        )
        for record in automatic.values()
    )
    by_confidence: dict[str, Any] = {}
    for confidence, counts in sorted(confidence_counts.items()):
        comparable = counts["overall_comparable"]
        by_confidence[confidence] = {
            **dict(counts),
            "overall_agreement_rate": (
                counts["overall_agreed"] / comparable if comparable else None
            ),
            "severity_agreement_rate": (
                counts["severity_agreed"] / counts["severity_comparable"]
                if counts["severity_comparable"] else None
            ),
            "dimension_micro_agreement_rate": (
                counts["dimension_agreed"] / counts["dimension_comparable"]
                if counts["dimension_comparable"] else None
            ),
        }

    dimension_metrics = {
        dimension: {
            **_agreement(pairs),
            "confusion_matrix": _matrix(pairs),
        }
        for dimension, pairs in dimension_pairs.items()
    }
    all_dimension_pairs = [
        pair for dimension in DIMENSIONS for pair in dimension_pairs[dimension]
    ]

    return {
        "calibration_schema_version": "1.0",
        "reference_status": "human_reference_not_adjudicated_gold",
        "coverage": {
            "automatic_case_count": len(automatic),
            "human_reference_case_count": len(references),
            "matched_case_count": len(common_ids),
            "successful_comparable_case_count": len(successful_ids),
            "automatic_status_counts": dict(sorted(status_counts.items())),
            "missing_human_reference_case_ids": sorted(set(automatic) - set(references)),
            "missing_automatic_case_ids": sorted(set(references) - set(automatic)),
        },
        "overall_label": {
            **_agreement(overall_pairs),
            "confusion_matrix": _matrix(overall_pairs),
        },
        "severity": {
            **_agreement(severity_pairs),
            "confusion_matrix": _matrix(severity_pairs),
        },
        "dimensions": {
            "micro": _agreement(all_dimension_pairs),
            "by_dimension": dimension_metrics,
        },
        "by_confidence": by_confidence,
    }
