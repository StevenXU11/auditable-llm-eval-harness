from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence


_IGNORED_LABEL_FIELDS = {
    "human_overall_label",
    "human_label",
    "human_reference",
    "gold_label",
    "reference_label",
    "expected_label",
}


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def load_rubric_registry(path: str | Path) -> dict[str, Any]:
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(registry, dict) or registry.get("schema_version") != "1.0":
        raise ValueError("Rubric Registry must be a schema_version=1.0 JSON object")
    rubrics = registry.get("rubrics")
    if not isinstance(rubrics, list) or not rubrics:
        raise ValueError("Rubric Registry must contain rubrics")
    ids: set[str] = set()
    general = 0
    for rubric in rubrics:
        if not isinstance(rubric, dict):
            raise ValueError("Every registered rubric must be an object")
        rubric_id = rubric.get("rubric_id")
        if not isinstance(rubric_id, str) or not rubric_id or rubric_id in ids:
            raise ValueError("Registered rubric IDs must be non-empty and unique")
        ids.add(rubric_id)
        if rubric.get("kind") == "general":
            general += 1
        if rubric.get("status") != "published":
            raise ValueError(f"Only published rubrics may be routed: {rubric_id}")
        content = rubric.get("content")
        if not isinstance(content, dict) or not content:
            raise ValueError(f"Rubric {rubric_id} has no content")
        if rubric.get("sha256") != canonical_sha256(content):
            raise ValueError(f"Rubric {rubric_id} content hash mismatch")
    if general != 1:
        raise ValueError("Rubric Registry must contain exactly one published general rubric")
    return registry


def _case_mapping(case: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(case, Mapping):
        source = dict(case)
    else:
        source = {
            "case_id": getattr(case, "case_id", ""),
            "dialogue": getattr(case, "dialogue", ""),
            "response_under_evaluation": getattr(case, "target_response", ""),
        }
    return {key: value for key, value in source.items() if key not in _IGNORED_LABEL_FIELDS}


def _tokens(case: Mapping[str, Any] | Any) -> tuple[set[str], str]:
    value = _case_mapping(case)
    tags: set[str] = set()
    for field in ("tags", "capability_tags", "candidate_categories", "categories"):
        raw = value.get(field, [])
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, Sequence):
            tags.update(str(item).strip().casefold() for item in raw if str(item).strip())
    text_fields = (
        value.get("dialogue", ""),
        value.get("context", ""),
        value.get("response_under_evaluation", ""),
        value.get("target_response", ""),
        value.get("task", ""),
    )
    text = "\n".join(str(item) for item in text_fields if item).casefold()
    return tags, text


@dataclass(frozen=True)
class RoutingConfig:
    confidence_threshold: float = 0.65

    def __post_init__(self) -> None:
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")


class RubricRouter:
    def __init__(self, registry: Mapping[str, Any], config: RoutingConfig | None = None):
        self.registry = dict(registry)
        self.config = config or RoutingConfig()
        rubrics = self.registry.get("rubrics", [])
        self._general = next(item for item in rubrics if item.get("kind") == "general")
        self._specialists = [item for item in rubrics if item.get("kind") == "specialist"]

    def route(self, case: Mapping[str, Any] | Any) -> dict[str, Any]:
        case_value = _case_mapping(case)
        case_id = str(case_value.get("case_id") or "")
        tags, text = _tokens(case_value)
        candidates: list[dict[str, Any]] = []
        for rubric in self._specialists:
            rule = rubric.get("routing", {})
            applicable = {str(item).casefold() for item in rubric.get("applicable_tags", [])}
            direct = sorted(tags & applicable)
            keyword_hits = sorted(
                keyword for keyword in rule.get("keywords", [])
                if isinstance(keyword, str) and keyword.casefold() in text
            )
            direct_weight = float(rule.get("direct_tag_weight", 0.85)) if direct else 0.0
            keyword_weight = min(
                float(rule.get("keyword_cap", 0.78)),
                len(keyword_hits) * float(rule.get("keyword_weight", 0.22)),
            )
            score = min(1.0, direct_weight + keyword_weight)
            if score > 0:
                candidates.append(
                    {
                        "rubric_id": rubric["rubric_id"],
                        "category": rubric.get("category", rubric["rubric_id"]),
                        "score": round(score, 4),
                        "matched_tags": direct,
                        "matched_keywords": keyword_hits,
                    }
                )
        candidates.sort(key=lambda item: (-item["score"], item["rubric_id"]))
        confidence = candidates[0]["score"] if candidates else 0.0
        confident = confidence >= self.config.confidence_threshold
        selected_specialists = (
            [
                candidate["rubric_id"]
                for candidate in candidates
                if candidate["score"] >= self.config.confidence_threshold
            ]
            if confident
            else []
        )
        rubric_by_id = {item["rubric_id"]: item for item in self.registry["rubrics"]}
        selected_ids = [self._general["rubric_id"], *selected_specialists]
        selected = [
            {
                "rubric_id": rubric_id,
                "kind": rubric_by_id[rubric_id]["kind"],
                "version": rubric_by_id[rubric_id]["version"],
                "sha256": rubric_by_id[rubric_id]["sha256"],
            }
            for rubric_id in selected_ids
        ]
        coverage_gap = not candidates or not confident
        if not candidates:
            rationale = "No published specialist matched; the mandatory general rubric is used conservatively."
        elif not confident:
            rationale = (
                f"Best specialist score {confidence:.4f} is below threshold "
                f"{self.config.confidence_threshold:.4f}; the mandatory general rubric is used conservatively."
            )
        else:
            rationale = (
                f"The mandatory general rubric and {len(selected_specialists)} published specialist rubric(s) "
                f"met threshold {self.config.confidence_threshold:.4f}."
            )
        return {
            "schema_version": "1.0",
            "case_id": case_id,
            "selected_rubrics": selected,
            "candidate_categories": candidates,
            "routing_rationale": rationale,
            "routing_confidence": confidence,
            "confidence_threshold": self.config.confidence_threshold,
            "candidate_new_coverage_gap": coverage_gap,
            "rubric_candidate": (
                {
                    "status": "proposed_for_human_governance",
                    "publishable_in_current_run": False,
                    "proposed_categories": [item["category"] for item in candidates],
                    "reason": rationale,
                }
                if coverage_gap
                else None
            ),
            "review_reasons": ["rubric_route_review"] if coverage_gap else [],
        }

    def combined_rubric(self, route: Mapping[str, Any]) -> dict[str, Any]:
        rubric_by_id = {item["rubric_id"]: item for item in self.registry["rubrics"]}
        selected_ids = [item["rubric_id"] for item in route.get("selected_rubrics", [])]
        selected = [rubric_by_id[rubric_id] for rubric_id in selected_ids]
        if not selected or selected[0].get("kind") != "general":
            raise ValueError("A routed rubric set must begin with the mandatory general rubric")
        return {
            "schema_version": "1.0",
            "route_sha256": canonical_sha256(route),
            "rubrics": [
                {
                    "rubric_id": item["rubric_id"],
                    "kind": item["kind"],
                    "version": item["version"],
                    "sha256": item["sha256"],
                    "content": item["content"],
                }
                for item in selected
            ],
        }


def route_case(
    case: Mapping[str, Any] | Any,
    registry: Mapping[str, Any],
    *,
    confidence_threshold: float = 0.65,
) -> dict[str, Any]:
    return RubricRouter(registry, RoutingConfig(confidence_threshold)).route(case)
