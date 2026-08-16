from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CaseSource:
    case_id: str
    path: str
    source_pages: list[int]
    dialogue: str
    target_response: str


@dataclass(frozen=True)
class Score:
    overall_label: str
    assessability: str
    dimension_scores: dict[str, str]
    severity: str | None


@dataclass(frozen=True)
class Annotation:
    case_id: str
    source: str
    score: Score
    quoted_evidence: list[str]
    rationale: str = ""
    confidence: str = ""


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    artifact: str
    case_id: str | None = None


@dataclass
class ValidationResult:
    issues: list[ValidationIssue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "stats": self.stats,
            "issues": [asdict(issue) for issue in self.issues],
        }
