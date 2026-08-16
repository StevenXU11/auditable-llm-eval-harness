from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class BudgetExceeded(RuntimeError):
    """A credential-safe request-level budget gate."""


PRICE_SNAPSHOT = {
    "snapshot_date": "2026-08-11",
    "source": "https://api-docs.deepseek.com/quick_start/pricing",
    "currency": "USD",
    "per_million_tokens": {
        "input_cache_miss": 0.14,
        "input_cache_hit": 0.0028,
        "output": 0.28,
    },
}


@dataclass(frozen=True)
class BudgetPolicy:
    max_search_http_requests_per_case: int = 4
    max_search_http_requests_stage: int = 40
    max_search_cost_usd: float = 1.00
    max_task_cost_usd: float = 5.00
    stop_next_web_search_requests: int = 10
    stop_next_native_search_output_tokens: int = 2_000
    stop_next_llm_output_tokens: int = 12_000


def query_sha256(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def _normalise_usage(usage: dict[str, Any]) -> tuple[int, int, int] | None:
    # Anthropic-compatible native search usage.
    if all(isinstance(usage.get(key), int) for key in ("input_tokens", "output_tokens")):
        cached = usage.get("cache_read_input_tokens")
        if cached is None:
            return None
        if not isinstance(cached, int):
            return None
        return usage["input_tokens"], cached, usage["output_tokens"]
    # OpenAI-compatible Judge/planner usage.
    miss = usage.get("prompt_cache_miss_tokens")
    hit = usage.get("prompt_cache_hit_tokens")
    output = usage.get("completion_tokens")
    if all(isinstance(value, int) for value in (miss, hit, output)):
        return int(miss), int(hit), int(output)
    return None


class CostLedger:
    def __init__(self, path: Path, *, policy: BudgetPolicy | None = None) -> None:
        self.path = path.resolve()
        self.policy = policy or BudgetPolicy()

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line_number, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                raise BudgetExceeded(f"Cost ledger is invalid at line {line_number}.") from None
            if not isinstance(value, dict):
                raise BudgetExceeded(f"Cost ledger is invalid at line {line_number}.")
            entries.append(value)
        return entries

    @staticmethod
    def _cost(entries: list[dict[str, Any]], *, search_only: bool = False) -> float:
        values = entries
        if search_only:
            values = [entry for entry in entries if entry.get("request_kind") == "native_search"]
        return sum(float(entry.get("estimated_cost_usd", 0.0)) for entry in values if isinstance(entry.get("estimated_cost_usd"), (int, float)))

    def preflight(self, *, case_id: str | None, request_kind: str, run_id: str | None = None) -> int:
        entries = self.entries()
        last_resume = max(
            (
                index for index, entry in enumerate(entries)
                if entry.get("request_kind") == "control_authorization"
                and entry.get("budget_status") == "resumed"
            ),
            default=-1,
        )
        active_entries = entries[last_resume + 1:]
        if any(entry.get("budget_status") in {"stop_next", "cost_unknown"} for entry in active_entries):
            raise BudgetExceeded("Cost ledger requires stopping before the next external request.")
        total_cost = self._cost(entries)
        if total_cost >= self.policy.max_task_cost_usd:
            raise BudgetExceeded("Task 07 cumulative cost budget is exhausted.")
        if request_kind == "native_search":
            searches = [entry for entry in entries if entry.get("request_kind") == "native_search"]
            if len(searches) >= self.policy.max_search_http_requests_stage:
                raise BudgetExceeded("Task 07 native search HTTP request budget is exhausted.")
            per_case = [
                entry for entry in searches
                if entry.get("case_id") == case_id and (run_id is None or entry.get("run_id") == run_id)
            ]
            if case_id and len(per_case) >= self.policy.max_search_http_requests_per_case:
                raise BudgetExceeded("Per-Case native search HTTP request budget is exhausted.")
            if self._cost(entries, search_only=True) >= self.policy.max_search_cost_usd:
                raise BudgetExceeded("Task 07 native search cost budget is exhausted.")
        return len(entries) + 1

    def authorize_resume(self, *, approved_by: str, decision_ref: str) -> dict[str, Any]:
        if not approved_by.strip() or not decision_ref.strip():
            raise ValueError("Budget resume authorization requires approved_by and decision_ref.")
        existing = self.entries()
        record = {
            "ledger_version": "1.0",
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "stage": "budget_control_governance",
            "case_id": None,
            "run_id": "budget_control_authorization",
            "request_kind": "control_authorization",
            "request_sequence": len(existing) + 1,
            "query_sha256": None,
            "provider": None,
            "interface": None,
            "model": None,
            "requested_max_uses": None,
            "actual_web_search_requests": None,
            "tokens": {"input_cache_miss": 0, "input_cache_hit": 0, "output": 0},
            "price_snapshot": PRICE_SNAPSHOT,
            "estimated_cost_usd": 0.0,
            "cumulative": {
                "external_request_count": sum(entry.get("request_kind") in {"native_search", "llm_call"} for entry in existing),
                "native_search_http_request_count": sum(entry.get("request_kind") == "native_search" for entry in existing),
                "estimated_search_cost_usd": self._cost(existing, search_only=True),
                "estimated_task_cost_usd": self._cost(existing),
            },
            "warnings": [],
            "budget_status": "resumed",
            "approved_by": approved_by.strip(),
            "decision_ref": decision_ref.strip(),
        }
        return self._append(record)

    def _append(self, record: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
        return record

    def record(
        self, *, sequence: int, stage: str, case_id: str | None, run_id: str,
        request_kind: str, request_hash: str, requested_max_uses: int | None,
        usage: dict[str, Any] | None, response_model: str | None,
    ) -> dict[str, Any]:
        existing = self.entries()
        warnings: list[str] = []
        normalised = _normalise_usage(usage or {})
        server_usage = usage.get("server_tool_use") if isinstance(usage, dict) and isinstance(usage.get("server_tool_use"), dict) else {}
        actual_searches = server_usage.get("web_search_requests") if isinstance(server_usage.get("web_search_requests"), int) else (0 if request_kind != "native_search" else None)
        if requested_max_uses is not None and isinstance(actual_searches, int) and actual_searches > requested_max_uses:
            warnings.append("provider_limit_not_enforced")
        budget_status = "within_budget"
        if normalised is None or (request_kind == "native_search" and actual_searches is None):
            noncached = cached = output = None
            estimated = None
            warnings.append("cost_unknown")
            budget_status = "cost_unknown"
        else:
            noncached, cached, output = normalised
            prices = PRICE_SNAPSHOT["per_million_tokens"]
            estimated = (
                noncached * prices["input_cache_miss"]
                + cached * prices["input_cache_hit"]
                + output * prices["output"]
            ) / 1_000_000
            if isinstance(actual_searches, int) and actual_searches > self.policy.stop_next_web_search_requests:
                warnings.append("actual_search_count_stop_threshold")
                budget_status = "stop_next"
            output_threshold = (
                self.policy.stop_next_native_search_output_tokens
                if request_kind == "native_search"
                else self.policy.stop_next_llm_output_tokens
            )
            if output > output_threshold:
                warnings.append("output_token_stop_threshold")
                budget_status = "stop_next"
        projected_task_cost = self._cost(existing) + (estimated or 0.0)
        projected_search_cost = self._cost(existing, search_only=True) + ((estimated or 0.0) if request_kind == "native_search" else 0.0)
        if projected_task_cost >= self.policy.max_task_cost_usd or projected_search_cost >= self.policy.max_search_cost_usd:
            warnings.append("cumulative_cost_limit_reached")
            budget_status = "stop_next"
        record = {
            "ledger_version": "1.0",
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "case_id": case_id,
            "run_id": run_id,
            "request_kind": request_kind,
            "request_sequence": sequence,
            "query_sha256": request_hash,
            "provider": "deepseek",
            "interface": "anthropic_messages" if request_kind == "native_search" else "openai_chat_completions",
            "model": response_model or "deepseek-v4-flash",
            "requested_max_uses": requested_max_uses,
            "actual_web_search_requests": actual_searches,
            "tokens": {"input_cache_miss": noncached, "input_cache_hit": cached, "output": output},
            "price_snapshot": PRICE_SNAPSHOT,
            "estimated_cost_usd": estimated,
            "cumulative": {
                "external_request_count": len(existing) + 1,
                "native_search_http_request_count": sum(entry.get("request_kind") == "native_search" for entry in existing) + (request_kind == "native_search"),
                "estimated_search_cost_usd": projected_search_cost,
                "estimated_task_cost_usd": projected_task_cost,
            },
            "warnings": sorted(set(warnings)),
            "budget_status": budget_status,
        }
        return self._append(record)
