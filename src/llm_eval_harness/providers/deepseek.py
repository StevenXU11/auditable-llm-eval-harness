from __future__ import annotations

import json
import os
import hashlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

from ..cost_ledger import CostLedger
from ..web_safety import WebSafetyError, WebSafetyPolicy, secure_https_request, validate_url


class DeepSeekError(RuntimeError):
    """A credential-safe provider error."""


OFFICIAL_DEEPSEEK_HOST = "api.deepseek.com"


def _read_limited(response: Any, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(min(64 * 1024, limit - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise DeepSeekError("DeepSeek response is too large.")
        chunks.append(chunk)
    return b"".join(chunks)


@dataclass(frozen=True)
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    thinking: str = "enabled"
    reasoning_effort: str = "max"
    timeout_seconds: float = 90.0
    # Thinking-mode output includes reasoning_content and the final JSON. The
    # 6K pilot ceiling repeatedly exhausted the reasoning budget on evidence-
    # heavy Cases before any final content was emitted.
    max_tokens: int = 16_000
    temperature: float = 0.0
    max_attempts: int = 3
    max_response_bytes: int = 1_500_000

    @classmethod
    def from_env(cls, env_file: Path | None = None, *, allow_nondefault_base_url: bool = False) -> "DeepSeekConfig":
        values: dict[str, str] = {}
        if env_file is not None:
            if not env_file.is_file():
                raise DeepSeekError(f"Explicit env file does not exist: {env_file}")
            allowed = {
                "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
                "DEEPSEEK_THINKING", "DEEPSEEK_REASONING_EFFORT",
                "DEEPSEEK_TIMEOUT_SECONDS", "DEEPSEEK_MAX_TOKENS",
            }
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() in allowed:
                    values[key.strip()] = value.strip().strip('"').strip("'")

        def setting(name: str, default: str = "") -> str:
            return os.environ.get(name, values.get(name, default))

        api_key = setting("DEEPSEEK_API_KEY").strip()
        if not api_key:
            raise DeepSeekError("Missing DEEPSEEK_API_KEY environment variable.")
        base_url = setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        parts = urlsplit(base_url)
        if parts.scheme.lower() != "https" or not parts.hostname:
            raise DeepSeekError("DEEPSEEK_BASE_URL must be an HTTPS URL with a hostname.")
        if parts.hostname.lower().rstrip(".") != OFFICIAL_DEEPSEEK_HOST and not allow_nondefault_base_url:
            raise DeepSeekError("Non-default DeepSeek host requires explicit approval.")
        try:
            validate_url(base_url)
        except WebSafetyError as exc:
            raise DeepSeekError("DeepSeek endpoint failed URL safety validation.") from exc
        try:
            config = cls(
                api_key=api_key,
                base_url=base_url,
                model=setting("DEEPSEEK_MODEL", "deepseek-v4-flash"),
                thinking=setting("DEEPSEEK_THINKING", "enabled"),
                reasoning_effort=setting("DEEPSEEK_REASONING_EFFORT", "max"),
                timeout_seconds=float(setting("DEEPSEEK_TIMEOUT_SECONDS", "90")),
                max_tokens=int(setting("DEEPSEEK_MAX_TOKENS", "16000")),
            )
        except ValueError:
            raise DeepSeekError("DeepSeek numeric configuration is invalid.") from None
        if config.thinking not in {"enabled", "disabled"}:
            raise DeepSeekError("DEEPSEEK_THINKING must be enabled or disabled.")
        if config.reasoning_effort not in {"low", "high", "max"}:
            raise DeepSeekError("DEEPSEEK_REASONING_EFFORT must be low, high, or max.")
        return config


Transport = Callable[[urllib.request.Request, float], bytes]


def _default_transport(request: urllib.request.Request, timeout: float) -> bytes:
    try:
        validate_url(request.full_url)
        _, status, _, body = secure_https_request(
            request.full_url,
            method=request.get_method(),
            headers=dict(request.header_items()),
            data=request.data,
            policy=WebSafetyPolicy(
                connect_timeout_seconds=timeout,
                total_timeout_seconds=timeout,
                max_redirects=0,
                max_response_bytes=1_500_000,
            ),
            allow_redirects=False,
            secret_headers=("Authorization",),
        )
        if not 200 <= status < 300:
            raise urllib.error.HTTPError(request.full_url, status, "DeepSeek HTTP error", {}, None)
        return body
    except WebSafetyError:
        raise
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError):
        raise


class DeepSeekClient:
    def __init__(
        self, config: DeepSeekConfig, transport: Transport = _default_transport,
        sleeper: Callable[[float], None] = time.sleep, *, ledger: CostLedger | None = None,
        stage: str = "deepseek_call", case_id: str | None = None, run_id: str = "unassigned",
    ) -> None:
        self.config = config
        self._transport = transport
        self._sleeper = sleeper
        self.ledger = ledger
        self.stage = stage
        self.case_id = case_id
        self.run_id = run_id

    def build_payload(self, messages: Sequence[dict[str, Any]], *, tools: Sequence[dict[str, Any]] | None = None, response_format: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(messages),
            "thinking": {"type": self.config.thinking},
            "reasoning_effort": self.config.reasoning_effort,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = list(tools)
        if response_format is not None:
            payload["response_format"] = response_format
        if self.config.thinking == "disabled":
            payload["temperature"] = self.config.temperature
        return payload

    def _request_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.config.base_url}/chat/completions"
        try:
            validate_url(endpoint)
        except WebSafetyError as exc:
            raise DeepSeekError("DeepSeek endpoint failed HTTPS or address safety validation.") from exc
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        request_hash = hashlib.sha256(
            f"{self.stage}:{self.case_id}:{self.run_id}:{len(payload.get('messages', []))}".encode("utf-8")
        ).hexdigest()
        ledger_sequence = self.ledger.preflight(case_id=self.case_id, request_kind="llm_call", run_id=self.run_id) if self.ledger else None
        ledger_recorded = False

        def record_usage(usage: dict[str, Any] | None, response_model: str | None = None) -> None:
            nonlocal ledger_recorded
            if self.ledger is not None and ledger_sequence is not None and not ledger_recorded:
                self.ledger.record(
                    sequence=ledger_sequence, stage=self.stage, case_id=self.case_id,
                    run_id=self.run_id, request_kind="llm_call", request_hash=request_hash,
                    requested_max_uses=None, usage=usage, response_model=response_model,
                )
                ledger_recorded = True
        raw: bytes | None = None
        attempts = 1 if self.ledger is not None else self.config.max_attempts
        for attempt in range(1, attempts + 1):
            try:
                raw = self._transport(request, self.config.timeout_seconds)
                break
            except WebSafetyError as exc:
                record_usage(None)
                raise DeepSeekError("DeepSeek request failed URL safety validation.") from exc
            except urllib.error.HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == attempts:
                    record_usage(None)
                    raise DeepSeekError(f"DeepSeek HTTP error: {exc.code}") from None
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt == attempts:
                    record_usage(None)
                    raise DeepSeekError("DeepSeek request failed after retries.") from None
            self._sleeper(float(2 ** (attempt - 1)))
        if raw is None:
            record_usage(None)
            raise DeepSeekError("DeepSeek returned no response.")
        if len(raw) > self.config.max_response_bytes:
            record_usage(None)
            raise DeepSeekError("DeepSeek response is too large.")
        try:
            envelope = json.loads(raw.decode("utf-8"))
            if not isinstance(envelope, dict):
                raise DeepSeekError("DeepSeek response must be a JSON object.")
            choice = envelope["choices"][0]
            if choice.get("finish_reason") == "length":
                raise DeepSeekError("DeepSeek output was truncated (finish_reason=length).")
            message = choice["message"]
            if not isinstance(message, dict):
                raise DeepSeekError("DeepSeek assistant message must be an object.")
        except DeepSeekError:
            record_usage(envelope.get("usage") if isinstance(locals().get("envelope"), dict) else None)
            raise
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            record_usage(envelope.get("usage") if isinstance(locals().get("envelope"), dict) else None)
            raise DeepSeekError("Invalid DeepSeek response.") from None
        record_usage(envelope.get("usage") if isinstance(envelope.get("usage"), dict) else None, envelope.get("model"))
        return {
            "message": message,
            "metadata": {
                "provider": "deepseek",
                "requested_model": self.config.model,
                "response_model": envelope.get("model"),
                "finish_reason": choice.get("finish_reason"),
                "system_fingerprint": envelope.get("system_fingerprint"),
                "usage": envelope.get("usage", {}),
            },
        }

    def complete(self, messages: Sequence[dict[str, Any]], *, tools: Sequence[dict[str, Any]] | None = None, response_format: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        response = self._request_response(self.build_payload(messages, tools=tools, response_format=response_format))
        return response["message"], response["metadata"]

    def complete_json(self, messages: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        message, metadata = self.complete(messages, response_format={"type": "json_object"})
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            reasoning = message.get("reasoning_content")
            reasoning_chars = len(reasoning) if isinstance(reasoning, str) else 0
            refusal_present = bool(message.get("refusal"))
            usage = metadata.get("usage") if isinstance(metadata.get("usage"), dict) else {}
            completion_tokens = usage.get("completion_tokens")
            raise DeepSeekError(
                "DeepSeek returned empty content "
                f"(finish_reason={metadata.get('finish_reason')}, "
                f"reasoning_present={reasoning_chars > 0}, "
                f"reasoning_chars={reasoning_chars}, "
                f"completion_tokens={completion_tokens}, "
                f"refusal_present={refusal_present})."
            )
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            raise DeepSeekError("Invalid DeepSeek JSON content.") from None
        if not isinstance(result, dict):
            raise DeepSeekError("DeepSeek JSON content must be an object.")
        return result, metadata
