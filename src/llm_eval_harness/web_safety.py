from __future__ import annotations

import hashlib
import html
import http.client
import ipaddress
import json
import re
import socket
import ssl
import time
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any, Callable, Mapping
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request


class WebSafetyError(ValueError):
    """Raised when a URL, connection, redirect, or response is unsafe."""


Resolver = Callable[[str, int], list[str]]
SECRET_HEADER_NAMES = frozenset({"authorization", "x-subscription-token", "cookie", "proxy-authorization"})
REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


@dataclass(frozen=True)
class WebSafetyPolicy:
    connect_timeout_seconds: float = 12.0
    total_timeout_seconds: float = 30.0
    max_redirects: int = 4
    max_response_bytes: int = 1_500_000
    max_excerpt_chars: int = 8_000
    allowed_content_types: tuple[str, ...] = (
        "text/html", "text/plain", "application/xhtml+xml", "application/json",
    )


def _default_resolver(hostname: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise WebSafetyError("Could not resolve URL host safely.") from exc
    return sorted({str(info[4][0]) for info in infos})


def _ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise WebSafetyError("Resolved URL address is invalid.") from exc
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address


def _is_private_or_local(address: str) -> bool:
    ip = _ip(address)
    return any((ip.is_private, ip.is_loopback, ip.is_link_local, ip.is_reserved,
                ip.is_unspecified, ip.is_multicast, not ip.is_global))


def resolve_public_addresses(hostname: str, port: int, *, resolver: Resolver = _default_resolver) -> list[str]:
    try:
        literal = str(_ip(hostname))
        addresses = [literal]
    except WebSafetyError:
        addresses = resolver(hostname, port)
    normalized = list(dict.fromkeys(str(_ip(value)) for value in addresses))
    if not normalized or any(_is_private_or_local(value) for value in normalized):
        raise WebSafetyError("Private, loopback, link-local, reserved, or non-global URL address rejected.")
    return normalized


def validate_url(url: str, *, resolver: Resolver = _default_resolver) -> str:
    if not isinstance(url, str) or not url.strip():
        raise WebSafetyError("URL must be a non-empty string.")
    candidate = url.strip()
    parts = urlsplit(candidate)
    if parts.scheme.lower() != "https":
        raise WebSafetyError("Only HTTPS URLs are allowed.")
    if parts.username or parts.password:
        raise WebSafetyError("URLs with embedded credentials are not allowed.")
    hostname = parts.hostname
    if not hostname:
        raise WebSafetyError("URL hostname is missing.")
    normalized_host = hostname.rstrip(".").lower()
    if normalized_host in {"localhost", "localhost.localdomain", "ip6-localhost"} or normalized_host.endswith((".localhost", ".local", ".internal")):
        raise WebSafetyError("Local hostnames are not allowed.")
    try:
        port = parts.port or 443
    except ValueError as exc:
        raise WebSafetyError("URL port is invalid.") from exc
    resolve_public_addresses(normalized_host, port, resolver=resolver)
    return candidate


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    return parts.scheme.lower(), (parts.hostname or "").lower().rstrip("."), parts.port or 443


def strip_secret_headers(headers: Mapping[str, str], extra_secret_headers: tuple[str, ...] = ()) -> dict[str, str]:
    blocked = SECRET_HEADER_NAMES | {name.lower() for name in extra_secret_headers}
    return {name: value for name, value in headers.items() if name.lower() not in blocked}


class SafeRedirectHandler(HTTPRedirectHandler):
    """Compatibility handler: validate redirects and strip secrets case-insensitively."""

    def __init__(self, resolver: Resolver, max_redirects: int, *, allow_redirects: bool = True,
                 secret_headers: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._resolver = resolver
        self._allow_redirects = allow_redirects
        self._secret_headers = secret_headers
        self.max_redirections = max_redirects

    def redirect_request(self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Request | None:
        if not self._allow_redirects:
            raise WebSafetyError("Redirects are disabled for credential-bearing provider requests.")
        destination = validate_url(newurl, resolver=self._resolver)
        redirected = super().redirect_request(req, fp, code, msg, headers, destination)
        if redirected is None:
            return None
        if _origin(req.full_url) != _origin(destination):
            sanitized = strip_secret_headers(redirected.headers, self._secret_headers)
            redirected.headers.clear()
            redirected.headers.update(sanitized)
            redirected.unredirected_hdrs.clear()
        return redirected


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """TLS connection whose TCP peer is a pre-validated IP and whose SNI is the original host."""

    def __init__(self, hostname: str, port: int, pinned_ip: str, timeout: float) -> None:
        super().__init__(hostname, port=port, timeout=timeout, context=ssl.create_default_context())
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        raw = socket.create_connection((self._pinned_ip, self.port), self.timeout, self.source_address)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def _bounded_read(response: http.client.HTTPResponse, limit: int, started: float,
                  total_timeout: float, clock: Callable[[], float]) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        if clock() - started > total_timeout:
            raise WebSafetyError("Response exceeded the total timeout.")
        chunk = response.read(min(64 * 1024, limit - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise WebSafetyError("Response body exceeds the configured size limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def secure_https_request(
    url: str, *, method: str = "GET", headers: Mapping[str, str] | None = None,
    data: bytes | None = None, policy: WebSafetyPolicy | None = None,
    resolver: Resolver = _default_resolver, allow_redirects: bool = True,
    secret_headers: tuple[str, ...] = (), clock: Callable[[], float] = time.monotonic,
) -> tuple[str, int, dict[str, str], bytes]:
    """Perform HTTPS with DNS pinning, peer verification, and explicit redirect policy."""
    active = policy or WebSafetyPolicy()
    current = url
    current_method = method.upper()
    current_data = data
    current_headers = dict(headers or {})
    started = clock()
    for hop in range(active.max_redirects + 1):
        safe_url = validate_url(current, resolver=resolver)
        parts = urlsplit(safe_url)
        hostname = (parts.hostname or "").rstrip(".")
        port = parts.port or 443
        addresses = resolve_public_addresses(hostname, port, resolver=resolver)
        last_error: Exception | None = None
        response: http.client.HTTPResponse | None = None
        connection: _PinnedHTTPSConnection | None = None
        for address in addresses:
            connection = _PinnedHTTPSConnection(hostname, port, address, active.connect_timeout_seconds)
            try:
                path = parts.path or "/"
                if parts.query:
                    path += "?" + parts.query
                outbound_headers = dict(current_headers)
                outbound_headers.setdefault("Host", hostname if port == 443 else f"{hostname}:{port}")
                connection.request(current_method, path, body=current_data, headers=outbound_headers)
                peer = str(_ip(connection.sock.getpeername()[0])) if connection.sock else ""
                if peer != str(_ip(address)) or _is_private_or_local(peer):
                    raise WebSafetyError("Connected peer IP did not match the validated pinned address.")
                response = connection.getresponse()
                break
            except (OSError, ssl.SSLError, http.client.HTTPException, WebSafetyError) as exc:
                last_error = exc
                connection.close()
                response = None
        if response is None or connection is None:
            raise WebSafetyError("HTTPS connection to the validated address failed.") from last_error
        try:
            response_headers = {name: value for name, value in response.getheaders()}
            status = int(response.status)
            if status in REDIRECT_CODES:
                location = response.getheader("Location")
                response.read()
                if not allow_redirects:
                    raise WebSafetyError("Redirects are disabled for credential-bearing provider requests.")
                if not location:
                    raise WebSafetyError("Redirect response omitted Location.")
                if hop >= active.max_redirects:
                    raise WebSafetyError("Too many redirects.")
                destination = urljoin(current, location)
                validate_url(destination, resolver=resolver)
                if _origin(current) != _origin(destination):
                    current_headers = strip_secret_headers(current_headers, secret_headers)
                if status == 303 or (status in {301, 302} and current_method == "POST"):
                    current_method, current_data = "GET", None
                    current_headers = {k: v for k, v in current_headers.items() if k.lower() not in {"content-type", "content-length"}}
                current = destination
                continue
            content_length = response.getheader("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > active.max_response_bytes:
                raise WebSafetyError("Response body exceeds the configured size limit.")
            body = _bounded_read(response, active.max_response_bytes, started, active.total_timeout_seconds, clock)
            return current, status, response_headers, body
        finally:
            connection.close()
    raise WebSafetyError("Too many redirects.")


class _VisibleTextParser(HTMLParser):
    _blocked_tags = {"script", "style", "noscript", "template", "svg", "canvas"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta_dates: list[tuple[str, str]] = []
        self.json_ld_parts: list[str] = []
        self._stack: list[tuple[str, bool]] = []
        self._in_title = 0
        self._in_json_ld = 0

    @staticmethod
    def _hidden(attrs: list[tuple[str, str | None]]) -> bool:
        values = {name.lower(): (value or "").lower() for name, value in attrs}
        style = values.get("style", "").replace(" ", "")
        return "hidden" in values or values.get("aria-hidden") == "true" or bool(re.search(r"(?:display:none|visibility:hidden|content-visibility:hidden)", style))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.lower()
        values = {name.lower(): value or "" for name, value in attrs}
        if normalized == "meta":
            key = (values.get("property") or values.get("name") or values.get("itemprop") or "").lower()
            if key in {"article:published_time", "datepublished", "date", "pubdate", "publishdate", "dc.date"} and values.get("content"):
                self.meta_dates.append((key, values["content"]))
        if normalized == "script" and values.get("type", "").lower() == "application/ld+json":
            self._in_json_ld += 1
        hidden = any(value for _, value in self._stack) or normalized in self._blocked_tags or self._hidden(attrs)
        self._stack.append((normalized, hidden))
        if normalized == "title" and not hidden:
            self._in_title += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        if normalized == "script" and self._in_json_ld:
            self._in_json_ld -= 1
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == normalized:
                self._stack = self._stack[:index]
                break
        if normalized == "title" and self._in_title:
            self._in_title -= 1

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self.json_ld_parts.append(data)
        if any(hidden for _, hidden in self._stack):
            return
        text = html.unescape(data).strip()
        if text:
            (self.title_parts if self._in_title else self.text_parts).append(text)


def _decode_payload(content_type: str, payload: bytes) -> str:
    match = re.search(r"charset\s*=\s*[\"']?\s*([\w.-]+)", content_type, flags=re.I)
    encodings = [match.group(1) if match else "utf-8", "utf-8", "gb18030", "gbk"]
    for encoding in dict.fromkeys(value.lower() for value in encodings):
        try:
            return payload.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            pass
    return payload.decode("utf-8", errors="replace")


def _date_value(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).isoformat()
    except ValueError:
        try:
            return parsedate_to_datetime(value.strip()).isoformat()
        except (TypeError, ValueError, OverflowError):
            return None


def _json_ld_dates(raw_parts: list[str]) -> list[str]:
    values: list[str] = []
    for raw in raw_parts:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        stack = [payload]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                for key, value in item.items():
                    if key.lower() in {"datepublished", "uploaddate"}:
                        parsed = _date_value(value)
                        if parsed:
                            values.append(parsed)
                    elif isinstance(value, (dict, list)):
                        stack.append(value)
            elif isinstance(item, list):
                stack.extend(item)
    return values


def clean_web_text(content_type: str, payload: bytes, max_chars: int) -> tuple[str, str]:
    title, text, _, _ = _clean_and_extract(content_type, payload, max_chars)
    return title, text


def _clean_and_extract(content_type: str, payload: bytes, max_chars: int) -> tuple[str, str, str | None, str | None]:
    media_type = content_type.split(";", 1)[0].strip().lower()
    decoded = _decode_payload(content_type, payload)
    parser = _VisibleTextParser()
    if media_type in {"text/html", "application/xhtml+xml"}:
        parser.feed(decoded)
        parser.close()
        title, text = " ".join(parser.title_parts), "\n".join(parser.text_parts)
    else:
        title, text = "", decoded
    text = re.sub(r"[ \t\f\r]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    candidates: list[tuple[str, str]] = []
    for key, value in parser.meta_dates:
        parsed = _date_value(value)
        if parsed:
            candidates.append((parsed, f"html_meta:{key}"))
    candidates.extend((value, "json_ld:datePublished") for value in _json_ld_dates(parser.json_ld_parts))
    unique_dates = {value.split("T", 1)[0] for value, _ in candidates}
    published_at = candidates[0][0] if len(unique_dates) == 1 and candidates else None
    published_source = candidates[0][1] if published_at else ("conflicting_structured_metadata" if len(unique_dates) > 1 else None)
    return title[:300], text[:max_chars], published_at, published_source


def fetch_url(url: str, *, policy: WebSafetyPolicy | None = None, resolver: Resolver = _default_resolver,
              opener: Any | None = None, clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Fetch a bounded page. Default transport pins DNS and checks the TLS peer before reading."""
    active = policy or WebSafetyPolicy()
    safe_url = validate_url(url, resolver=resolver)
    started = clock()
    if opener is not None:  # Explicit test hook; production never selects urllib's freely resolving transport.
        request = Request(safe_url, headers={"Accept": "text/html, text/plain, application/xhtml+xml, application/json", "User-Agent": "llm-eval-evidence/0.2"}, method="GET")
        with opener.open(request, timeout=active.connect_timeout_seconds) as response:
            final_url = validate_url(response.geturl(), resolver=resolver)
            response_headers = dict(response.headers)
            content_type = response.headers.get("Content-Type", "").lower()
            body = response.read(active.max_response_bytes + 1)
            status = 200
    else:
        final_url, status, response_headers, body = secure_https_request(
            safe_url, headers={"Accept": "text/html, text/plain, application/xhtml+xml, application/json", "User-Agent": "llm-eval-evidence/0.2"},
            policy=active, resolver=resolver, allow_redirects=True, clock=clock,
        )
        content_type = next((value for key, value in response_headers.items() if key.lower() == "content-type"), "").lower()
    if status < 200 or status >= 300:
        raise WebSafetyError(f"HTTP fetch failed: {status}")
    media_type = content_type.split(";", 1)[0].strip()
    if media_type not in set(active.allowed_content_types):
        raise WebSafetyError("Response Content-Type is not allowed.")
    if len(body) > active.max_response_bytes or clock() - started > active.total_timeout_seconds:
        raise WebSafetyError("Response exceeded configured bounds.")
    title, excerpt, published_at, published_at_source = _clean_and_extract(content_type, body, active.max_excerpt_chars)
    http_last_modified = next((value for key, value in response_headers.items() if key.lower() == "last-modified"), None)
    if published_at is None and published_at_source is None and http_last_modified:
        published_at = _date_value(http_last_modified)
        published_at_source = "http:last-modified" if published_at else None
    if not excerpt:
        raise WebSafetyError("Fetched page contained no visible text.")
    return {
        "url": final_url, "title": title, "content_type": media_type, "body_excerpt": excerpt,
        "content_sha256": hashlib.sha256(body).hexdigest(),
        "cleaned_content_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
        "content_length_bytes": len(body), "published_at": published_at,
        "published_at_source": published_at_source,
    }
