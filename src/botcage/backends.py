# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Model backends: live HTTP calls with retries, and the scripted model (SPEC §9.1, §9.2)."""

from __future__ import annotations

import http.client
import json
import os
import random
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from botcage.providers import ParseError, Reply

REQUEST_TIMEOUT = 120.0
MAX_ATTEMPTS = 5
BACKOFF = (1.0, 2.0, 4.0, 8.0)
RETRY_AFTER_CAP = 60.0


class ProviderError(Exception):
    """The provider failed after retries, refused the request, or sent something unreadable."""


class ScriptExhausted(Exception):
    pass


class NetworkError(Exception):
    pass


def backoff_scale() -> float:
    raw = os.environ.get("BOTCAGE_BACKOFF_SCALE", "1")
    try:
        v = float(raw)
    except ValueError:
        return 1.0
    return v if v >= 0 else 1.0


def _retry_after(headers: dict) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return max(0.0, float(v))
            except (TypeError, ValueError):
                return None
    return None


class _Base:
    """Shared retry loop. `_send` returns (status, headers, text) or raises NetworkError."""

    scripted = False

    def __init__(self, adapter):
        self.adapter = adapter
        self.calls = 0

    def _send(self, body: dict) -> tuple[int, dict, str]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _sleep(self, seconds: float) -> None:
        if not self.scripted and seconds > 0:
            time.sleep(seconds)

    def _redact(self, text: str) -> str:
        return text

    host = "the scripted model"

    def _provider_message(self, text: str) -> str:
        msg = text
        try:
            data = json.loads(text)
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                msg = err["message"]
            elif isinstance(err, str):
                msg = err
        except ValueError:
            pass
        return self._redact(" ".join(msg.split())[:500])

    def call(self, model: str | None, system: str | None, tools: list[dict], messages: list[dict], params: dict) -> Reply:
        self.calls += 1
        body = self.adapter.body(model, system, tools, messages, params)
        last = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            status = 0
            headers: dict = {}
            try:
                status, headers, text = self._send(body)
            except NetworkError as e:
                last = f"network error: {self._redact(str(e))}"
            else:
                if 200 <= status < 300:
                    try:
                        data = json.loads(text)
                    except ValueError:
                        raise ProviderError(f"the response from {self.host} isn't JSON: {self._redact(text[:300])}") from None
                    try:
                        reply = self.adapter.parse(data)
                    except ParseError as e:
                        if self.scripted and getattr(self.adapter, "name", "") == "openai_responses":
                            raise ProviderError(f"the scripted raw step {e}.") from None  # PRODUCT.md §3.6
                        raise ProviderError(f"can't read the response from {self.host}: {self._redact(str(e))}") from None
                    if reply.retry is None:
                        return reply
                    last = self._redact(reply.retry)  # a retryable `failed` status (0.3 SPEC §3): retried like a 5xx
                elif status == 429 or status >= 500:
                    last = f"HTTP {status}"
                else:
                    raise ProviderError(f"HTTP {status} from {self.host}: {self._provider_message(text)}")
            if attempt == MAX_ATTEMPTS:
                break
            delay = BACKOFF[attempt - 1] + random.uniform(0, 0.25 * BACKOFF[attempt - 1])
            if status == 429:
                ra = _retry_after(headers)
                if ra is not None:
                    delay = min(ra, RETRY_AFTER_CAP)
            self._sleep(delay * backoff_scale())
        raise ProviderError(f"gave up after {MAX_ATTEMPTS} attempts (last: {last})")


class LiveBackend(_Base):
    def __init__(self, adapter, key: str, base_url: str | None = None):
        super().__init__(adapter)
        self.key = key
        self.base = base_url or os.environ.get(adapter.base_env) or adapter.default_base
        self.host = urllib.parse.urlsplit(self.base).netloc or self.base

    def _redact(self, text: str) -> str:
        if self.key:
            text = text.replace(self.key, "[redacted]")
        return text

    def _send(self, body: dict) -> tuple[int, dict, str]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.adapter.url(self.base), data=data, headers=self.adapter.headers(self.key),
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            try:
                text = e.read().decode("utf-8", "replace")
            except Exception:
                text = ""
            return e.code, dict(e.headers.items()) if e.headers else {}, text
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            reason = getattr(e, "reason", e)
            cert = e if isinstance(e, ssl.SSLCertVerificationError) else reason
            if isinstance(cert, ssl.SSLCertVerificationError):
                # Never transient, so never retried (SPEC §17.1).
                detail = getattr(cert, "verify_message", None) or str(cert)
                raise ProviderError(f"TLS certificate check failed ({self._redact(detail)}). On python.org's macOS "
                                    'Python, run "Install Certificates.command"; or set SSL_CERT_FILE to a CA bundle.') \
                    from None
            raise NetworkError(str(reason)) from None


class ScriptedBackend(_Base):
    """Replays script steps, rendered into the provider's wire format and parsed like a live reply."""

    scripted = True

    def __init__(self, adapter, steps: list[dict], next_id: Callable[[str], str]):
        super().__init__(adapter)
        self.steps = steps
        self.pos = 0
        self.next_id = next_id

    @property
    def leftover(self) -> int:
        return len(self.steps) - self.pos

    def _send(self, body: dict) -> tuple[int, dict, str]:
        if self.pos >= len(self.steps):
            raise ScriptExhausted()
        step = self.steps[self.pos]
        self.pos += 1
        if "http_error" in step:
            code = step["http_error"]
            return code, {}, json.dumps({"error": {"message": f"scripted http_error {code}"}})
        if "raw" in step:
            return 200, {}, json.dumps(step["raw"], ensure_ascii=False)
        rendered: Any = self.adapter.render(step, self.next_id)
        return 200, {}, json.dumps(rendered, ensure_ascii=False)
