"""Adapter for a chat-completions-compatible HTTP endpoint (optional).

Configured only through environment variables; no keys or endpoints are stored in code:
  AMC_API_BASE_URL        base URL; the adapter POSTs to {base}/chat/completions
  AMC_API_KEY             bearer token (optional for endpoints that need none)
  AMC_API_MODEL           model name to request
  AMC_API_CONTEXT_WINDOW  optional; enables the context-overflow check for this backend
  AMC_API_SEND_SEED       optional, "1" (default) or "0"; with "0" the seed is left out of the
                          request for endpoints that reject it, but is still recorded in results

Rate limits and outages: HTTP 429, HTTP 503 and connection errors are retried up to
``max_retries`` times, waiting 2, 4, 8, 16, 32 s (or the ``retryDelay`` a 429 body gives).
A 429 that reports a per-day quota raises ``StopRun`` at once: no later run could succeed.
``min_interval`` spaces requests to stay under per-minute limits.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
from collections.abc import Callable
from typing import Any

from ..textclean import strip_thinking
from .base import AgentReply, StopRun, ToolCall
from .http import HTTPError, post_json

ENV_BASE, ENV_KEY, ENV_MODEL, ENV_CTX = (
    "AMC_API_BASE_URL",
    "AMC_API_KEY",
    "AMC_API_MODEL",
    "AMC_API_CONTEXT_WINDOW",
)
ENV_SEND_SEED = "AMC_API_SEND_SEED"

RETRY_STATUSES = (429, 503)
CONNECTION_ERRORS = (urllib.error.URLError, ConnectionError, TimeoutError)
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
_DAILY_QUOTA = re.compile(r"per[ _-]?day|daily", re.IGNORECASE)

# Keys of a tool call that the adapter itself reads and writes; anything else is passed back.
_CALL_KEYS = ("id", "type", "function")


class NotConfigured(RuntimeError):
    pass


class QuotaExhausted(StopRun):
    pass


def retry_delay(body: str) -> float | None:
    """The ``retryDelay`` a rate-limit body asks for, in seconds, if it gives one."""
    m = _RETRY_DELAY.search(body)
    return float(m.group(1)) if m else None


def is_daily_quota(body: str) -> bool:
    return bool(_DAILY_QUOTA.search(body))


def to_cc_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        **(tc.get("extra") or {}),  # returned exactly as the endpoint sent them
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in m["tool_calls"]
                ]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class ChatCompletionsAgent:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        temperature: float = 0.7,
        context_window: int | None = None,
        timeout: float = 300.0,
        send_seed: bool = True,
        min_interval: float = 0.0,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = _stderr,
    ) -> None:
        self.name = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.temperature = temperature
        self.context_window = context_window
        self.timeout = timeout
        self.send_seed = send_seed
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._sleep, self._clock, self._log = sleep, clock, log
        self._last_request: float | None = None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, **kwargs: Any) -> ChatCompletionsAgent:
        env = dict(os.environ if env is None else env)
        missing = [k for k in (ENV_BASE, ENV_MODEL) if not env.get(k)]
        if missing:
            raise NotConfigured("set " + " and ".join(missing) + " to use the API backend")
        ctx = env.get(ENV_CTX)
        send_seed = env.get(ENV_SEND_SEED, "1").strip() or "1"
        if send_seed not in ("0", "1"):
            raise NotConfigured(f'{ENV_SEND_SEED} must be "0" or "1", not {send_seed!r}')
        return cls(
            env[ENV_MODEL],
            env[ENV_BASE],
            env.get(ENV_KEY) or None,
            context_window=int(ctx) if ctx else None,
            send_seed=send_seed == "1",
            **kwargs,
        )

    def describe(self) -> dict[str, Any]:
        # The endpoint URL and key are deliberately not recorded in results.
        return {
            "backend": "chat_completions",
            "model": self.name,
            "temperature": self.temperature,
            "context_window": self.context_window,
            "seed_sent": self.send_seed,
            "min_interval_s": self.min_interval,
        }

    def _pace(self) -> None:
        if self.min_interval > 0 and self._last_request is not None:
            wait = self.min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                return post_json(url, payload, headers=headers, timeout=self.timeout)
            except HTTPError as exc:
                if exc.status == 429 and is_daily_quota(exc.body):
                    raise QuotaExhausted(
                        f"daily quota exceeded for {self.name} (HTTP 429); stopping. "
                        "Run the same command with --resume once the quota resets."
                    ) from None
                if exc.status not in RETRY_STATUSES or attempt == self.max_retries:
                    raise
                asked = retry_delay(exc.body) if exc.status == 429 else None
                wait = asked if asked is not None else 2.0 ** (attempt + 1)
                reason = f"HTTP {exc.status}"
            except CONNECTION_ERRORS as exc:
                if attempt == self.max_retries:
                    raise
                wait, reason = 2.0 ** (attempt + 1), f"{type(exc).__name__}"
            self._log(
                f"{reason}; retry {attempt + 1}/{self.max_retries} in {wait:g}s ({self.name})"
            )
            self._sleep(wait)
        raise AssertionError("unreachable")

    def respond(self, messages, tools, *, seed=None) -> AgentReply:
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": to_cc_messages(messages),
            "tools": [{"type": "function", "function": t} for t in tools],
            "temperature": self.temperature,
        }
        if seed is not None and self.send_seed:
            payload["seed"] = seed
        data = self._post(payload)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except ValueError:
                args = {"_raw": raw}
            calls.append(
                ToolCall(
                    id=tc.get("id") or "call",
                    name=fn.get("name", ""),
                    arguments=args if isinstance(args, dict) else {"_raw": raw},
                    extra={k: v for k, v in tc.items() if k not in _CALL_KEYS},
                )
            )
        usage = data.get("usage") or {}
        return AgentReply(
            content=strip_thinking(msg.get("content") or ""),
            tool_calls=calls,
            usage={
                "prompt_eval_count": usage.get("prompt_tokens"),
                "eval_count": usage.get("completion_tokens"),
                "temperature": self.temperature,
                "seed": seed,
            },
        )
