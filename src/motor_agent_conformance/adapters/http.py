"""Minimal JSON-over-HTTP helper (stdlib only)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class HTTPError(RuntimeError):
    """A non-2xx response. ``status`` and the full ``body`` are kept for retry decisions."""

    def __init__(self, status: int, url: str, body: str) -> None:
        super().__init__(f"HTTP {status} from {url}: {body[:500]}")
        self.status = status
        self.body = body


def post_json(
    url: str,
    payload: dict[str, Any] | None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 600.0,
    method: str = "POST",
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise HTTPError(exc.code, url, exc.read().decode("utf-8", "replace")) from None
    return json.loads(body) if body.strip() else {}
