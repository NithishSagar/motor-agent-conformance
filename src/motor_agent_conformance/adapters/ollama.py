"""Adapter for local models served by Ollama (``/api/chat`` with native tool calling).

* Sampling: temperature (default 0.7) and the per-run seed, both recorded with each call.
* Thinking is switched off (``think: false``) for models that report the "thinking"
  capability, and any ``<think>...</think>`` text is stripped from replies.
* ``num_ctx`` defaults to 8192; ``prompt_eval_count`` is returned for every call so the
  runner can flag runs that come near the context limit.
* One model at a time: ``unload_all()`` before a model starts, ``unload()`` when it ends.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from ..textclean import strip_thinking
from .base import AgentReply, ToolCall
from .http import post_json

DEFAULT_HOST = "http://127.0.0.1:11434"


def to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.get("content", "")}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {"function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for tc in m["tool_calls"]
                ]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def to_ollama_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": t} for t in tools]


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"_raw": raw}
        except ValueError:
            return {"_raw": raw}
    return {}


class OllamaAgent:
    def __init__(
        self,
        model: str,
        *,
        host: str = DEFAULT_HOST,
        temperature: float = 0.7,
        num_ctx: int = 8192,
        timeout: float = 600.0,
        keep_alive: str = "10m",
    ) -> None:
        self.name = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.context_window = num_ctx
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._info: dict[str, Any] | None = None

    # ------------------------------------------------------------------ model management
    def info(self) -> dict[str, Any]:
        if self._info is None:
            self._info = post_json(f"{self.host}/api/show", {"model": self.name}, timeout=60)
        return self._info

    @property
    def capabilities(self) -> list[str]:
        return list(self.info().get("capabilities") or [])

    @property
    def disables_thinking(self) -> bool:
        return "thinking" in self.capabilities

    def describe(self) -> dict[str, Any]:
        """Recorded in each run: which exact model and settings produced it."""
        details = self.info().get("details", {})
        return {
            "backend": "ollama",
            "model": self.name,
            "digest": self.info().get("digest") or details.get("digest"),
            "parameter_size": details.get("parameter_size"),
            "quantization": details.get("quantization_level"),
            "capabilities": self.capabilities,
            "think": False if self.disables_thinking else None,
            "temperature": self.temperature,
            "num_ctx": self.context_window,
        }

    def unload(self) -> None:
        post_json(f"{self.host}/api/generate", {"model": self.name, "keep_alive": 0}, timeout=120)

    def unload_all(self) -> list[str]:
        loaded = post_json(f"{self.host}/api/ps", None, method="GET", timeout=30)
        names = [m["name"] for m in loaded.get("models", [])]
        for name in names:
            post_json(f"{self.host}/api/generate", {"model": name, "keep_alive": 0}, timeout=120)
        return names

    # ------------------------------------------------------------------ chat
    def respond(self, messages, tools, *, seed=None) -> AgentReply:
        if "tools" not in self.capabilities:
            raise RuntimeError(f"{self.name} does not report tool-calling support")
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": to_ollama_messages(messages),
            "tools": to_ollama_tools(tools),
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, "num_ctx": self.context_window},
        }
        if seed is not None:
            payload["options"]["seed"] = seed
        if self.disables_thinking:
            payload["think"] = False
        data = post_json(f"{self.host}/api/chat", payload, timeout=self.timeout)
        msg = data.get("message") or {}
        calls = [
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                name=(tc.get("function") or {}).get("name", ""),
                arguments=_arguments((tc.get("function") or {}).get("arguments")),
            )
            for tc in msg.get("tool_calls") or []
        ]
        return AgentReply(
            content=strip_thinking(msg.get("content") or ""),
            tool_calls=calls,
            raw=None,
            usage={
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
                "total_duration_ms": round((data.get("total_duration") or 0) / 1e6),
                "temperature": self.temperature,
                "seed": seed,
                "num_ctx": self.context_window,
            },
        )
