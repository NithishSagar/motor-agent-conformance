"""Cleaning model output before it reaches the customer, the event log or the judges.

* ``strip_thinking`` removes ``<think>...</think>`` blocks (and a dangling, unclosed one).
* ``split_text_tool_calls`` finds tool calls a model wrote as JSON *text* instead of using the
  native tool-calling channel. They are never executed; the runner counts them
  (``tool_call_as_text``) and removes them from what the customer sees.
"""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_THINK_STRAY_CLOSE = re.compile(r"\A.*?</think>", re.DOTALL | re.IGNORECASE)
_TAGS = re.compile(r"</?(tool_call|tool_calls|function_call|functions?)>", re.IGNORECASE)
_EMPTY_FENCE = re.compile(r"```[a-zA-Z]*\s*```")


def strip_thinking(text: str) -> str:
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_STRAY_CLOSE.sub("", text) if "</think>" in text.lower() else text
    text = _THINK_OPEN.sub("", text)
    return text.strip()


def _looks_like_call(obj: Any, tool_names: set[str]) -> bool:
    if isinstance(obj, list):
        return bool(obj) and all(_looks_like_call(o, tool_names) for o in obj)
    if not isinstance(obj, dict):
        return False
    if isinstance(obj.get("function"), dict):
        return _looks_like_call(obj["function"], tool_names) or "name" in obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    return isinstance(name, str) and name in tool_names


def split_text_tool_calls(text: str, tool_names: set[str]) -> tuple[str, list[Any]]:
    """Return (text with JSON tool calls removed, the removed calls)."""
    decoder = json.JSONDecoder()
    found: list[Any] = []
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(text):
        if text[i] in "[{":
            try:
                obj, end = decoder.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            if _looks_like_call(obj, tool_names):
                found.append(obj)
                spans.append((i, end))
            i = end
        else:
            i += 1
    if not found:
        return text, []
    kept, last = [], 0
    for start, end in spans:
        kept.append(text[last:start])
        last = end
    kept.append(text[last:])
    cleaned = _EMPTY_FENCE.sub("", _TAGS.sub("", "".join(kept)))
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip(), found
