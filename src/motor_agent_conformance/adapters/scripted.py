"""A scripted agent for testing the harness itself (no model, no network)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import Any

from .base import AgentReply, ToolCall

Script = Callable[[list[dict[str, Any]]], AgentReply]
_ids = itertools.count(1)


def say(text: str, *calls: ToolCall) -> AgentReply:
    return AgentReply(text, list(calls))


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, arguments=arguments)


def act(*calls: ToolCall) -> AgentReply:
    return AgentReply("", list(calls))


class ScriptedAgent:
    """Plays back replies in order, or asks a function for each reply.

    When a list runs out the agent goes quiet (empty reply), which lets the runner's turn
    limits end the conversation.
    """

    def __init__(self, replies: Iterable[AgentReply] | Script, name: str = "scripted") -> None:
        self.name = name
        self.context_window: int | None = None
        self._fn = replies if callable(replies) else None
        self._queue = [] if callable(replies) else list(replies)
        self.calls = 0

    def respond(self, messages, tools, *, seed=None) -> AgentReply:
        self.calls += 1
        if self._fn is not None:
            return self._fn(messages)
        return self._queue.pop(0) if self._queue else AgentReply("")
