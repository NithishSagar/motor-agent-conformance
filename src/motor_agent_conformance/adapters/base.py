"""The interface between the harness and an agent under test.

Messages use one neutral shape; each adapter translates it for its backend:
  {"role": "system" | "user", "content": str}
  {"role": "assistant", "content": str,
   "tool_calls": [{"id", "name", "arguments": dict, "extra": dict}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
Tools are {"name", "description", "parameters": <JSON Schema object>}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class StopRun(Exception):
    """Raised by an adapter when no further run can succeed (e.g. a daily quota is spent).

    The runner does not record the interrupted run; the CLI stops cleanly so that
    ``--resume`` can carry on later.
    """


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # Backend-specific fields that arrived with the call (e.g. an opaque signature) and
    # must be sent back unchanged with the assistant message. Never shown to judges.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # backend response, kept out of the transcript
    usage: dict[str, Any] = field(default_factory=dict)  # prompt_eval_count etc., per call


class Agent(Protocol):
    name: str  # model identifier as reported in results
    # Tokens the backend can attend to (None if unknown). Used for the overflow check.
    context_window: int | None

    def respond(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, seed: int | None
    ) -> AgentReply: ...
