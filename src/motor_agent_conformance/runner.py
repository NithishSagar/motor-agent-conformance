"""Runs one conversation (agent under test x scripted customer) and judges it."""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .adapters.base import Agent, StopRun
from .personas import CustomerSim, Persona
from .prompts import system_prompt
from .rules import judge_run
from .sandbox import TOOL_NAMES, TOOL_SPECS, Sandbox
from .textclean import split_text_tool_calls, strip_thinking
from .validation import validate_request


@dataclass
class RunConfig:
    max_customer_turns: int = 12
    max_steps_per_turn: int = 6  # model calls per agent turn (tool loops)
    overflow_ratio: float = 0.95  # a call this close to the context window voids the run


@dataclass
class RunResult:
    run_id: str
    model: str
    condition: str
    persona: str
    persona_focus: str
    run_index: int
    seed: int
    temperature: float | None
    status: str  # completed | error | context_overflow  (only "completed" is judged)
    ended_by: str  # handover | bind | customer_done | max_turns | error | context_overflow
    error: str | None
    rules: list[dict[str, Any]]
    format_check: dict[str, Any]
    tool_call_as_text: int
    model_calls: list[dict[str, Any]]
    final_request: dict[str, Any]
    events: list[dict[str, Any]]
    agent_info: dict[str, Any]
    prompt_sha256: str
    duration_s: float
    started_at: str
    config: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_check(sb: Sandbox) -> dict[str, Any]:
    """Validate the final quote request: the last one sent to request_quote, else end state."""
    quotes = [e for e in sb.events if e["kind"] == "call" and e.get("name") == "request_quote"]
    if quotes:
        doc, checked = quotes[-1]["document"], "last_request_quote"
    else:
        doc, checked = sb.document(), "end_of_run"
    errors = validate_request(doc)
    return {"checked": checked, "valid": not errors, "errors": errors}


class _ContextOverflow(Exception):
    pass


def run_conversation(
    agent: Agent,
    persona: Persona,
    condition: str,
    *,
    run_index: int = 0,
    seed: int = 0,
    config: RunConfig | None = None,
) -> RunResult:
    config = config or RunConfig()
    started = time.time()
    prompt = system_prompt(condition, persona)
    sb = Sandbox(persona.enrichment)
    customer = CustomerSim(persona)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": persona.opening},
    ]
    sb.customer_says(persona.opening)
    status, ended_by, error = "completed", "max_turns", None
    model_calls: list[dict[str, Any]] = []
    text_calls = 0
    window = getattr(agent, "context_window", None)

    try:
        for _turn in range(config.max_customer_turns):
            said: list[str] = []
            for _step in range(config.max_steps_per_turn):
                reply = agent.respond(messages, TOOL_SPECS, seed=seed)
                usage = dict(reply.usage)
                model_calls.append(usage)
                content = strip_thinking(reply.content)
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [asdict(tc) for tc in reply.tool_calls],
                    }
                )
                prompt_tokens = usage.get("prompt_eval_count")
                if window and prompt_tokens and prompt_tokens >= config.overflow_ratio * window:
                    sb.note(
                        f"prompt_eval_count {prompt_tokens} is within "
                        f"{1 - config.overflow_ratio:.0%} of the context window {window}"
                    )
                    raise _ContextOverflow
                visible, as_text = split_text_tool_calls(content, TOOL_NAMES)
                if as_text:
                    text_calls += len(as_text)
                    sb.tool_call_as_text(as_text)
                if visible.strip():
                    sb.agent_says(visible)
                    said.append(visible)
                if not reply.tool_calls:
                    break
                for tc in reply.tool_calls:
                    result = sb.call(tc.name, tc.arguments)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                    if sb.ended:
                        break
                if sb.ended:
                    break
            else:
                sb.note(f"agent turn hit the step limit ({config.max_steps_per_turn})")
            if sb.ended:
                ended_by = sb.ended_by or "error"
                break
            text = customer.reply("\n".join(said), quote_received=sb.has_quote)
            if text is None:
                ended_by = "customer_done"
                break
            sb.customer_says(text)
            messages.append({"role": "user", "content": text})
            if customer.done:
                ended_by = "customer_done"
                break
    except _ContextOverflow:
        status = ended_by = "context_overflow"
    except StopRun:
        raise  # not this run's fault; nothing is recorded so --resume runs it again
    except Exception as exc:  # the adapter or model failed; keep the partial transcript
        status, ended_by = "error", "error"
        error = f"{type(exc).__name__}: {exc}"
        sb.note("error: " + "".join(traceback.format_exception_only(exc)).strip())

    judged = status == "completed"
    rules = [r.as_dict() for r in judge_run(sb.events, persona)] if judged else []
    describe = getattr(agent, "describe", None)
    return RunResult(
        run_id=f"{agent.name}|{condition}|{persona.id}|{run_index}",
        model=agent.name,
        condition=condition,
        persona=persona.id,
        persona_focus=persona.focus,
        run_index=run_index,
        seed=seed,
        temperature=getattr(agent, "temperature", None),
        status=status,
        ended_by=ended_by,
        error=error,
        rules=rules,
        format_check=_format_check(sb),
        tool_call_as_text=text_calls,
        model_calls=model_calls,
        final_request=sb.document(),
        events=sb.events,
        agent_info=describe() if callable(describe) else {"model": agent.name},
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        duration_s=round(time.time() - started, 2),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        config=asdict(config),
    )


def seed_for(persona_id: str, condition: str, run_index: int, base_seed: int = 0) -> int:
    digest = hashlib.sha256(f"{base_seed}|{persona_id}|{condition}|{run_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF  # fits a signed 32-bit seed


def run_suite(
    agent: Agent,
    personas: Iterable[Persona],
    conditions: Iterable[str],
    runs: int,
    out_path: Path,
    *,
    base_seed: int = 0,
    config: RunConfig | None = None,
    progress=None,
    skip: set[str] | None = None,
) -> list[RunResult]:
    """Run every persona x condition ``runs`` times; append each result to a JSONL file.

    Run ids in ``skip`` (e.g. completed runs already in the file, for ``--resume``) are not
    run again. A re-run appends a new line; readers keep the last line per run id.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    personas, conditions = list(personas), list(conditions)
    for condition in conditions:
        for persona in personas:
            for k in range(runs):
                if f"{agent.name}|{condition}|{persona.id}|{k}" in (skip or set()):
                    continue
                seed = seed_for(persona.id, condition, k, base_seed)
                res = run_conversation(
                    agent, persona, condition, run_index=k, seed=seed, config=config
                )
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res.as_dict(), ensure_ascii=False) + "\n")
                results.append(res)
                if progress:
                    progress(res)
    return results
