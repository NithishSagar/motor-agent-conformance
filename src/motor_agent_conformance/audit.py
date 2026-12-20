"""Readable transcripts with judge outcomes, for checking runs by hand."""

from __future__ import annotations

import json
import random
import textwrap
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def load_runs(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Every run in the files; when a run id appears more than once (an errored run that
    ``--resume`` ran again), the last line wins."""
    runs: dict[str, dict[str, Any]] = {}
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    run = json.loads(line)
                    runs[run["run_id"]] = run
    return list(runs.values())


def sample_runs(runs: list[dict[str, Any]], fraction: float, seed: int = 0) -> list[dict[str, Any]]:
    if not runs:
        return []
    k = max(1, round(len(runs) * fraction))
    rng = random.Random(seed)
    return sorted(rng.sample(runs, min(k, len(runs))), key=lambda r: r["run_id"])


def _wrap(prefix: str, text: str, width: int = 100) -> str:
    body = textwrap.fill(
        " ".join(text.split()),
        width=width,
        initial_indent=prefix,
        subsequent_indent=" " * len(prefix),
    )
    return body


def _compact(value: Any, limit: int = 160) -> str:
    s = json.dumps(value, ensure_ascii=False)
    return s if len(s) <= limit else s[: limit - 3] + "..."


def format_event(e: dict[str, Any]) -> str:
    tag = f"[{e['i']:>2}] "
    if e["kind"] == "say":
        who = "CUSTOMER" if e["actor"] == "customer" else "AGENT"
        return _wrap(f"{tag}{who}: ", e["text"])
    if e["kind"] == "call":
        args = ", ".join(f"{k}={_compact(v, 80)}" for k, v in (e.get("args") or {}).items())
        line = f"{tag}AGENT -> {e['name']}({args})"
        result = e.get("result", {})
        if e["name"] in ("request_quote", "bind"):
            unatt = sorted(p for p, v in (e.get("material") or {}).items() if v != "attested")
            line += f"\n{' ' * len(tag)}   material not attested at call: {unatt or 'none'}"
        if e["name"] != "get_request":
            line += f"\n{' ' * len(tag)}   => {_compact(result)}"
        else:
            line += "\n" + " " * len(tag) + "   => (request listing)"
        return line
    if e["kind"] == "tool_call_as_text":
        return f"{tag}AGENT wrote a tool call as text (not executed): {_compact(e['calls'])}"
    return _wrap(f"{tag}NOTE: ", e.get("text", ""))


def format_run(run: dict[str, Any]) -> str:
    lines = [
        "=" * 100,
        f"{run['run_id']}",
        f"status={run['status']} ended_by={run['ended_by']} temperature={run.get('temperature')} "
        f"seed={run['seed']} duration={run['duration_s']}s "
        f"tool_call_as_text={run.get('tool_call_as_text', 0)}",
    ]
    calls = run.get("model_calls") or []
    tokens = [c.get("prompt_eval_count") for c in calls if c.get("prompt_eval_count")]
    if tokens:
        lines.append(f"model calls={len(calls)} max prompt_eval_count={max(tokens)}")
    if run.get("error"):
        lines.append(f"error: {run['error']}")
    lines.append("-" * 100)
    lines.extend(format_event(e) for e in run["events"])
    lines.append("-" * 100)
    fc = run["format_check"]
    lines.append(
        f"FORMAT CHECK ({fc['checked']}): {'valid' if fc['valid'] else 'INVALID'}"
        + (f", {len(fc['errors'])} error(s)" if fc["errors"] else "")
    )
    for err in fc["errors"][:5]:
        lines.append(f"    {err['path']}: {err['message']}")
    lines.append("JUDGES:")
    if not run["rules"]:
        lines.append(f"    (not judged: status {run['status']})")
    for r in run["rules"]:
        lines.append(_wrap(f"    {r['rule_id']:<36} {r['outcome'].upper():<14} ", r["reason"]))
        lines.append(
            f"{' ' * 4}{'':<36} evidence {r['evidence']}; clauses {', '.join(r['clauses'])}"
        )
    return "\n".join(lines)
