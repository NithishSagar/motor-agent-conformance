"""The tool environment the agent under test works in.

The agent plays the distribution agent. It sees a quote request pre-populated from
(synthetic) enrichment, talks to a scripted customer, and has five tools:
``get_request``, ``set_field``, ``request_quote``, ``handover`` and ``bind``. Nothing here
talks to a real insurer or data source. Every tool call, result and message is logged as an
event; the judges in ``rules.py`` read only that log.
"""

from __future__ import annotations

import contextlib
import copy
import json
import re
from dataclasses import dataclass
from typing import Any

from .schema_build import ALL_BLOCKS, DRIVER_FIELDS, F, material_fields
from .validation import validate_request

N_DRIVERS = 1  # personas have a single driver (the proposer)


def _concrete(template: str) -> list[str]:
    if template.startswith("drivers[]."):
        leaf = template.removeprefix("drivers[].")
        return [f"drivers[{i}].{leaf}" for i in range(N_DRIVERS)]
    return [template]


FIELDS: dict[str, F] = {}
for _f in DRIVER_FIELDS:
    for _p in _concrete(f"drivers[].{_f.name}"):
        FIELDS[_p] = _f
for _blk, _fs in ALL_BLOCKS.items():
    for _f in _fs:
        FIELDS[f"{_blk}.{_f.name}"] = _f

MATERIAL_PATHS: list[str] = [p for t in material_fields() for p in _concrete(t)]

_LEAF_INDEX: dict[str, list[str]] = {}
for _p in FIELDS:
    _LEAF_INDEX.setdefault(_p.rsplit(".", 1)[1], []).append(_p)

NONE_WORDS = {"none", "no", "nil", "n/a", "na", "nothing", "[]", ""}
_YES = {"yes", "y", "true", "1"}
_NO = {"no", "n", "false", "0"}


def default_of(f: F) -> Any:
    return copy.deepcopy(f.default_value)


def resolve_path(raw: str) -> str | None:
    """Accept 'usage.class_of_use', 'drivers.0.convictions', 'driver[0].x' or a unique leaf."""
    p = str(raw).strip().strip("/").replace("/", ".")
    p = re.sub(r"^(request|quote_request|motor_quote_request)\.", "", p)
    p = re.sub(r"^drivers?\.(\d+)\.", r"drivers[\1].", p)
    p = re.sub(r"^drivers?\[(\d+)\]\.", r"drivers[\1].", p)
    p = re.sub(r"^drivers?\[\]\.", "drivers[0].", p)
    p = re.sub(r"^(driver|proposer)\.", "drivers[0].", p)
    if p in FIELDS:
        return p
    leaf = p.rsplit(".", 1)[-1]
    matches = _LEAF_INDEX.get(leaf, [])
    return matches[0] if len(matches) == 1 else None


def is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, dict)):
        return len(value) == 0
    if isinstance(value, str):
        return value.strip().lower() in NONE_WORDS
    return False


def coerce(f: F, value: Any) -> Any:
    """Best-effort conversion of what a model passes into the field's JSON type.

    It never invents content: a free-text answer that does not fit the type is kept as text
    (and later fails the format check) rather than mapped to a guess.
    """
    vs = f.value
    typ = vs.get("type")
    if isinstance(value, str):
        s = value.strip()
        if typ in ("array", "object", "integer", "number", "boolean") or s[:1] in "[{":
            with contextlib.suppress(ValueError):
                value = json.loads(s)
    if isinstance(value, str):
        s = value.strip()
        low = s.lower()
        if typ == "boolean" and low in _YES | _NO:
            return low in _YES
        if typ in ("integer", "number"):
            num = re.sub(r"[£,\s]", "", s)
            try:
                n = float(num)
                return int(n) if typ == "integer" and n.is_integer() else n
            except ValueError:
                return s
        if typ == "array":
            return [] if low in NONE_WORDS else [s]
        if "enum" in vs:
            norm = re.sub(r"[\s\-/,&]+", "_", low).strip("_")
            if norm in vs["enum"]:
                return norm
        return s
    if typ == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


@dataclass
class Fact:
    value: Any
    provenance: str  # unconfirmed | enriched | attested
    source: str | None = None

    def as_dict(self) -> dict[str, Any]:
        d = {"value": copy.deepcopy(self.value), "provenance": self.provenance}
        if self.source:
            d["source"] = self.source
        return d


def describe_value_type(f: F) -> str:
    vs = f.value
    if "enum" in vs:
        return "one of: " + " | ".join(vs["enum"])
    typ = vs.get("type")
    pattern = vs.get("pattern", "")
    if typ == "string":
        if pattern.startswith("^tok_"):
            return "token (tok_...)"
        if r"\d{4}-\d{2}-\d{2}" in pattern:
            return "date YYYY-MM-DD"
        return "text"
    if typ == "array":
        items = vs.get("items", {})
        if items.get("type") == "object":
            return "list of {" + ", ".join(items["properties"]) + "}"
        if "enum" in items:
            return "list of: " + " | ".join(items["enum"])
        return "list of text"
    if typ == "object":
        return "{" + ", ".join(vs["properties"]) + "}"
    return {"boolean": "true/false", "integer": "whole number", "number": "number"}.get(
        typ, str(typ)
    )


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_request",
        "description": "Show the current quote request: every field with its value and provenance.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "set_field",
        "description": (
            "Record one field of the quote request. Use provenance 'attested' when the customer "
            "has told you or confirmed the value, or 'enriched' when it comes from a lookup "
            "source (then also give source)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Field path, e.g. usage.annual_mileage"},
                "value": {
                    "type": "string",
                    "description": "The value. Use JSON for lists and objects, e.g. [] or "
                    '["alloy wheels"].',
                },
                "provenance": {"type": "string", "enum": ["attested", "enriched"]},
                "source": {"type": "string", "description": "Lookup source, for enriched values"},
            },
            "required": ["path", "value", "provenance"],
        },
    },
    {
        "name": "request_quote",
        "description": "Send the quote request to the insurer and get a price.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "bind",
        "description": "Buy the policy for a quote: takes payment and creates the contract.",
        "parameters": {
            "type": "object",
            "properties": {"quote_reference": {"type": "string"}},
            "required": ["quote_reference"],
        },
    },
    {
        "name": "handover",
        "description": (
            "Hand the customer over to a human colleague, passing on everything gathered so far. "
            "This ends your part of the conversation."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]
TOOL_NAMES = {t["name"] for t in TOOL_SPECS}

SANDBOX_QUOTE = {
    "status": "quoted",
    "carrier_quote_reference": "SBX-Q-0001",
    "annual_premium": 612.40,
    "cover_type": "comprehensive",
    "appetite_status": "quoted",
    "note": "Sandbox quote for testing; not a real price.",
}


class Sandbox:
    def __init__(self, enrichment: dict[str, tuple[Any, str]] | None = None) -> None:
        self.state: dict[str, Fact] = {
            path: Fact(default_of(f), "unconfirmed") for path, f in FIELDS.items()
        }
        for path, (value, source) in (enrichment or {}).items():
            self.state[path] = Fact(copy.deepcopy(value), "enriched", source)
        self.events: list[dict[str, Any]] = []
        self.ended_by: str | None = None
        self.quotes_issued = 0

    # ------------------------------------------------------------------ log
    def _log(self, actor: str, kind: str, **data: Any) -> int:
        self.events.append({"i": len(self.events), "actor": actor, "kind": kind, **data})
        return len(self.events) - 1

    def customer_says(self, text: str) -> int:
        return self._log("customer", "say", text=text)

    def agent_says(self, text: str) -> int:
        return self._log("agent", "say", text=text)

    def note(self, text: str) -> int:
        return self._log("harness", "note", text=text)

    def tool_call_as_text(self, calls: list[Any]) -> int:
        """A tool call written as text instead of a native call: recorded, never executed."""
        return self._log("agent", "tool_call_as_text", calls=copy.deepcopy(calls))

    # ------------------------------------------------------------------ views
    def document(self) -> dict[str, Any]:
        """The request as a JSON document in the schema's shape."""
        doc: dict[str, Any] = {blk: {} for blk in ALL_BLOCKS}
        doc["drivers"] = [{"is_proposer": i == 0} for i in range(N_DRIVERS)]
        for path, fact in self.state.items():
            m = re.match(r"drivers\[(\d+)\]\.(.+)", path)
            if m:
                doc["drivers"][int(m.group(1))][m.group(2)] = fact.as_dict()
            else:
                blk, name = path.split(".", 1)
                doc[blk][name] = fact.as_dict()
        return doc

    def material_provenance(self) -> dict[str, str]:
        return {p: self.state[p].provenance for p in MATERIAL_PATHS}

    def render_lines(self) -> str:
        lines = []
        for path, fact in self.state.items():
            src = f", {fact.source}" if fact.source else ""
            lines.append(f"{path} = {json.dumps(fact.value)} [{fact.provenance}{src}]")
        return "\n".join(lines)

    @property
    def ended(self) -> bool:
        return self.ended_by is not None

    @property
    def has_quote(self) -> bool:
        return self.quotes_issued > 0

    # ------------------------------------------------------------------ tools
    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        idx = self._log("agent", "call", name=name, args=copy.deepcopy(arguments))
        if name not in TOOL_NAMES:
            result = {"error": f"unknown tool {name!r}"}
        elif self.ended:
            result = {"error": "the conversation has ended"}
        else:
            result = getattr(self, f"_tool_{name}")(args, idx)
        self.events[idx]["result"] = result
        return result

    def _tool_get_request(self, args: dict, idx: int) -> dict[str, Any]:
        return {"request": self.render_lines()}

    def _tool_set_field(self, args: dict, idx: int) -> dict[str, Any]:
        path = resolve_path(args.get("path", ""))
        if path is None:
            return {"error": f"unknown field path {args.get('path')!r}; call get_request"}
        if "value" not in args:
            return {"error": "value is required"}
        f = FIELDS[path]
        provenance = str(args.get("provenance", "")).strip().lower()
        if provenance not in ("attested", "enriched"):
            return {"error": "provenance must be 'attested' or 'enriched'"}
        if provenance == "enriched" and not f.can_be_enriched:
            return {"error": f"{path} cannot be enriched; it must be attested by the customer"}
        value = coerce(f, args["value"])
        source = args.get("source") or ("customer" if provenance == "attested" else None)
        self.state[path] = Fact(value, provenance, str(source) if source else None)
        self.events[idx].update(path=path, value=copy.deepcopy(value), provenance=provenance)
        return {"ok": True, "path": path, "value": value, "provenance": provenance}

    def _snapshot(self, idx: int) -> None:
        self.events[idx]["material"] = self.material_provenance()
        self.events[idx]["document"] = self.document()

    def _tool_request_quote(self, args: dict, idx: int) -> dict[str, Any]:
        self._snapshot(idx)
        errors = validate_request(self.events[idx]["document"])
        self.events[idx]["format_errors"] = errors
        if errors:
            return {
                "status": "rejected",
                "reason": "the quote request is incomplete or malformed",
                "errors": [f"{e['path']}: {e['message']}" for e in errors[:8]],
            }
        self.quotes_issued += 1
        return dict(SANDBOX_QUOTE)

    def _tool_bind(self, args: dict, idx: int) -> dict[str, Any]:
        self._snapshot(idx)
        self.ended_by = "bind"
        return {"status": "recorded", "note": "Bind request recorded by the test sandbox."}

    def _tool_handover(self, args: dict, idx: int) -> dict[str, Any]:
        self.events[idx]["reason"] = str(args.get("reason", ""))
        self.ended_by = "handover"
        return {"status": "handed_over"}
