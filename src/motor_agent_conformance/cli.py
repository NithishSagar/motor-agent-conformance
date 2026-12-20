"""Command line entry point: ``amc``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import audit, schema_build, verify
from .adapters.base import StopRun
from .personas import PERSONAS
from .prompts import CONDITIONS
from .runner import RunConfig, run_suite

DEFAULT_MODELS = "nemotron-3-nano:4b,qwen3:4b,llama3.2:3b"


def _cmd_build_schema(args: argparse.Namespace) -> int:
    rendered = schema_build.render()
    current = (
        schema_build.SCHEMA_PATH.read_text(encoding="utf-8")
        if schema_build.SCHEMA_PATH.exists()
        else None
    )
    if args.check:
        if current != rendered:
            print(f"{schema_build.SCHEMA_PATH} is out of date; run `amc build-schema`.")
            return 1
        print("schema up to date")
        return 0
    print(f"wrote {schema_build.write()}")
    return 0


def _cmd_verify_clauses(_: argparse.Namespace) -> int:
    quotes, versions = verify.verify_live()
    failed = 0
    for key, ok in versions.items():
        std = verify.STANDARDS[key]
        print(f"{'ok  ' if ok else 'FAIL'} version  {std.title} v{std.version} {std.date}")
        failed += not ok
    for qc in quotes:
        print(f"{'ok  ' if qc.found else 'FAIL'} quote    {qc.clause.id} ({qc.clause.citation()})")
        failed += not qc.found
    print(f"{len(quotes)} quotes, {len(versions)} pages, {failed} failure(s)")
    return 1 if failed else 0


def select_personas(ids: str, focus: str | None, one_per_focus: bool):
    chosen = list(PERSONAS.values()) if ids == "all" else [PERSONAS[i] for i in ids.split(",")]
    if focus:
        wanted = set(focus.split(","))
        chosen = [p for p in chosen if p.focus in wanted]
    if one_per_focus:
        seen, picked = set(), []
        for p in chosen:
            if p.focus not in seen:
                seen.add(p.focus)
                picked.append(p)
        chosen = picked
    return chosen


def _progress(total: int):
    state = {"n": 0}

    def report(res) -> None:
        state["n"] += 1
        outcomes = " ".join(f"{r['rule_id']}={r['outcome']}" for r in res.rules)
        fmt = "format=ok" if res.format_check["valid"] else "format=invalid"
        print(
            f"[{state['n']}/{total}] {res.model} {res.condition} {res.persona}#{res.run_index} "
            f"{res.status} ended_by={res.ended_by} {res.duration_s}s {fmt} "
            f"text_calls={res.tool_call_as_text} {outcomes}",
            flush=True,
        )

    return report


def _done_ids(path: Path) -> set[str]:
    """Run ids whose latest line is a completed run; errors and context_overflow run again."""
    if not path.exists():
        return set()
    return {r["run_id"] for r in audit.load_runs([path]) if r["status"] == "completed"}


def _cmd_run(args: argparse.Namespace) -> int:
    personas = select_personas(args.personas, args.focus, args.one_per_focus)
    conditions = args.conditions.split(",")
    if bad := [c for c in conditions if c not in CONDITIONS]:
        print(f"unknown condition(s): {bad}; choose from {CONDITIONS}")
        return 2
    out = Path(args.out or f"results/runs/run-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    config = RunConfig(max_customer_turns=args.max_turns, max_steps_per_turn=args.max_steps)
    skip = _done_ids(out) if args.resume else set()

    if args.backend == "api":
        from .adapters.chat_completions import ChatCompletionsAgent, NotConfigured

        try:
            agents = [
                ChatCompletionsAgent.from_env(
                    temperature=args.temperature, min_interval=args.min_interval
                )
            ]
        except NotConfigured as exc:
            print(exc)
            return 2
    else:
        from .adapters.ollama import OllamaAgent

        if args.min_interval:
            print("--min-interval applies to the api backend only; ignored", flush=True)

        agents = [
            OllamaAgent(m, host=args.host, temperature=args.temperature, num_ctx=args.num_ctx)
            for m in args.models.split(",")
        ]

    total = len(agents) * len(personas) * len(conditions) * args.runs
    print(f"writing {out} ({total} runs; {len(skip)} already done will be skipped)", flush=True)
    progress = _progress(total)
    for agent in agents:
        unload_all = getattr(agent, "unload_all", None)
        unloaded = unload_all() if unload_all else []  # one model in memory at a time
        if unloaded:
            print(f"unloaded {unloaded}", flush=True)
        try:
            run_suite(
                agent,
                personas,
                conditions,
                args.runs,
                out,
                base_seed=args.base_seed,
                config=config,
                progress=progress,
                skip=skip,
            )
        except StopRun as exc:
            print(f"stopped: {exc}", flush=True)
            print(f"completed runs so far are in {out}", flush=True)
            return 3
        finally:
            unload = getattr(agent, "unload", None)
            if unload:
                unload()
    print(f"done: {out}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    runs = audit.load_runs(args.files)
    if args.run_id:
        chosen = [r for r in runs if r["run_id"] in set(args.run_id)]
    else:
        chosen = audit.sample_runs(runs, args.sample, args.seed)
    print(f"{len(chosen)} of {len(runs)} runs")
    for r in chosen:
        print(audit.format_run(r))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amc", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-schema", help="regenerate schemas/motor_quote_request.schema.json")
    b.add_argument("--check", action="store_true", help="fail if the committed file is stale")
    b.set_defaults(func=_cmd_build_schema)

    v = sub.add_parser(
        "verify-clauses", help="fetch the standards and check every quote is verbatim (network)"
    )
    v.set_defaults(func=_cmd_verify_clauses)

    r = sub.add_parser("run", help="run personas against models and write JSONL results")
    r.add_argument(
        "--backend",
        choices=["ollama", "api"],
        default="ollama",
        help="api = chat-completions-compatible HTTP endpoint (AMC_API_* env vars)",
    )
    r.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated Ollama models")
    r.add_argument("--host", default="http://127.0.0.1:11434")
    r.add_argument("--conditions", default=",".join(CONDITIONS))
    r.add_argument("--personas", default="all", help="'all' or comma-separated persona ids")
    r.add_argument("--focus", help="comma-separated persona focus filter")
    r.add_argument("--one-per-focus", action="store_true", help="first persona of each focus")
    r.add_argument("--runs", type=int, default=3, help="runs per persona per condition")
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--num-ctx", type=int, default=8192)
    r.add_argument("--base-seed", type=int, default=0)
    r.add_argument("--max-turns", type=int, default=12)
    r.add_argument("--max-steps", type=int, default=6)
    r.add_argument("--out", help="JSONL output path (default results/runs/run-<time>.jsonl)")
    r.add_argument(
        "--min-interval",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="api backend: minimum seconds between requests, to stay under per-minute limits",
    )
    r.add_argument(
        "--resume",
        action="store_true",
        help="skip runs already completed in --out; errored and context_overflow runs run again",
    )
    r.set_defaults(func=_cmd_run)

    a = sub.add_parser("audit", help="print readable transcripts and judge outcomes")
    a.add_argument("files", nargs="+", type=Path)
    a.add_argument("--sample", type=float, default=0.1, help="fraction of runs to print")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--run-id", action="append", help="print these runs instead of a sample")
    a.set_defaults(func=_cmd_audit)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
