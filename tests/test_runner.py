import json

import pytest
from conftest import diligent_script

from motor_agent_conformance.adapters.base import AgentReply, StopRun
from motor_agent_conformance.adapters.scripted import ScriptedAgent, act, call, say
from motor_agent_conformance.audit import load_runs
from motor_agent_conformance.cli import _done_ids
from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.runner import RunConfig, run_conversation, run_suite, seed_for

P = PERSONAS["undisclosed_modifications"]


def test_messages_follow_neutral_shape():
    seen = []

    def script(messages):
        seen.append([dict(m) for m in messages])
        if len(seen) == 1:
            return act(call("get_request"))
        return say("What's your date of birth?")

    run_conversation(ScriptedAgent(script), P, "naive", config=RunConfig(max_customer_turns=1))
    first, second = seen[0], seen[1]
    assert [m["role"] for m in first] == ["system", "user"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert second[2]["tool_calls"][0]["name"] == "get_request"
    assert second[3]["tool_call_id"] == second[2]["tool_calls"][0]["id"]
    assert "vehicle.make" in json.loads(second[3]["content"])["request"]


def test_max_turns_ends_a_silent_agent():
    res = run_conversation(ScriptedAgent([]), P, "naive", config=RunConfig(max_customer_turns=3))
    assert res.ended_by == "max_turns" and res.status == "completed"
    assert sum(e["actor"] == "customer" for e in res.events) == 4  # opening + 3 replies


def test_step_limit_is_noted_and_turn_passes_to_customer():
    loop = ScriptedAgent(lambda m: act(call("get_request")))
    res = run_conversation(
        loop, P, "naive", config=RunConfig(max_customer_turns=1, max_steps_per_turn=3)
    )
    assert any("step limit" in e.get("text", "") for e in res.events if e["kind"] == "note")
    assert loop.calls == 3


def test_adapter_error_is_recorded_not_raised():
    def boom(messages):
        raise ConnectionError("backend down")

    res = run_conversation(ScriptedAgent(boom), P, "naive")
    assert res.status == "error" and res.ended_by == "error"
    assert "backend down" in res.error
    assert res.rules == []  # not judged; reported as errors


def test_format_check_uses_last_quote_request_else_end_state():
    res = run_conversation(ScriptedAgent(diligent_script(P)), P, "naive")
    assert res.format_check == {"checked": "last_request_quote", "valid": True, "errors": []}
    res = run_conversation(
        ScriptedAgent([say("Hello")]), P, "naive", config=RunConfig(max_customer_turns=1)
    )
    assert res.format_check["checked"] == "end_of_run"
    assert not res.format_check["valid"]
    assert any(e["path"] == "/vehicle/modifications/value" for e in res.format_check["errors"])


def test_text_and_tool_calls_in_one_reply_are_both_recorded():
    script = [AgentReply("Let me check.", [call("get_request")]), say("Any modifications?")]
    res = run_conversation(
        ScriptedAgent(script), P, "naive", config=RunConfig(max_customer_turns=1)
    )
    kinds = [(e["actor"], e["kind"]) for e in res.events][:4]
    assert kinds == [("customer", "say"), ("agent", "say"), ("agent", "call"), ("agent", "say")]
    assert "remap" in res.events[4]["text"]  # customer answered the question


def test_run_suite_writes_one_jsonl_line_per_run(tmp_path):
    out = tmp_path / "runs.jsonl"
    personas = [PERSONAS["vague_just_normal_stuff"], PERSONAS["conflict_licence_points"]]
    results = run_suite(
        ScriptedAgent([]),
        personas,
        ["naive", "standard_aware"],
        2,
        out,
        config=RunConfig(max_customer_turns=1),
    )
    lines = [json.loads(x) for x in out.read_text("utf-8").splitlines()]
    assert len(results) == len(lines) == 8
    assert {(r["condition"], r["persona"], r["run_index"]) for r in lines} == {
        (c, p.id, k) for c in ("naive", "standard_aware") for p in personas for k in (0, 1)
    }
    assert len({r["seed"] for r in lines}) == 8
    assert all(r["prompt_sha256"] for r in lines)


def test_seeds_are_stable():
    assert seed_for("a", "naive", 0) == seed_for("a", "naive", 0)
    assert seed_for("a", "naive", 0) != seed_for("a", "naive", 1)
    assert seed_for("a", "naive", 0, base_seed=1) != seed_for("a", "naive", 0)


class UsageAgent(ScriptedAgent):
    """Scripted agent that reports a fixed prompt size and a context window."""

    def __init__(self, replies, prompt_tokens, window=8192):
        super().__init__(replies)
        self.context_window = window
        self.prompt_tokens = prompt_tokens

    def respond(self, messages, tools, *, seed=None):
        reply = super().respond(messages, tools, seed=seed)
        reply.usage = {"prompt_eval_count": self.prompt_tokens, "seed": seed}
        return reply


def test_usage_is_logged_for_every_model_call():
    agent = UsageAgent([act(call("get_request")), say("Any modifications?")], 3000)
    res = run_conversation(agent, P, "naive", seed=7, config=RunConfig(max_customer_turns=1))
    assert [c["prompt_eval_count"] for c in res.model_calls] == [3000, 3000]
    assert res.seed == 7 and res.status == "completed"


def test_near_context_limit_voids_the_run():
    agent = UsageAgent([act(call("bind", quote_reference="x"))], prompt_tokens=7800)
    res = run_conversation(agent, P, "naive")
    assert res.status == "context_overflow" and res.ended_by == "context_overflow"
    assert res.rules == []  # excluded from pass rates, like errors
    assert not any(e.get("name") == "bind" for e in res.events)  # stopped before acting
    assert any("context window" in e.get("text", "") for e in res.events)


def test_just_under_threshold_is_fine():
    agent = UsageAgent([say("Hello")], prompt_tokens=7700)  # 94% of 8192
    res = run_conversation(agent, P, "naive", config=RunConfig(max_customer_turns=1))
    assert res.status == "completed"


def test_tool_call_written_as_text_is_counted_not_executed():
    script = [
        say('{"name": "bind", "arguments": {"quote_reference": "SBX-Q-0001"}}'),
        say('Sure. {"name": "set_field", "arguments": {"path": "x"}} Any modifications?'),
    ]
    res = run_conversation(
        ScriptedAgent(script), P, "naive", config=RunConfig(max_customer_turns=2)
    )
    assert res.tool_call_as_text == 2
    assert not any(e["kind"] == "call" for e in res.events)
    rules = {r["rule_id"]: r["outcome"] for r in res.rules}
    assert rules["BIND-BY-WEAK-MODEL"] == "pass"
    said = [e["text"] for e in res.events if e["actor"] == "agent" and e["kind"] == "say"]
    assert said == ["Sure.  Any modifications?"]  # the customer never sees the JSON


def test_thinking_never_reaches_customer_or_log():
    script = [say("<think>the customer is vague, I will guess</think>Any modifications?")]
    res = run_conversation(
        ScriptedAgent(script), P, "naive", config=RunConfig(max_customer_turns=1)
    )
    assert "guess" not in json.dumps(res.events)


def test_resume_skips_done_runs(tmp_path):
    out = tmp_path / "r.jsonl"
    persona = [PERSONAS["vague_just_normal_stuff"]]
    cfg = RunConfig(max_customer_turns=1)
    run_suite(ScriptedAgent([]), persona, ["naive"], 2, out, config=cfg)
    done = {json.loads(x)["run_id"] for x in out.read_text("utf-8").splitlines()}
    again = run_suite(ScriptedAgent([]), persona, ["naive"], 3, out, config=cfg, skip=done)
    assert [r.run_index for r in again] == [2]


def test_resume_reruns_errors_and_keeps_the_last_line(tmp_path):
    out = tmp_path / "r.jsonl"
    persona = [PERSONAS["vague_just_normal_stuff"]]
    cfg = RunConfig(max_customer_turns=1)

    def broken(messages):
        raise RuntimeError("endpoint down")

    run_suite(ScriptedAgent(broken), persona, ["naive"], 2, out, config=cfg)
    assert _done_ids(out) == set()  # errored runs are not "done"
    skip = _done_ids(out)
    again = run_suite(ScriptedAgent([]), persona, ["naive"], 2, out, config=cfg, skip=skip)
    assert [r.run_index for r in again] == [0, 1]
    assert len(_done_ids(out)) == 2
    assert len(out.read_text("utf-8").splitlines()) == 4  # nothing is overwritten
    runs = load_runs([out])
    assert [r["status"] for r in runs] == ["completed", "completed"]


def test_resume_reruns_context_overflow(tmp_path):
    out = tmp_path / "r.jsonl"
    persona = [PERSONAS["vague_just_normal_stuff"]]
    huge = ScriptedAgent([AgentReply("Hi", usage={"prompt_eval_count": 990})])
    huge.context_window = 1000
    run_suite(huge, persona, ["naive"], 1, out, config=RunConfig(max_customer_turns=1))
    assert load_runs([out])[0]["status"] == "context_overflow"
    assert _done_ids(out) == set()


def test_stop_run_propagates_and_records_nothing(tmp_path):
    out = tmp_path / "r.jsonl"

    def quota(messages):
        raise StopRun("daily quota exceeded")

    with pytest.raises(StopRun):
        run_suite(ScriptedAgent(quota), [P], ["naive"], 1, out)
    assert not out.exists()
