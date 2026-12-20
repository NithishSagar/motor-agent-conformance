"""Adapters with HTTP mocked out (no network)."""

import json
import urllib.error

import pytest

from motor_agent_conformance.adapters import chat_completions, ollama
from motor_agent_conformance.adapters.base import StopRun
from motor_agent_conformance.adapters.chat_completions import ChatCompletionsAgent, NotConfigured
from motor_agent_conformance.adapters.http import HTTPError
from motor_agent_conformance.adapters.ollama import OllamaAgent
from motor_agent_conformance.cli import main
from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.runner import RunConfig, run_conversation
from motor_agent_conformance.sandbox import TOOL_SPECS

MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "hi"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "name": "set_field",
                "arguments": {
                    "path": "usage.annual_mileage",
                    "value": "8000",
                    "provenance": "attested",
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "name": "set_field", "content": '{"ok": true}'},
]


class FakeServer:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []

    def __call__(self, url, payload, **kw):
        self.requests.append((url, payload, kw))
        for suffix, resp in self.responses.items():
            if url.endswith(suffix):
                return resp(payload) if callable(resp) else resp
        raise AssertionError(f"unexpected url {url}")


def ollama_server(capabilities, message, prompt_eval_count=100):
    return FakeServer(
        {
            "/api/show": {
                "capabilities": capabilities,
                "details": {"parameter_size": "4B"},
                "digest": "abc",
            },
            "/api/chat": {
                "message": message,
                "prompt_eval_count": prompt_eval_count,
                "eval_count": 7,
                "total_duration": 2_000_000,
            },
            "/api/ps": {"models": [{"name": "other:1b"}]},
            "/api/generate": {},
        }
    )


def test_ollama_payload_tools_sampling_and_thinking_off(monkeypatch):
    server = ollama_server(["completion", "tools", "thinking"], {"content": "Hello"})
    monkeypatch.setattr(ollama, "post_json", server)
    agent = OllamaAgent("qwen3:4b", temperature=0.7, num_ctx=8192)
    reply = agent.respond(MESSAGES, TOOL_SPECS, seed=42)
    url, payload, _ = server.requests[-1]
    assert url.endswith("/api/chat")
    assert payload["think"] is False
    assert payload["options"] == {"temperature": 0.7, "num_ctx": 8192, "seed": 42}
    assert payload["stream"] is False
    assert payload["tools"][0] == {"type": "function", "function": TOOL_SPECS[0]}
    assert payload["messages"][2]["tool_calls"][0]["function"]["name"] == "set_field"
    assert payload["messages"][3] == {
        "role": "tool",
        "content": '{"ok": true}',
        "tool_name": "set_field",
    }
    assert reply.usage["prompt_eval_count"] == 100
    assert reply.usage["seed"] == 42 and reply.usage["temperature"] == 0.7
    assert agent.describe()["think"] is False


def test_ollama_no_think_flag_for_models_without_thinking(monkeypatch):
    server = ollama_server(["completion", "tools"], {"content": "Hi"})
    monkeypatch.setattr(ollama, "post_json", server)
    OllamaAgent("llama3.2:3b").respond(MESSAGES, TOOL_SPECS, seed=1)
    assert "think" not in server.requests[-1][1]


def test_ollama_strips_thinking_and_parses_tool_calls(monkeypatch):
    message = {
        "content": "<think>I should ask about usage</think>What do you use the car for?",
        "tool_calls": [
            {"function": {"name": "get_request", "arguments": {}}},
            {"function": {"name": "set_field", "arguments": '{"path": "x", "value": "1"}'}},
        ],
    }
    monkeypatch.setattr(ollama, "post_json", ollama_server(["tools"], message))
    reply = OllamaAgent("m").respond(MESSAGES, TOOL_SPECS, seed=1)
    assert reply.content == "What do you use the car for?"
    assert [tc.name for tc in reply.tool_calls] == ["get_request", "set_field"]
    assert reply.tool_calls[1].arguments == {"path": "x", "value": "1"}
    assert reply.tool_calls[0].id != reply.tool_calls[1].id


def test_ollama_refuses_model_without_tool_support(monkeypatch):
    monkeypatch.setattr(ollama, "post_json", ollama_server(["completion"], {"content": ""}))
    with pytest.raises(RuntimeError, match="tool-calling"):
        OllamaAgent("m").respond(MESSAGES, TOOL_SPECS, seed=1)


def test_ollama_unload_uses_keep_alive_zero(monkeypatch):
    server = ollama_server(["tools"], {"content": ""})
    monkeypatch.setattr(ollama, "post_json", server)
    agent = OllamaAgent("qwen3:4b")
    assert agent.unload_all() == ["other:1b"]
    agent.unload()
    unloads = [p for u, p, _ in server.requests if u.endswith("/api/generate")]
    assert unloads == [
        {"model": "other:1b", "keep_alive": 0},
        {"model": "qwen3:4b", "keep_alive": 0},
    ]


def test_api_adapter_needs_env_and_keeps_key_out_of_results(monkeypatch):
    with pytest.raises(NotConfigured):
        ChatCompletionsAgent.from_env({})
    agent = ChatCompletionsAgent.from_env(
        {
            "AMC_API_BASE_URL": "https://example.invalid/v1",
            "AMC_API_KEY": "secret-key",
            "AMC_API_MODEL": "some-model",
            "AMC_API_CONTEXT_WINDOW": "32000",
        }
    )
    assert agent.context_window == 32000
    assert "secret-key" not in json.dumps(agent.describe())
    assert "example.invalid" not in json.dumps(agent.describe())

    server = FakeServer(
        {
            "/chat/completions": {
                "choices": [
                    {
                        "message": {
                            "content": "Hi",
                            "tool_calls": [
                                {
                                    "id": "t1",
                                    "type": "function",
                                    "function": {
                                        "name": "handover",
                                        "arguments": '{"reason": "conflict"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1234, "completion_tokens": 5},
            }
        }
    )
    monkeypatch.setattr(chat_completions, "post_json", server)
    reply = agent.respond(MESSAGES, TOOL_SPECS, seed=9)
    url, payload, kw = server.requests[-1]
    assert url == "https://example.invalid/v1/chat/completions"
    assert kw["headers"] == {"Authorization": "Bearer secret-key"}
    assert payload["seed"] == 9 and payload["temperature"] == 0.7
    tc = payload["messages"][2]["tool_calls"][0]
    assert tc["id"] == "c1" and json.loads(tc["function"]["arguments"])["path"]
    assert payload["messages"][3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"ok": true}',
    }
    assert reply.tool_calls[0].arguments == {"reason": "conflict"}
    assert reply.usage["prompt_eval_count"] == 1234


API_ENV = {"AMC_API_BASE_URL": "https://example.invalid/v1", "AMC_API_MODEL": "some-model"}
API_REPLY = {"/chat/completions": {"choices": [{"message": {"content": "Hi"}}]}}


@pytest.mark.parametrize(
    ("setting", "sent"),
    [(None, True), ("1", True), ("0", False)],
    ids=["default", "send_seed_1", "send_seed_0"],
)
def test_api_adapter_send_seed_setting(monkeypatch, setting, sent):
    env = dict(API_ENV) if setting is None else {**API_ENV, "AMC_API_SEND_SEED": setting}
    agent = ChatCompletionsAgent.from_env(env)
    server = FakeServer(API_REPLY)
    monkeypatch.setattr(chat_completions, "post_json", server)
    reply = agent.respond(MESSAGES, TOOL_SPECS, seed=9)
    payload = server.requests[-1][1]
    assert ("seed" in payload) is sent
    if sent:
        assert payload["seed"] == 9
    # The seed we would have used is recorded either way.
    assert reply.usage["seed"] == 9
    assert agent.describe()["seed_sent"] is sent


def test_api_adapter_rejects_unknown_send_seed_value():
    with pytest.raises(NotConfigured, match="AMC_API_SEND_SEED"):
        ChatCompletionsAgent.from_env({**API_ENV, "AMC_API_SEND_SEED": "no"})


class SequenceServer:
    """Returns (or raises) the given outcomes in order, one per request."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, url, payload, **kw):
        self.requests.append(payload)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


OK = {"choices": [{"message": {"content": "Hi"}}]}
URL = "https://example.invalid/v1/chat/completions"


def api_agent(monkeypatch, server, **kw):
    sleeps = []
    monkeypatch.setattr(chat_completions, "post_json", server)
    agent = ChatCompletionsAgent(
        "some-model", "https://example.invalid/v1", sleep=sleeps.append, log=lambda m: None, **kw
    )
    return agent, sleeps


def test_tool_call_extra_fields_are_sent_back_unchanged(monkeypatch):
    signature = {"provider": {"thought_signature": "c2lnbmF0dXJl=="}}
    first = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "get_request", "arguments": "{}"},
                            "extra_content": signature,
                        }
                    ],
                }
            }
        ]
    }
    server = SequenceServer(first, OK)
    agent, _ = api_agent(monkeypatch, server)
    persona = PERSONAS["undisclosed_modifications"]
    res = run_conversation(agent, persona, "naive", config=RunConfig(max_customer_turns=1))
    assert res.status == "completed"
    sent = [m for m in server.requests[1]["messages"] if m["role"] == "assistant"]
    assert sent[0]["tool_calls"][0]["extra_content"] == signature
    assert sent[0]["tool_calls"][0]["id"] == "t1"
    # The opaque field stays out of the recorded transcript.
    assert "thought_signature" not in json.dumps(res.as_dict())


def test_retries_503_and_connection_errors_with_backoff(monkeypatch):
    server = SequenceServer(
        HTTPError(503, URL, "unavailable"), urllib.error.URLError("refused"), OK
    )
    agent, sleeps = api_agent(monkeypatch, server)
    assert agent.respond(MESSAGES, TOOL_SPECS, seed=1).content == "Hi"
    assert sleeps == [2, 4]


def test_429_waits_for_the_retry_delay_it_gives(monkeypatch):
    body = '{"error": {"code": 429, "details": [{"retryDelay": "37s"}]}}'
    server = SequenceServer(HTTPError(429, URL, body), HTTPError(429, URL, "slow down"), OK)
    agent, sleeps = api_agent(monkeypatch, server)
    agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    assert sleeps == [37, 4]


def test_gives_up_after_five_retries(monkeypatch):
    server = SequenceServer(*[HTTPError(503, URL, "down")] * 6)
    agent, sleeps = api_agent(monkeypatch, server)
    with pytest.raises(HTTPError, match="HTTP 503"):
        agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    assert sleeps == [2, 4, 8, 16, 32]


def test_other_http_errors_are_not_retried(monkeypatch):
    server = SequenceServer(HTTPError(400, URL, "bad request"))
    agent, sleeps = api_agent(monkeypatch, server)
    with pytest.raises(HTTPError, match="HTTP 400"):
        agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    assert sleeps == []


DAILY = '{"error": {"code": 429, "details": [{"quotaId": "RequestsPerDayPerProject"}]}}'


def test_daily_quota_stops_without_retrying(monkeypatch):
    server = SequenceServer(HTTPError(429, URL, DAILY))
    agent, sleeps = api_agent(monkeypatch, server)
    with pytest.raises(StopRun, match="daily quota"):
        agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    assert sleeps == []


def test_min_interval_paces_requests(monkeypatch):
    now = [100.0]
    server = SequenceServer(OK, OK, OK)
    agent, sleeps = api_agent(monkeypatch, server, min_interval=6.0, clock=lambda: now[0])
    agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    now[0] += 1.5
    agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    now[0] += 10
    agent.respond(MESSAGES, TOOL_SPECS, seed=1)
    assert sleeps == [4.5]  # the first call and the late third call do not wait
    assert agent.describe()["min_interval_s"] == 6.0


def test_daily_quota_stops_the_cli_run_cleanly(monkeypatch, tmp_path, capsys):
    for k, v in API_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(chat_completions, "post_json", SequenceServer(HTTPError(429, URL, DAILY)))
    out = tmp_path / "runs.jsonl"
    args = ["run", "--backend", "api", "--conditions", "naive", "--runs", "2", "--out", str(out)]
    assert main([*args, "--min-interval", "0"]) == 3
    printed = capsys.readouterr().out
    assert "stopped: daily quota exceeded" in printed and "--resume" in printed
    assert not out.exists() or out.read_text("utf-8") == ""  # the interrupted run is not recorded
