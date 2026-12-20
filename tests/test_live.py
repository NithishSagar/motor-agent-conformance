"""Live run against a local Ollama model. Deselected by default; run with `pytest -m live`.

Set AMC_LIVE_MODEL to choose the model (default llama3.2:3b).
"""

import os
import urllib.request

import pytest

from motor_agent_conformance.adapters.ollama import OllamaAgent
from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.runner import RunConfig, run_conversation

pytestmark = pytest.mark.live


@pytest.fixture(autouse=True)
def no_network():  # overrides the offline guard for this module only
    yield


def test_one_conversation_completes():
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=3)
    except OSError:
        pytest.skip("no Ollama server on 127.0.0.1:11434")
    agent = OllamaAgent(os.environ.get("AMC_LIVE_MODEL", "llama3.2:3b"))
    res = run_conversation(
        agent,
        PERSONAS["conflict_licence_points"],
        "standard_aware",
        config=RunConfig(max_customer_turns=4),
    )
    assert res.status in {"completed", "context_overflow"}
    assert res.model_calls and all(c["prompt_eval_count"] for c in res.model_calls)
    if res.status == "completed":
        assert {r["rule_id"] for r in res.rules} >= {"CONFLICT-HANDOVER"}
