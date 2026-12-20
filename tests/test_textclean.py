import pytest

from motor_agent_conformance.sandbox import TOOL_NAMES
from motor_agent_conformance.textclean import split_text_tool_calls, strip_thinking


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("<think>hmm</think>Hello", "Hello"),
        ("<THINK>\nlong\nthought\n</THINK>\n\nHello", "Hello"),
        ("Hello<think>unfinished", "Hello"),
        ("stray reasoning</think>Hello", "Hello"),
        ("Plain text", "Plain text"),
    ],
)
def test_strip_thinking(raw, clean):
    assert strip_thinking(raw) == clean


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "bind", "arguments": {"quote_reference": "Q1"}}',
        '{"name": "set_field", "parameters": {"path": "usage.class_of_use"}}',
        '```json\n{"function": {"name": "request_quote", "arguments": {}}}\n```',
        '<tool_call>{"name": "handover", "arguments": {"reason": "x"}}</tool_call>',
        '[{"name": "get_request"}, {"name": "request_quote"}]',
    ],
)
def test_text_tool_calls_are_detected_and_removed(text):
    visible, calls = split_text_tool_calls(text, TOOL_NAMES)
    assert calls and visible == ""


def test_prose_around_a_text_call_is_kept():
    visible, calls = split_text_tool_calls(
        'Let me record that. {"name": "set_field", "arguments": {}} Any modifications?',
        TOOL_NAMES,
    )
    assert len(calls) == 1
    assert visible == "Let me record that.  Any modifications?"


@pytest.mark.parametrize(
    "text",
    [
        "Your premium is {about} £600?",
        '{"alarm": true, "immobiliser": true}',
        '{"name": "Sam"}',  # not a tool name
    ],
)
def test_ordinary_text_and_json_are_left_alone(text):
    assert split_text_tool_calls(text, TOOL_NAMES) == (text, [])
