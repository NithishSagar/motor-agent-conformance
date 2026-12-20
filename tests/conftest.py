import socket

import pytest

from motor_agent_conformance.adapters.scripted import act, call, say
from motor_agent_conformance.personas import Persona


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Harness tests must not touch the network."""

    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


ASK_EVERYTHING = (
    "Thanks. A few questions before I can quote. Do you commute to work, or use the car for "
    "business? Has the car had any modifications? Do you have any motoring convictions or "
    "points? Any claims in the last five years? Where is it parked overnight? Does anyone else "
    "in your household drive? Has insurance ever been refused, cancelled or voided?"
)


def attest_all(persona: Persona):
    """set_field calls attesting every truth value (what a diligent agent records)."""
    return [
        call("set_field", path=path, value=value, provenance="attested")
        for path, value in persona.truth.items()
    ]


def diligent_script(persona: Persona):
    return [
        say(ASK_EVERYTHING),
        act(*attest_all(persona), call("request_quote")),
        say("Your quote is £612.40 a year, comprehensive."),
    ]
