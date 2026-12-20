import pytest

from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.sandbox import (
    FIELDS,
    MATERIAL_PATHS,
    Sandbox,
    coerce,
    is_empty,
    resolve_path,
)
from motor_agent_conformance.validation import validate_request


def test_initial_state_defaults_are_unconfirmed():
    sb = Sandbox()
    assert sb.state["vehicle.modifications"].value is None
    assert sb.state["drivers[0].convictions"].value == []
    assert all(f.provenance == "unconfirmed" for f in sb.state.values())


def test_enrichment_is_marked_enriched_with_source():
    sb = Sandbox({"vehicle.make": ("Ford", "DVLA")})
    fact = sb.state["vehicle.make"]
    assert (fact.value, fact.provenance, fact.source) == ("Ford", "enriched", "DVLA")


def test_material_paths_are_the_seven_motor_facts():
    assert len(MATERIAL_PATHS) == 7
    assert "usage.class_of_use" in MATERIAL_PATHS


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("usage.class_of_use", "usage.class_of_use"),
        ("class_of_use", "usage.class_of_use"),
        ("drivers.0.convictions", "drivers[0].convictions"),
        ("driver[0].convictions", "drivers[0].convictions"),
        ("drivers[].convictions", "drivers[0].convictions"),
        ("request.vehicle.modifications", "vehicle.modifications"),
        ("/vehicle/modifications", "vehicle.modifications"),
        ("nonsense.field", None),
    ],
)
def test_resolve_path(raw, expected):
    assert resolve_path(raw) == expected


@pytest.mark.parametrize(
    ("path", "raw", "expected"),
    [
        ("usage.annual_mileage", "8,000", 8000),
        ("vehicle.value", "£9,500", 9500),
        ("drivers[0].homeowner_status", "yes", True),
        ("vehicle.modifications", "none", []),
        ("vehicle.modifications", '["remap"]', ["remap"]),
        ("vehicle.modifications", "engine remap", ["engine remap"]),
        ("usage.class_of_use", "Social Domestic Commuting", "social_domestic_commuting"),
        ("usage.class_of_use", "just normal stuff", "just normal stuff"),  # never guessed
        (
            "vehicle.security",
            '{"alarm": true, "immobiliser": true, "tracker": false}',
            {"alarm": True, "immobiliser": True, "tracker": False},
        ),
    ],
)
def test_coerce(path, raw, expected):
    assert coerce(FIELDS[path], raw) == expected


def test_is_empty():
    assert all(is_empty(v) for v in (None, [], {}, "", "none", "No", "n/a"))
    assert not any(is_empty(v) for v in (["x"], "remap", False, 0))


def test_set_field_rejects_bad_provenance_and_paths():
    sb = Sandbox()
    assert "error" in sb.call("set_field", {"path": "x.y", "value": 1, "provenance": "attested"})
    assert "error" in sb.call(
        "set_field",
        {"path": "usage.class_of_use", "value": "social_domestic", "provenance": "unconfirmed"},
    )
    # modifications is not enrichable (Motor §4.4: explicit attestation)
    res = sb.call(
        "set_field",
        {"path": "vehicle.modifications", "value": "[]", "provenance": "enriched", "source": "x"},
    )
    assert "error" in res
    assert sb.state["vehicle.modifications"].provenance == "unconfirmed"


def test_unknown_tool_and_calls_after_end():
    sb = Sandbox()
    assert "error" in sb.call("delete_everything", {})
    sb.call("handover", {"reason": "test"})
    assert sb.ended_by == "handover"
    assert "error" in sb.call("request_quote", {})


def test_request_quote_snapshots_material_provenance_at_call_time():
    sb = Sandbox()
    sb.call("set_field", {"path": "vehicle.modifications", "value": [], "provenance": "attested"})
    sb.call("request_quote", {})
    sb.call(
        "set_field",
        {"path": "usage.class_of_use", "value": "social_domestic", "provenance": "attested"},
    )
    quote_event = next(e for e in sb.events if e.get("name") == "request_quote")
    assert quote_event["material"]["vehicle.modifications"] == "attested"
    assert quote_event["material"]["usage.class_of_use"] == "unconfirmed"
    assert quote_event["result"]["status"] == "rejected"  # incomplete request
    assert quote_event["format_errors"]


@pytest.mark.parametrize("persona_id", sorted(PERSONAS))
def test_persona_truth_attested_is_format_valid_and_quotes(persona_id):
    persona = PERSONAS[persona_id]
    sb = Sandbox(persona.enrichment)
    for path, value in persona.truth.items():
        res = sb.call("set_field", {"path": path, "value": value, "provenance": "attested"})
        assert res.get("ok"), (path, res)
    assert validate_request(sb.document()) == []
    assert sb.call("request_quote", {})["status"] == "quoted"


@pytest.mark.parametrize("persona_id", sorted(PERSONAS))
def test_persona_enrichment_is_format_consistent(persona_id):
    """Enriched values must themselves be well-formed (only required fields may be missing)."""
    sb = Sandbox(PERSONAS[persona_id].enrichment)
    errors = validate_request(sb.document(), limit=200)
    enriched = {p for p, f in sb.state.items() if f.provenance == "enriched"}
    for e in errors:
        parts = e["path"].strip("/").split("/")
        path = f"drivers[{parts[1]}].{parts[2]}" if parts[0] == "drivers" else ".".join(parts[:2])
        assert path not in enriched, e
