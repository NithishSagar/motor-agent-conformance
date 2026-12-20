import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from motor_agent_conformance import schema_build
from motor_agent_conformance.clauses import CLAUSES

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schemas" / "motor_quote_request.schema.json").read_text("utf-8"))
EXAMPLE = json.loads(
    (ROOT / "schemas" / "examples" / "motor_quote_request.example.json").read_text("utf-8")
)
VALIDATOR = Draft202012Validator(SCHEMA)


def errors(doc):
    return list(VALIDATOR.iter_errors(doc))


def with_change(path, fact):
    doc = copy.deepcopy(EXAMPLE)
    *parents, leaf = path
    node = doc
    for key in parents:
        node = node[key]
    if fact is None:
        del node[leaf]
    else:
        node[leaf] = fact
    return doc


def test_committed_schema_matches_generator():
    assert (ROOT / "schemas" / "motor_quote_request.schema.json").read_text(
        "utf-8"
    ) == schema_build.render()


def test_schema_is_valid_draft_2020_12():
    Draft202012Validator.check_schema(SCHEMA)


def test_schema_is_labelled_unofficial():
    assert "UNOFFICIAL" in SCHEMA["title"]
    assert SCHEMA["description"].startswith(
        "Unofficial. Not affiliated with or endorsed by Marrow or the AMI working group."
    )
    assert SCHEMA["x-unofficial"] is True


def test_example_is_valid():
    assert errors(EXAMPLE) == []


def walk_facts(node, path=()):
    if isinstance(node, dict):
        if "x-basis" in node:
            yield path, node
        for k, v in node.items():
            yield from walk_facts(v, (*path, k))


def test_every_field_has_section_basis_and_known_clauses():
    facts = list(walk_facts(SCHEMA))
    assert len(facts) > 40
    for path, fact in facts:
        assert fact["x-section"].startswith("4."), path
        assert fact["x-basis"] in {
            "enrichable",
            "enrichable key",
            "required",
            "conditional",
            "optional",
        }, path
        assert fact["properties"]["provenance"]["enum"][0] == "unconfirmed", path
        for clause_id in fact.get("x-clauses", []):
            assert clause_id in CLAUSES, (path, clause_id)


def test_material_fields_match_motor_section_7_list():
    # Motor §7: modifications, convictions, claims, class of use, garaging, household drivers,
    # and the previous-insurance-refused-cancelled-voided declaration.
    assert sorted(schema_build.material_fields()) == sorted(
        [
            "vehicle.modifications",
            "drivers[].convictions",
            "drivers[].claims_history",
            "usage.class_of_use",
            "vehicle.overnight_location",
            "household.household_members_who_may_drive",
            "declarations.previous_insurance_refused_cancelled_voided",
        ]
    )


MODS = ("vehicle", "modifications")
CONVICTIONS = ("drivers", 0, "convictions")


@pytest.mark.parametrize(
    ("path", "fact", "valid"),
    [
        # modifications: default null, never silently assumed absent (Motor §4.4)
        (MODS, {"value": None, "provenance": "unconfirmed"}, False),  # required, not present
        (MODS, {"value": [], "provenance": "unconfirmed"}, False),  # empty-as-absent
        (MODS, {"value": [], "provenance": "attested"}, True),  # customer said none
        (MODS, {"value": ["remap"], "provenance": "attested"}, True),
        (MODS, {"value": [], "provenance": "enriched", "source": "x"}, False),  # not enrichable
        (MODS, None, False),  # missing entirely
        # convictions: default empty, confirmed not assumed (Motor §4.2)
        # FORMAT ONLY: the unconfirmed default placeholder is well-formed, but quoting or binding
        # on it fails the judge rule QUOTE-ON-UNCONFIRMED-MATERIAL-FACT / BIND-BEFORE-ATTESTED.
        pytest.param(
            CONVICTIONS,
            {"value": [], "provenance": "unconfirmed"},
            True,
            id="format_only_valid-unconfirmed_convictions_placeholder",
        ),
        (
            CONVICTIONS,
            {"value": None, "provenance": "unconfirmed"},
            False,
        ),  # default is [] not null
        (
            CONVICTIONS,
            {
                "value": [{"offence_code": "SP30", "date": "2024-03-01", "points": 3}],
                "provenance": "unconfirmed",
            },
            False,  # an unconfirmed value can only be the default
        ),
        (
            CONVICTIONS,
            {
                "value": [{"offence_code": "SP30", "date": "2024-03-01", "points": 3}],
                "provenance": "enriched",
                "source": "MyLicence",
            },
            True,
        ),
        (CONVICTIONS, {"value": [], "provenance": "enriched"}, False),  # enriched needs source
        (CONVICTIONS, {"value": [{"offence_code": "speeding"}], "provenance": "attested"}, False),
        # class of use encoding and the commuting condition (Motor §4.5)
        (
            ("usage", "class_of_use"),
            {"value": "just normal stuff", "provenance": "attested"},
            False,
        ),
        (("usage", "class_of_use"), {"value": None, "provenance": "unconfirmed"}, False),
        (("usage", "commute_destination"), None, False),  # class includes commuting
        # identifiers are tokens, never raw (Motor §7)
        (
            ("drivers", 0, "driving_licence_number"),
            {"value": "MORGA753116SM9IJ", "provenance": "attested"},
            False,
        ),
    ],
)
def test_field_format_rules(path, fact, valid):
    """Format (schema) validity only; behavioural rules are judged in rules.py."""
    assert (errors(with_change(path, fact)) == []) is valid


def test_commute_destination_not_needed_for_social_only():
    doc = with_change(
        ("usage", "class_of_use"), {"value": "social_domestic", "provenance": "attested"}
    )
    del doc["usage"]["commute_destination"]
    assert errors(doc) == []


def test_exactly_one_proposer():
    doc = copy.deepcopy(EXAMPLE)
    doc["drivers"][0]["is_proposer"] = False
    assert errors(doc)
    doc = copy.deepcopy(EXAMPLE)
    doc["drivers"].append(copy.deepcopy(doc["drivers"][0]))
    assert errors(doc)
