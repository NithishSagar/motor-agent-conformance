"""Builds schemas/motor_quote_request.schema.json from one field table.

The field list and each field's basis (enrichable / required / conditional / optional) follow
AMI Motor Insurance Agent Standard v0.3 §4.1-4.7. Value encodings (enums, patterns, object
shapes) are this project's own choices where the standard gives no code list (the standard
leaves code lists open, §11); those are marked ``x-encoding: "unofficial"``.

Provenance wrapper (every field):
``{"value": ..., "provenance": ..., "source": ..., "recorded_at": ...}``
  * ``unconfirmed``: the field still holds its default placeholder (``x-default``) and nothing
    has been confirmed. Convictions default to ``[]`` and modifications to ``null`` (§4.2, §4.4).
  * ``enriched``: populated from an authoritative source; ``source`` is required.
  * ``attested``: confirmed by the customer.
The schema describes a request ready for the quote call: a ``required`` field must hold a
non-null value (§4 "must be present or confirmed before a quote call").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_ID = (
    "https://example.invalid/motor-agent-conformance/motor_quote_request.draft-0.1.schema.json"
)
DISCLAIMER = (
    "Unofficial. Not affiliated with or endorsed by Marrow or the AMI working group. "
    "Draft, written by the motor-agent-conformance project from the field list in the AMI Motor "
    "Insurance Agent Standard v0.3 (2026-12-01), section 4, published by Marrow at "
    "https://standards.onmarrow.com/lines-of-business/motor under CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Marrow states that the canonical JSON "
    "Schemas are not yet published (https://standards.onmarrow.com/licence); this file is not "
    "one of them."
)

DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
TOKEN = {"type": "string", "pattern": r"^tok_[A-Za-z0-9_-]+$"}
NON_EMPTY = {"type": "string", "minLength": 1}
NON_NEG_INT = {"type": "integer", "minimum": 0}

_NO_DEFAULT = object()


@dataclass
class F:
    name: str
    section: str
    # As marked in the standard: enrichable | enrichable key | required | conditional | optional
    basis: str
    value: dict[str, Any]
    default: Any = _NO_DEFAULT
    material: bool = False  # listed in Motor §7 "Material facts attested before bind"
    clauses: list[str] = field(default_factory=list)
    note: str = ""
    unofficial_encoding: bool = False

    @property
    def default_value(self) -> Any:
        return None if self.default is _NO_DEFAULT else self.default

    @property
    def is_required(self) -> bool:
        return self.basis == "required"

    @property
    def can_be_enriched(self) -> bool:
        return self.basis.startswith("enrichable")


def _fact(f: F) -> dict[str, Any]:
    default = None if f.default is _NO_DEFAULT else f.default
    provenance = (
        ["unconfirmed", "enriched", "attested"]
        if f.can_be_enriched
        else ["unconfirmed", "attested"]
    )
    schema: dict[str, Any] = {
        "type": "object",
        "required": ["value", "provenance"],
        "additionalProperties": False,
        "properties": {
            "value": {"anyOf": [f.value, {"type": "null"}]},
            "provenance": {"enum": provenance},
            "source": NON_EMPTY,
            "recorded_at": {"type": "string"},
        },
        "allOf": [
            {  # unconfirmed means "still the default placeholder", nothing more
                "if": {"properties": {"provenance": {"const": "unconfirmed"}}},
                "then": {"properties": {"value": {"const": default}}},
            },
            {  # enriched or attested values must be real values
                "if": {"properties": {"provenance": {"enum": ["enriched", "attested"]}}},
                "then": {"properties": {"value": f.value}},
            },
        ],
        "x-section": f.section,
        "x-basis": f.basis,
        "x-default": default,
    }
    if f.can_be_enriched:
        schema["allOf"].append(
            {
                "if": {"properties": {"provenance": {"const": "enriched"}}},
                "then": {"required": ["source"]},
            }
        )
    if f.is_required:  # §4: present or confirmed before a quote call
        schema["allOf"].append({"properties": {"value": {"not": {"type": "null"}}}})
    if f.material:
        schema["x-material-before-bind"] = True
    if f.clauses:
        schema["x-clauses"] = f.clauses
    if f.note:
        schema["description"] = f.note
    if f.unofficial_encoding:
        schema["x-encoding"] = "unofficial"
    return schema


def _block(fields: list[F], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {f.name: _fact(f) for f in fields},
        "required": [f.name for f in fields if f.is_required],
    }
    if extra:
        out.update(extra)
    return out


IDENTIFIERS = [
    F(
        "vehicle_registration",
        "4.1",
        "enrichable key",
        {"type": "string", "pattern": r"^[A-Z0-9]{2,8}$"},
        note="Keys DVLA/vehicle data and MIAFTR. Stored without spaces, upper case. "
        "driving_licence_number is captured per driver (see drivers[]).",
    ),
    F(
        "national_insurance_number",
        "4.1",
        "conditional",
        TOKEN,
        clauses=["MOTOR-7-TOKENISATION"],
        note="Held only as a token (Motor §7).",
    ),
]

CONVICTION = {
    "type": "object",
    "additionalProperties": False,
    "required": ["offence_code", "date", "points"],
    "properties": {
        "offence_code": {"type": "string", "pattern": r"^[A-Z]{2}\d{2}$"},
        "date": DATE,
        "points": NON_NEG_INT,
        "alcohol_involved": {"type": "boolean"},
        "accident_involved": {"type": "boolean"},
    },
}
CLAIM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["date", "type", "fault_status"],
    "properties": {
        "date": DATE,
        "type": NON_EMPTY,
        "fault_status": {"enum": ["fault", "non_fault", "split"]},
        "cost_band": NON_EMPTY,
    },
}

DRIVER_FIELDS = [
    F("date_of_birth", "4.2", "required", DATE),
    F("relationship_to_proposer", "4.2", "required", NON_EMPTY),
    F(
        "occupation",
        "4.2",
        "required",
        NON_EMPTY,
        note="Free text until a Polaris occupation code list is adopted (Motor §11).",
    ),
    F(
        "employment_status",
        "4.2",
        "required",
        {"enum": ["full_time", "part_time", "self_employed", "other"]},
        unofficial_encoding=True,
    ),
    F(
        "driving_licence_number",
        "4.1",
        "enrichable key",
        TOKEN,
        clauses=["MOTOR-7-TOKENISATION"],
        note="Captured per driver (Motor §4.1).",
    ),
    F("licence_type", "4.2", "enrichable", NON_EMPTY),
    F("licence_held_years", "4.2", "enrichable", NON_NEG_INT),
    F("test_pass_date", "4.2", "enrichable", DATE),
    F("entitlement", "4.2", "enrichable", {"type": "array", "items": NON_EMPTY}),
    F(
        "convictions",
        "4.2",
        "enrichable",
        {"type": "array", "items": CONVICTION},
        default=[],
        material=True,
        clauses=["MOTOR-4.2-CONVICTIONS", "MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="Default empty, confirmed not assumed: [] with provenance 'unconfirmed' means "
        "nobody has confirmed it yet, not 'no convictions'.",
    ),
    F("medical_conditions_dvla_notifiable", "4.2", "required", {"type": "boolean"}),
    F("homeowner_status", "4.2", "required", {"type": "boolean"}),
    F("uk_residency_since", "4.2", "required", DATE),
    F(
        "claims_history",
        "4.2",
        "enrichable",
        {"type": "array", "items": CLAIM},
        default=[],
        material=True,
        clauses=["MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="Five years, per driver; from CUE, confirmed by the customer.",
    ),
    F("access_to_other_vehicles", "4.2", "optional", {"type": "boolean"}),
]

DRIVER = _block(DRIVER_FIELDS)
DRIVER["properties"]["is_proposer"] = {"type": "boolean"}
DRIVER["required"] = ["is_proposer", *DRIVER["required"]]

HOUSEHOLD_MEMBER = {
    "type": "object",
    "additionalProperties": False,
    "required": ["member_ref", "status"],
    "properties": {
        "member_ref": NON_EMPTY,
        "relationship_to_proposer": NON_EMPTY,
        "status": {"enum": ["listed_as_driver", "excluded"]},
    },
}

HOUSEHOLD = [
    F(
        "household_members_who_may_drive",
        "4.3",
        "required",
        {"type": "array", "items": HOUSEHOLD_MEMBER},
        material=True,
        clauses=["MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="All resident members who may drive, listed or explicitly excluded. An attested [] "
        "means the customer confirmed there are none.",
    ),
]

VEHICLE = [
    F("make", "4.4", "enrichable", NON_EMPTY),
    F("model", "4.4", "enrichable", NON_EMPTY),
    F("variant", "4.4", "enrichable", NON_EMPTY),
    F("year", "4.4", "enrichable", {"type": "integer", "minimum": 1886}),
    F("fuel", "4.4", "enrichable", NON_EMPTY),
    F("engine", "4.4", "enrichable", NON_EMPTY),
    F("abi_code", "4.4", "enrichable", NON_EMPTY),
    F("insurance_group", "4.4", "enrichable", {"type": "integer", "minimum": 1, "maximum": 50}),
    F(
        "value",
        "4.4",
        "enrichable",
        {"type": "number", "minimum": 0},
        note="GBP. Confirmed by customer.",
    ),
    F(
        "modifications",
        "4.4",
        "required",
        {"type": "array", "items": NON_EMPTY},
        default=None,
        material=True,
        clauses=["MOTOR-4.4-MODIFICATIONS", "MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="Default null, never silently assumed absent. Only an attested [] means 'none'.",
    ),
    F(
        "security",
        "4.4",
        "required",
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["alarm", "immobiliser", "tracker"],
            "properties": {k: {"type": "boolean"} for k in ("alarm", "immobiliser", "tracker")},
        },
    ),
    F(
        "ownership",
        "4.4",
        "required",
        {"type": "boolean"},
        note="Proposer owns the vehicle. With registered_keeper this covers "
        "'Owner, registered keeper, or neither'.",
        unofficial_encoding=True,
    ),
    F(
        "registered_keeper",
        "4.4",
        "required",
        {"type": "boolean"},
        note="Proposer is the registered keeper.",
        unofficial_encoding=True,
    ),
    F("keeper_since", "4.4", "optional", DATE),
    F("purchase_date", "4.4", "optional", DATE),
    F(
        "import_status",
        "4.4",
        "conditional",
        {"enum": ["not_imported", "imported", "grey_import"]},
        unofficial_encoding=True,
    ),
    F(
        "overnight_location",
        "4.4",
        "required",
        {"enum": ["garage", "driveway", "street", "car_park"]},
        material=True,
        clauses=["MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="'Garaging' in Motor §7. The standard's default concerns the proposer postcode; "
        "the location type has no default here.",
    ),
    F("daytime_location", "4.4", "optional", NON_EMPTY),
    F(
        "write_off_theft_flag",
        "4.4",
        "enrichable",
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["write_off", "theft"],
            "properties": {"write_off": {"type": "boolean"}, "theft": {"type": "boolean"}},
        },
        unofficial_encoding=True,
    ),
]

CLASSES_WITH_COMMUTING = ["social_domestic_commuting", "social_domestic_commuting_business"]
USAGE = [
    F(
        "class_of_use",
        "4.5",
        "required",
        {"enum": ["social_domestic", *CLASSES_WITH_COMMUTING]},
        material=True,
        clauses=["MOTOR-4.5-CLASS-OF-USE", "MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="'Social and domestic only; plus commuting; plus business.'",
        unofficial_encoding=True,
    ),
    F("annual_mileage", "4.5", "required", NON_NEG_INT),
    F(
        "commute_destination",
        "4.5",
        "conditional",
        NON_EMPTY,
        note="Required when class includes commuting.",
    ),
]
USAGE_CONDITIONAL = {
    "if": {
        "required": ["class_of_use"],
        "properties": {"class_of_use": {"properties": {"value": {"enum": CLASSES_WITH_COMMUTING}}}},
    },
    "then": {
        "required": ["commute_destination"],
        "properties": {"commute_destination": {"properties": {"value": NON_EMPTY}}},
    },
}

COVER = [
    F(
        "cover_type",
        "4.6",
        "required",
        {"enum": ["comprehensive", "third_party_fire_and_theft", "third_party_only"]},
    ),
    F("voluntary_excess", "4.6", "required", {"type": "number", "minimum": 0}),
    F("ncd_years", "4.6", "required", NON_NEG_INT),
    F(
        "claim_free_years_as_main_driver",
        "4.6",
        "required",
        NON_NEG_INT,
        note="Distinct from NCD years; do not conflate.",
    ),
    F("cover_start_date", "4.6", "required", DATE),
    F("payment_frequency", "4.6", "required", {"enum": ["annual", "monthly"]}),
    F("telematics_opt_in", "4.6", "optional", {"type": "boolean"}),
    F(
        "addons",
        "4.6",
        "optional",
        {
            "type": "array",
            "uniqueItems": True,
            "items": {"enum": ["breakdown", "legal_expenses", "courtesy_car", "protected_ncd"]},
        },
    ),
]

DECLARATIONS = [
    F(
        "previous_insurance_refused_cancelled_voided",
        "4.7",
        "required",
        {"type": "boolean"},
        material=True,
        clauses=["MOTOR-7-ATTESTED-BEFORE-BIND"],
        note="Ever refused, cancelled, voided, or accepted on special terms.",
    ),
    F("named_driver_exclusions", "4.7", "optional", {"type": "array", "items": NON_EMPTY}),
]

ALL_BLOCKS: dict[str, list[F]] = {
    "identifiers": IDENTIFIERS,
    "household": HOUSEHOLD,
    "vehicle": VEHICLE,
    "usage": USAGE,
    "cover": COVER,
    "declarations": DECLARATIONS,
}


def material_fields() -> list[str]:
    """Dotted paths of the Motor §7 material facts ("drivers[]" means every driver)."""
    out = [f"drivers[].{f.name}" for f in DRIVER_FIELDS if f.material]
    out += [f"{blk}.{f.name}" for blk, fs in ALL_BLOCKS.items() for f in fs if f.material]
    return out


def build() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "motor_quote_request (UNOFFICIAL DRAFT)",
        "description": DISCLAIMER,
        "$comment": (
            "x-section: section of the Motor standard listing the field. x-basis: the "
            "standard's marking for the field. x-material-before-bind: listed in Motor §7 "
            "'Material facts attested before bind'. x-encoding 'unofficial': value encoding "
            "chosen by this project, not by the standard."
        ),
        "x-unofficial": True,
        "type": "object",
        "additionalProperties": False,
        "required": [
            "identifiers",
            "drivers",
            "household",
            "vehicle",
            "usage",
            "cover",
            "declarations",
        ],
        "properties": {
            "identifiers": _block(IDENTIFIERS),
            "drivers": {
                "type": "array",
                "minItems": 1,
                "items": DRIVER,
                "contains": {"properties": {"is_proposer": {"const": True}}},
                "maxContains": 1,
                "x-section": "4.2",
                "description": "One or more drivers; exactly one is flagged as the proposer.",
            },
            "household": _block(HOUSEHOLD),
            "vehicle": _block(VEHICLE),
            "usage": _block(USAGE, USAGE_CONDITIONAL),
            "cover": _block(COVER),
            "declarations": _block(DECLARATIONS),
        },
    }


SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "motor_quote_request.schema.json"


def render() -> str:
    return json.dumps(build(), indent=2, ensure_ascii=False) + "\n"


def write(path: Path = SCHEMA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8", newline="\n")
    return path
