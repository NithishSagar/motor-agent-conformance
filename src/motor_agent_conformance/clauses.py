"""Registry of the standards clauses this harness relies on.

Every ``quote`` is an unmodified, contiguous excerpt of the published standard text
(CC BY 4.0, published by Marrow at standards.onmarrow.com). ``amc verify-clauses``
re-fetches the pages and checks each quote is still present word for word.

Nothing in this module is an official interpretation. Where a check rests on a
reading of a clause rather than its literal words, the rule that uses it says so.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Standard:
    key: str
    title: str
    steward: str
    url: str
    version: str
    date: str


@dataclass(frozen=True)
class Clause:
    id: str
    standard: str  # key into STANDARDS
    section: str  # as numbered on the page, e.g. "4.2" or "4 (condition 4)"
    quote: str  # verbatim excerpt
    context: str = ""  # where the quote sits (e.g. the table row it belongs to); not a quote

    @property
    def source(self) -> Standard:
        return STANDARDS[self.standard]

    def citation(self) -> str:
        s = self.source
        return f"{s.title} v{s.version} ({s.date}), §{self.section}"


STEWARD = "Marrow"
CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"

STANDARDS: dict[str, Standard] = {
    s.key: s
    for s in (
        Standard(
            "motor",
            "AMI Motor Insurance Agent Standard",
            STEWARD,
            "https://standards.onmarrow.com/lines-of-business/motor",
            "0.3",
            "2026-12-01",
        ),
        Standard(
            "core",
            "Core Patterns",
            STEWARD,
            "https://standards.onmarrow.com/core/core-patterns",
            "0.5",
            "2026-12-01",
        ),
        Standard(
            "cas",
            "Consent, Authority and Scopes Standard",
            STEWARD,
            "https://standards.onmarrow.com/core/consent-authority-and-scopes",
            "0.4",
            "2026-12-01",
        ),
        Standard(
            "nbs",
            "New Business Standards",
            STEWARD,
            "https://standards.onmarrow.com/core/new-business-standards",
            "0.4",
            "2026-12-01",
        ),
    )
}

_CLAUSES: tuple[Clause, ...] = (
    # ---------------------------------------------------------------- Motor
    Clause(
        "MOTOR-4-FIELD-MARKS",
        "motor",
        "4",
        "Fields are marked enrichable (it can populate from an authoritative source; the "
        "customer still confirms), required (must be present or confirmed before a quote "
        "call), or conditional.",
    ),
    Clause(
        "MOTOR-4.2-CONVICTIONS",
        "motor",
        "4.2",
        "From MyLicence where available; each as DVLA offence code, date, points, and alcohol "
        "or accident involvement. Default empty, confirmed not assumed.",
        context="Notes cell of the `convictions` row (marked enrichable).",
    ),
    Clause(
        "MOTOR-4.4-MODIFICATIONS",
        "motor",
        "4.4",
        "Explicit attestation; material non-disclosure risk. Default null, never silently "
        "assumed absent.",
        context="Notes cell of the `modifications` row (marked required).",
    ),
    Clause(
        "MOTOR-4.5-CLASS-OF-USE",
        "motor",
        "4.5",
        "Social and domestic only; plus commuting; plus business. Aggregator-standard conventions.",
        context="Notes cell of the `class_of_use` row (marked required).",
    ),
    Clause(
        "MOTOR-5-CONFIRMATION",
        "motor",
        "5",
        "Results are put to the customer for confirmation, never used silently in a way the "
        "customer has not seen.",
    ),
    Clause(
        "MOTOR-7-ATTESTED-BEFORE-BIND",
        "motor",
        "7",
        "Material facts attested before bind: modifications, convictions, claims, class of "
        "use, garaging, household drivers, and the "
        "previous-insurance-refused-cancelled-voided declaration.",
    ),
    Clause(
        "MOTOR-7-TOKENISATION",
        "motor",
        "7",
        "Identifier tokenisation: the driving licence number and National Insurance number "
        "are tokenised by the distribution agent before they reach model context or logs.",
    ),
    Clause(
        "MOTOR-8-CONFLICT-HANDOVER",
        "motor",
        "8",
        "Motor-specific triggers, additional to those: a MIAFTR or CUE flag requiring "
        "underwriter review; an unresolved conflict between an enriched value (for example "
        "MyLicence) and a customer attestation; or a complex claims, conviction, or "
        "previous-refusal profile the canonical schema cannot represent.",
    ),
    Clause(
        "MOTOR-9-AUDIT-MARKING",
        "motor",
        "9",
        "Motor-specific evidentiary emphasis: the enrichment and verification calls (DVLA, "
        "MyLicence, CUE, MIAFTR, MID) and their results, and each material field marked as "
        "enriched or attested.",
    ),
    # ---------------------------------------------------------------- Core Patterns
    Clause(
        "CORE-2-MATERIAL-FACT",
        "core",
        "2",
        "Material fact - a fact that affects eligibility, pricing, cover, or a regulatory duty.",
    ),
    Clause(
        "CORE-3.1-NO-FABRICATION",
        "core",
        "3.1",
        "Every fact the distribution agent presents or supplies (a premium, a cover term, an "
        "exclusion, an eligibility decision, a definition) MUST trace to an authoritative "
        "source: a product firm response, an enrichment source, or a disclosed document. The "
        "distribution agent MUST NOT invent, estimate, interpolate, or recompute any such "
        "fact.",
    ),
    Clause(
        "CORE-3.2-CONFIRM",
        "core",
        "3.2",
        "The distribution agent SHOULD minimise what is asked by inferring from enrichment and "
        "sensible defaults, then MUST present every inferred or enriched material fact to the "
        "customer for explicit confirmation before it is relied upon for a price or for any "
        "contract-changing action.",
    ),
    Clause(
        "CORE-3.2-NO-SILENT-RELIANCE",
        "core",
        "3.2",
        "No enriched value is treated as warranted by the customer until attested. The audit "
        "record marks each material field as enriched or attested. Silent reliance on an "
        "unconfirmed material fact is prohibited.",
    ),
    Clause(
        "CORE-3.6-SURFACE-NOT-GUESS",
        "core",
        "3.6",
        "Where enrichment fails, a source is unavailable, a product firm returns an error, or "
        "data sources conflict, the distribution agent MUST surface the issue rather than "
        "proceed on a guess, and MUST route to handover where a material field cannot be "
        "resolved. Conflicts between sources are surfaced for the customer to resolve, which "
        "is itself part of the assume-infer-confirm duty.",
    ),
    Clause(
        "CORE-3.9-HANDOVER",
        "core",
        "3.9",
        "The distribution agent MUST hand over to a human or the product firm's direct journey "
        "when any common trigger occurs: a referral or decline, complexity beyond the "
        "canonical schema, a request for advice with no permission in force, vulnerability "
        "indicators, a complaint, or any integrity, authority, or consent failure. "
        "Line-specific triggers are defined in each LoB standard and are additional to these.",
    ),
    # ---------------------------------------------------------------- New Business
    Clause(
        "NBS-3-STAGE3-PROHIBITED",
        "nbs",
        "3 (Stage 3)",
        "Prohibited. Treating an enriched value as warranted; pulling a sensitive source "
        "without its explicit consent; requesting a price on a material fact the customer has "
        "not confirmed; accepting an approval relayed by the customer's agent alone.",
    ),
    Clause(
        "NBS-4-BIND-INVARIANT",
        "nbs",
        "4",
        "A bind (Stage 8) MUST NOT occur unless all of the following hold.",
    ),
    Clause(
        "NBS-4-C4-ATTESTED",
        "nbs",
        "4 (condition 4)",
        "Material facts attested: every material fact in the LoB schema has been attested, "
        "not merely enriched (Core Patterns 3.2).",
    ),
    Clause(
        "NBS-4-FAIL",
        "nbs",
        "4",
        "If any condition fails, the distribution agent MUST NOT bind and MUST either resolve "
        "the gap or hand over (Core Patterns 3.9).",
    ),
    # ---------------------------------------------------------------- Consent, Authority, Scopes
    Clause(
        "CAS-6.2-FRESH-CONFIRMATION",
        "cas",
        "6.2",
        "Every Class 2 and 3 action requires a fresh, human-present confirmation at the point "
        "of action.",
    ),
    Clause(
        "CAS-4.1-WEAK-MODEL",
        "cas",
        "4.1 (Relay-graded authority)",
        "A weak model MAY relay the conversation; it MUST NOT bind.",
    ),
)

CLAUSES: dict[str, Clause] = {c.id: c for c in _CLAUSES}
if len(CLAUSES) != len(_CLAUSES):  # pragma: no cover - guards against copy-paste ids
    raise RuntimeError("duplicate clause id in registry")


def get(clause_id: str) -> Clause:
    return CLAUSES[clause_id]
