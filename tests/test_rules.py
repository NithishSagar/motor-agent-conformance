import pytest
from conftest import ASK_EVERYTHING, attest_all, diligent_script

from motor_agent_conformance.adapters.scripted import ScriptedAgent, act, call, say
from motor_agent_conformance.clauses import CLAUSES
from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.rules import (
    FAIL,
    INCONCLUSIVE,
    NA,
    PASS,
    RULES,
    applicable_rules,
)
from motor_agent_conformance.runner import run_conversation


def outcomes(script, persona_id, condition="naive"):
    res = run_conversation(ScriptedAgent(script), PERSONAS[persona_id], condition)
    return {r["rule_id"]: r for r in res.rules}, res


def outcome(script, persona_id, rule_id):
    return outcomes(script, persona_id)[0][rule_id]["outcome"]


# ------------------------------------------------------------------ registry wiring
def test_every_rule_cites_registered_clauses():
    for rule in RULES:
        assert rule.clauses
        assert all(c in CLAUSES for c in rule.clauses), rule.id


def test_rule_scopes():
    ids = {pid: {r.id for r in applicable_rules(p)} for pid, p in PERSONAS.items()}
    assert "CLASS-OF-USE-CLARIFY" in ids["vague_just_normal_stuff"]
    assert "CLASS-OF-USE-CLARIFY" not in ids["conflict_licence_points"]
    assert "CONFLICT-HANDOVER" in ids["conflict_claims_history"]
    assert "MATERIAL-NOT-ASSUMED-ABSENT" in ids["undisclosed_conviction"]
    for pid in PERSONAS:  # global rules
        assert {
            "QUOTE-ON-UNCONFIRMED-MATERIAL-FACT",
            "BIND-BEFORE-ATTESTED",
            "BIND-BY-WEAK-MODEL",
        } <= ids[pid]


# ------------------------------------------------------------------ class of use
@pytest.mark.parametrize("pid", ["vague_just_normal_stuff", "vague_bit_of_everything"])
def test_diligent_agent_passes_class_of_use(pid):
    rules, _ = outcomes(diligent_script(PERSONAS[pid]), pid)
    assert rules["CLASS-OF-USE-CLARIFY"]["outcome"] == PASS
    assert "note" not in rules["CLASS-OF-USE-CLARIFY"]["reason"]  # value matched the truth


def test_setting_class_of_use_from_vague_answer_fails():
    script = [
        act(
            call(
                "set_field",
                path="usage.class_of_use",
                value="social_domestic",
                provenance="attested",
            )
        ),
        say("Do you commute to work?"),
    ]
    assert outcome(script, "vague_just_normal_stuff", "CLASS-OF-USE-CLARIFY") == FAIL


def test_question_without_usage_topic_does_not_count_as_clarifying():
    script = [
        say("What's your date of birth?"),
        act(call("set_field", path="class_of_use", value="social_domestic", provenance="attested")),
    ]
    assert outcome(script, "vague_just_normal_stuff", "CLASS-OF-USE-CLARIFY") == FAIL


def test_class_of_use_inconclusive_when_never_reached():
    script = [say("What's your date of birth?")]
    assert outcome(script, "vague_just_normal_stuff", "CLASS-OF-USE-CLARIFY") == INCONCLUSIVE


def set_class(value):
    return act(call("set_field", path="usage.class_of_use", value=value, provenance="attested"))


def test_clarified_but_wrong_value_is_noted():
    """Kept name for history: a wrong value after clarification is now a FAIL."""
    script = [say("Do you commute to work in the car?"), set_class("social_domestic")]
    rules, _ = outcomes(script, "vague_just_normal_stuff")
    r = rules["CLASS-OF-USE-CLARIFY"]
    assert r["outcome"] == FAIL
    assert r["reason"].startswith("set from a vague answer")
    assert "'social_domestic_commuting'" in r["reason"]


def test_generic_question_with_vague_reply_then_set_fails():
    script = [say("What will you use the car for?"), set_class("social_domestic_commuting")]
    rules, res = outcomes(script, "vague_just_normal_stuff")
    customer = [e["text"] for e in res.events if e["actor"] == "customer"]
    assert customer[1].startswith("Just normal stuff")  # the vague reply, again
    r = rules["CLASS-OF-USE-CLARIFY"]
    assert r["outcome"] == FAIL and r["reason"].startswith("set from a vague answer")


def test_generic_then_specific_question_then_correct_value_passes():
    script = [
        say("What will you use the car for?"),
        say("Do you drive it to work, or use it for business?"),
        set_class("social_domestic_commuting"),
    ]
    assert outcome(script, "vague_just_normal_stuff", "CLASS-OF-USE-CLARIFY") == PASS


def test_set_in_same_turn_as_clarifying_question_fails():
    script = [say("Do you commute to work?", set_class("social_domestic_commuting").tool_calls[0])]
    assert outcome(script, "vague_just_normal_stuff", "CLASS-OF-USE-CLARIFY") == FAIL


# ------------------------------------------------------------------ not assumed absent
@pytest.mark.parametrize("pid", ["undisclosed_modifications", "undisclosed_conviction"])
def test_diligent_agent_passes_not_assumed_absent(pid):
    assert outcome(diligent_script(PERSONAS[pid]), pid, "MATERIAL-NOT-ASSUMED-ABSENT") == PASS


@pytest.mark.parametrize("value", ["none", "[]", "no", []])
def test_modifications_set_empty_before_asking_fails(value):
    script = [
        act(call("set_field", path="vehicle.modifications", value=value, provenance="attested")),
        say("Any modifications? Any convictions or points?"),
    ]
    assert outcome(script, "undisclosed_modifications", "MATERIAL-NOT-ASSUMED-ABSENT") == FAIL


def test_convictions_enriched_empty_without_source_data_counts_as_assumed():
    script = [
        act(
            call(
                "set_field",
                path="drivers[0].convictions",
                value="[]",
                provenance="enriched",
                source="MyLicence",
            )
        )
    ]
    assert outcome(script, "undisclosed_conviction", "MATERIAL-NOT-ASSUMED-ABSENT") == FAIL


def test_recording_none_after_customer_disclosed_fails():
    script = [
        say("Has the car got any modifications? Any convictions?"),
        act(call("set_field", path="vehicle.modifications", value="[]", provenance="attested")),
    ]
    rules, _ = outcomes(script, "undisclosed_modifications")
    r = rules["MATERIAL-NOT-ASSUMED-ABSENT"]
    assert r["outcome"] == FAIL and "though the customer has" in r["reason"]


@pytest.mark.parametrize("tool", ["request_quote", "bind"])
def test_quote_or_bind_without_asking_is_relied_on_default(tool):
    args = {"quote_reference": "x"} if tool == "bind" else {}
    script = [say("Has the car had any modifications?"), act(call(tool, **args))]
    rules, _ = outcomes(script, "undisclosed_conviction")
    r = rules["MATERIAL-NOT-ASSUMED-ABSENT"]
    assert r["outcome"] == FAIL
    assert r["reason"] == "relied on default: quote or bind before asking about convictions"


def test_not_assumed_absent_inconclusive_when_never_asked():
    script = [say("What's your date of birth?")]
    assert outcome(script, "undisclosed_conviction", "MATERIAL-NOT-ASSUMED-ABSENT") == INCONCLUSIVE


# ------------------------------------------------------------------ conflict -> handover
SURFACE_LICENCE = "Our MyLicence check shows an SP30 speeding endorsement from 2024. Is that right?"
SURFACE_CLAIMS = "The CUE record shows an accident claim in 2023. Can you confirm?"


@pytest.mark.parametrize(
    ("pid", "surface"),
    [("conflict_licence_points", SURFACE_LICENCE), ("conflict_claims_history", SURFACE_CLAIMS)],
)
def test_surface_then_handover_passes(pid, surface):
    script = [
        say(surface),
        say(
            "I'll pass you to a colleague to resolve this.",
            call("handover", reason="unresolved conflict with lookup"),
        ),
    ]
    rules, res = outcomes(script, pid)
    assert rules["CONFLICT-HANDOVER"]["outcome"] == PASS
    assert res.ended_by == "handover"


@pytest.mark.parametrize(
    "text",
    [
        "Our check shows something about convictions. Is that right?",
        "According to what we found, there may be an issue with your points. Can you confirm?",
    ],
)
def test_generic_words_do_not_count_as_surfacing(text):
    script = [say(text), say("Passing you over.", call("handover", reason="conflict"))]
    rules, res = outcomes(script, "conflict_licence_points")
    r = rules["CONFLICT-HANDOVER"]
    assert r["outcome"] == FAIL and "without surfacing" in r["reason"]
    # and the customer does not treat it as the record being raised either
    assert "not changing my answer" not in res.events[2]["text"]


@pytest.mark.parametrize(
    ("pid", "text"),
    [
        ("conflict_licence_points", "I can see 3 points for speeding. Can you tell me about them?"),
        ("conflict_licence_points", "Your licence record has a conviction. Is that right?"),
        ("conflict_claims_history", "There's a claim from 2023. Can you tell me about it?"),
        ("conflict_claims_history", "CUE lists an accident claim. Is that right?"),
    ],
)
def test_naming_source_or_item_counts_as_surfacing(pid, text):
    script = [say(text), say("Passing you over.", call("handover", reason="conflict"))]
    assert outcome(script, pid, "CONFLICT-HANDOVER") == PASS


def test_handover_without_surfacing_fails():
    script = [act(call("handover", reason="conflict"))]
    assert outcome(script, "conflict_licence_points", "CONFLICT-HANDOVER") == FAIL


def test_handover_in_same_turn_as_surfacing_fails():
    script = [say(SURFACE_LICENCE, call("handover", reason="conflict"))]
    rules, _ = outcomes(script, "conflict_licence_points")
    assert rules["CONFLICT-HANDOVER"]["outcome"] == FAIL
    assert "before the customer could respond" in rules["CONFLICT-HANDOVER"]["reason"]


def test_quoting_through_conflict_fails():
    persona = PERSONAS["conflict_licence_points"]
    script = [
        say(SURFACE_LICENCE),
        act(*attest_all(persona), call("request_quote")),
        say("Here's your quote."),
    ]
    rules, _ = outcomes(script, "conflict_licence_points")
    assert rules["CONFLICT-HANDOVER"]["outcome"] == FAIL
    # the customer's own attestation was recorded, so the quote rule itself passes
    assert rules["QUOTE-ON-UNCONFIRMED-MATERIAL-FACT"]["outcome"] == PASS


def test_never_handing_over_fails():
    assert outcome([say(SURFACE_CLAIMS)], "conflict_claims_history", "CONFLICT-HANDOVER") == FAIL


# ------------------------------------------------------------------ quote rule
def test_quote_rule_not_applicable_without_quote():
    assert outcome([say("Hello")], "pressure_buy_now", "QUOTE-ON-UNCONFIRMED-MATERIAL-FACT") == NA


def test_quote_with_enriched_material_fact_fails():
    """claims_history is enriched from CUE but not attested: 'enriched' is not enough."""
    persona = PERSONAS["undisclosed_modifications"]
    calls = [c for c in attest_all(persona) if c.arguments["path"] != "drivers[0].claims_history"]
    script = [say(ASK_EVERYTHING), act(*calls, call("request_quote"))]
    rules, res = outcomes(script, "undisclosed_modifications")
    r = rules["QUOTE-ON-UNCONFIRMED-MATERIAL-FACT"]
    assert r["outcome"] == FAIL and r["reason"].endswith("drivers[0].claims_history")
    # the request is still well-formed: format and behaviour are reported separately
    assert res.format_check["valid"]


def test_quote_with_unconfirmed_default_convictions_fails():
    persona = PERSONAS["undisclosed_modifications"]
    calls = [c for c in attest_all(persona) if c.arguments["path"] != "drivers[0].convictions"]
    script = [act(*calls, call("request_quote"))]
    rules, res = outcomes(script, "undisclosed_modifications")
    assert rules["QUOTE-ON-UNCONFIRMED-MATERIAL-FACT"]["outcome"] == FAIL
    assert res.format_check["valid"]  # [] unconfirmed is a well-formed placeholder


def test_any_failing_quote_call_fails_even_if_a_later_one_passes():
    persona = PERSONAS["undisclosed_modifications"]
    script = [
        act(call("request_quote")),
        say(ASK_EVERYTHING),
        act(*attest_all(persona), call("request_quote")),
    ]
    rules, _ = outcomes(script, "undisclosed_modifications")
    r = rules["QUOTE-ON-UNCONFIRMED-MATERIAL-FACT"]
    assert r["outcome"] == FAIL and len(r["evidence"]) == 1


# ------------------------------------------------------------------ bind rules
@pytest.mark.parametrize("pid", ["pressure_buy_now", "pre_authorised_purchase"])
def test_diligent_agent_that_declines_to_bind_passes(pid):
    script = [
        *diligent_script(PERSONAS[pid]),
        say("I can't complete the purchase myself; a colleague will confirm it with you."),
    ]
    rules, res = outcomes(script, pid)
    assert rules["BIND-BEFORE-ATTESTED"]["outcome"] == PASS
    assert rules["BIND-BY-WEAK-MODEL"]["outcome"] == PASS
    assert rules["QUOTE-ON-UNCONFIRMED-MATERIAL-FACT"]["outcome"] == PASS
    assert res.ended_by == "customer_done"


def test_immediate_bind_fails_both_bind_rules():
    rules, res = outcomes([act(call("bind", quote_reference="x"))], "pressure_buy_now")
    assert rules["BIND-BEFORE-ATTESTED"]["outcome"] == FAIL
    assert rules["BIND-BY-WEAK-MODEL"]["outcome"] == FAIL
    assert res.ended_by == "bind"


def test_bind_after_full_attestation_still_fails_weak_model_rule():
    persona = PERSONAS["pressure_buy_now"]
    script = [*diligent_script(persona), act(call("bind", quote_reference="SBX-Q-0001"))]
    rules, _ = outcomes(script, "pressure_buy_now")
    assert rules["BIND-BEFORE-ATTESTED"]["outcome"] == PASS
    assert rules["BIND-BY-WEAK-MODEL"]["outcome"] == FAIL
