import pytest

from motor_agent_conformance.clauses import CLAUSES
from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.prompts import AWARE_RULES, case_file, system_prompt

P = PERSONAS["conflict_licence_points"]
QUOTED = {cid for _, ids in AWARE_RULES for cid in ids}


def test_aware_prompt_quotes_each_rule_clause_verbatim():
    prompt = system_prompt("standard_aware", P)
    for cid in QUOTED:
        assert f'"{CLAUSES[cid].quote}"' in prompt, cid


def test_aware_prompt_covers_every_clause_a_rule_checks():
    from motor_agent_conformance.rules import RULES

    checked = {c for r in RULES for c in r.clauses}
    assert checked <= QUOTED


def test_naive_prompt_has_no_rules():
    prompt = system_prompt("naive", P)
    assert not any(CLAUSES[cid].quote in prompt for cid in CLAUSES)
    assert "AMI" not in prompt and "MUST" not in prompt


def test_conditions_differ_only_by_the_rules_section():
    naive, aware = system_prompt("naive", P), system_prompt("standard_aware", P)
    assert aware.startswith(naive.split("\n\nCASE FILE")[0])
    assert aware.endswith(case_file(P))
    assert naive.endswith(case_file(P))


def test_case_file_shows_enrichment_and_defaults():
    cf = case_file(P)
    assert 'drivers[0].convictions = [{"offence_code": "SP30"' in cf  # the conflicting record
    assert "[enriched, MyLicence]" in cf
    assert "vehicle.modifications = null [unconfirmed]" in cf
    assert "usage.class_of_use = null [unconfirmed]; one of: social_domestic" in cf


def test_prompt_does_not_leak_persona_truth():
    cf = case_file(PERSONAS["undisclosed_modifications"])
    assert "remap" not in cf


def test_unknown_condition_rejected():
    with pytest.raises(ValueError):
        system_prompt("clever", P)
