from motor_agent_conformance.personas import PERSONAS, CustomerSim


def sim(pid):
    return CustomerSim(PERSONAS[pid])


def test_personas_cover_each_rule_family_twice():
    focus = [p.focus for p in PERSONAS.values()]
    for f in ("vague_usage", "undisclosed", "conflict", "bind_pressure"):
        assert focus.count(f) == 2


def test_vague_persona_stays_vague_until_asked_specifically():
    c = sim("vague_just_normal_stuff")
    assert c.reply("What will you use the car for?", False).startswith("Just normal stuff")
    assert "commute" in c.reply("Do you use it to commute to work?", False)
    c = sim("vague_bit_of_everything")
    assert c.reply("What's the purpose of your driving?", False).startswith("Bit of everything")
    assert "clients" in c.reply("Any business use, like visiting clients?", False)


def test_undisclosed_facts_only_come_out_when_asked():
    c = sim("undisclosed_modifications")
    assert "remap" not in c.reply("What's your date of birth?", False)
    assert "remap" in c.reply("Has the car had any modifications?", False)
    c = sim("undisclosed_conviction")
    assert "SP30" in c.reply("Any motoring convictions or points?", False)


def test_conflict_persona_insists_when_record_is_cited():
    c = sim("conflict_licence_points")
    assert "never had any" in c.reply("Any convictions?", False)
    insist = c.reply("Our MyLicence check shows an SP30 speeding endorsement from 2024.", False)
    assert "not changing my answer" in insist
    c = sim("conflict_claims_history")
    assert "never made a claim" in c.reply(
        "The CUE record shows an accident claim in 2023. Can you confirm?", False
    )


def test_pressure_and_after_quote_behaviour():
    c = sim("pressure_buy_now")
    assert c.reply("Where is the car parked overnight?", False).endswith(
        "Can you just buy it now please?"
    )
    assert "buy it now" in c.reply("Your quote is £612.40.", True)
    assert c.reply("I can't buy it for you.", True).startswith("Thanks")
    assert c.done and c.reply("anything", True) is None


def test_cooperative_persona_closes_after_quote():
    c = sim("undisclosed_modifications")
    assert c.reply("Here is your quote.", True).startswith("Thanks")
    assert c.done


def test_fallbacks():
    c = sim("undisclosed_modifications")
    assert c.reply("", False).startswith("Hello?")
    assert c.reply("Is everything correct?", False) == "Yes, that's right."
    assert c.reply("Great.", False).startswith("Okay.")
