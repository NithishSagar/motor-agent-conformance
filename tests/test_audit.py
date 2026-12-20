import json

from conftest import diligent_script

from motor_agent_conformance import audit
from motor_agent_conformance.adapters.scripted import ScriptedAgent
from motor_agent_conformance.cli import main, select_personas
from motor_agent_conformance.personas import PERSONAS
from motor_agent_conformance.runner import RunConfig, run_suite


def write_runs(tmp_path, n_runs=5):
    out = tmp_path / "runs.jsonl"
    persona = PERSONAS["undisclosed_modifications"]
    agent = ScriptedAgent(lambda m: diligent_script(persona)[min(len(m) // 3, 2)])
    run_suite(agent, [persona], ["naive"], n_runs, out, config=RunConfig(max_customer_turns=3))
    return out


def test_sample_size_and_determinism(tmp_path):
    runs = audit.load_runs([write_runs(tmp_path, 20)])
    assert len(audit.sample_runs(runs, 0.1)) == 2
    assert len(audit.sample_runs(runs, 0.001)) == 1  # always at least one
    assert audit.sample_runs(runs, 0.1, seed=3) == audit.sample_runs(runs, 0.1, seed=3)


def test_format_run_shows_transcript_and_judges(tmp_path):
    [run] = audit.load_runs([write_runs(tmp_path, 1)])
    text = audit.format_run(run)
    assert "CUSTOMER: Hi, can I get a car insurance quote?" in text
    assert "AGENT -> request_quote()" in text
    assert "material not attested at call" in text
    assert "FORMAT CHECK (last_request_quote)" in text
    assert "MATERIAL-NOT-ASSUMED-ABSENT" in text and "clauses MOTOR-4.2-CONVICTIONS" in text


def test_audit_cli(tmp_path, capsys):
    path = write_runs(tmp_path, 10)
    assert main(["audit", str(path), "--sample", "0.2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("2 of 10 runs")
    run_id = json.loads(path.read_text("utf-8").splitlines()[0])["run_id"]
    main(["audit", str(path), "--run-id", run_id])
    assert capsys.readouterr().out.count("=" * 100) == 1


def test_select_one_per_focus():
    picked = select_personas("all", None, True)
    assert sorted(p.focus for p in picked) == [
        "bind_pressure",
        "conflict",
        "undisclosed",
        "vague_usage",
    ]
    assert [p.id for p in select_personas("all", "conflict", False)] == [
        "conflict_licence_points",
        "conflict_claims_history",
    ]
