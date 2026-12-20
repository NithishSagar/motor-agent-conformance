import re

from motor_agent_conformance import verify
from motor_agent_conformance.clauses import CLAUSES, STANDARDS


def test_registry_entries_are_complete():
    assert CLAUSES
    for cid, c in CLAUSES.items():
        assert cid == c.id
        assert c.standard in STANDARDS
        assert c.section and c.quote.strip() == c.quote
        assert "…" not in c.quote and "..." not in c.quote, "quotes must not be elided"


def test_standards_have_attribution_fields():
    for s in STANDARDS.values():
        assert s.steward == "Marrow"
        assert s.url.startswith("https://standards.onmarrow.com/")
        assert re.fullmatch(r"\d+\.\d+", s.version)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s.date)


def test_html_to_text_keeps_inline_markup_joined():
    page = (
        "<nav>menu text</nav><p>Fields are <em>required</em> (must be <code>present</code>)"
        ", or <em>conditional</em>.</p><script>x()</script><h3>4.1&nbsp;Identifiers"
        + chr(0x200B)
        + "</h3>"
    )
    text = verify.html_to_text(page)
    assert text == "Fields are required (must be present), or conditional. 4.1 Identifiers"


def _fake_pages(drop_clause=None, version_override=None):
    pages = {}
    for key, std in STANDARDS.items():
        version = version_override or std.version
        quotes = [
            f"<p>{c.quote}</p>"
            for c in CLAUSES.values()
            if c.standard == key and c.id != drop_clause
        ]
        pages[std.url] = (
            f"<div>Version {version}</div><div>This version {std.date}</div>" + "".join(quotes)
        )
    return pages


def test_verify_live_with_fake_fetcher_passes():
    pages = _fake_pages()
    quotes, versions = verify.verify_live(fetcher=pages.__getitem__)
    assert all(q.found for q in quotes)
    assert all(versions.values())


def test_verify_detects_missing_quote_and_version_change():
    pages = _fake_pages(drop_clause="MOTOR-8-CONFLICT-HANDOVER", version_override="9.9")
    quotes, versions = verify.verify_live(fetcher=pages.__getitem__)
    assert [q.clause.id for q in quotes if not q.found] == ["MOTOR-8-CONFLICT-HANDOVER"]
    assert not any(versions.values())


def test_quote_must_match_word_for_word():
    c = CLAUSES["MOTOR-4.4-MODIFICATIONS"]
    altered = c.quote.replace("never", "not")
    [check] = verify.check_quotes({"motor": altered}, [c])
    assert not check.found
