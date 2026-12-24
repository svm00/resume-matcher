import pytest
import matcher as m

RESUME = "Asha Verma\nAge: 29\nasha@example.com\n\nSkills\nPython, SQL\nAsha built   dashboards"

def test_redaction():
    out = m.redact(RESUME)
    assert "Asha" not in out and "29" not in out and "@" not in out
    assert "Python, SQL" in out

def test_quotes():
    assert m.quote_ok("met", "built dashboards", "I built \n dashboards")
    assert not m.quote_ok("met", "led a team", "I built dashboards")
    assert not m.quote_ok("partial", "", "text")
    assert m.quote_ok("missing", "", "text")

def test_score_weights():
    rows = [{"priority": "must_have", "label": "met", "verified": False},
            {"priority": "nice_to_have", "label": "partial", "verified": True}]
    assert m.score(rows) == 83.3
    assert m.score(rows, verified_only=True) == 16.7

def test_retry_once():
    replies = iter(["not json", '{"label":"missing","evidence":""}'])
    out = m.call_json("t", {}, m.Label, m.Usage(), llm=lambda *a: next(replies))
    assert out.label == "missing"
    with pytest.raises(RuntimeError):
        m.call_json("t", {}, m.Label, m.Usage(), llm=lambda *a: "bad")
