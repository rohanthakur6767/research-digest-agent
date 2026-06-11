"""Required test #3: preservation of conflicting claims."""
from src.extract import Claim
from src.dedupe import group_claims


def _claim(cid, source, text, conf=0.8):
    return Claim(id=cid, source=source, source_title=source, text=text, quote=text, confidence=conf)


def test_conflicting_claims_are_preserved_and_flagged():
    claims = [
        _claim("s0-c0", "studyA", "Remote work increases employee productivity for most teams."),
        _claim("s1-c0", "studyB", "Remote work decreases employee productivity for most teams."),
    ]
    groups = group_claims(claims, threshold=0.4)

    all_texts = [c.text for g in groups for c in g.claims]
    assert any("increases" in t for t in all_texts)     # both viewpoints survive...
    assert any("decreases" in t for t in all_texts)

    all_sources = {c.source for g in groups for c in g.claims}
    assert {"studyA", "studyB"} <= all_sources          # ...each still attributed

    assert any(g.conflicting for g in groups)           # and the disagreement is flagged


def test_no_claim_is_dropped_during_grouping():
    claims = [
        _claim("s0-c0", "a", "Solar energy is becoming cheaper almost every year worldwide."),
        _claim("s1-c0", "b", "Solar energy is becoming more expensive almost every year worldwide."),
        _claim("s2-c0", "c", "Wind energy capacity is expanding rapidly across many countries."),
    ]
    groups = group_claims(claims, threshold=0.4)
    total = sum(len(g.claims) for g in groups)
    assert total == 3                                   # grouping never discards a claim
