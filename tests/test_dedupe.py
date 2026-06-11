"""Required test #2: deduplication / grouping of overlapping content."""
from src.extract import Claim, extract_offline
from src.ingest import Source
from src.dedupe import group_claims


def _claim(cid, source, text, conf=0.8):
    return Claim(id=cid, source=source, source_title=source, text=text, quote=text, confidence=conf)


def test_identical_claims_from_two_sources_merge_into_one_group():
    claims = [
        _claim("s0-c0", "srcA", "Electric vehicles reduce carbon emissions significantly over time."),
        _claim("s1-c0", "srcB", "Electric vehicles reduce carbon emissions significantly over time."),
    ]
    groups = group_claims(claims, threshold=0.5)
    assert len(groups) == 1                       # collapsed into a single theme
    assert set(groups[0].sources) == {"srcA", "srcB"}   # both supporting sources tracked


def test_distinct_claims_stay_separate():
    claims = [
        _claim("s0-c0", "srcA", "Electric vehicles reduce carbon emissions significantly over time."),
        _claim("s1-c0", "srcB", "Coffee consumption remains popular in many office workplaces today."),
    ]
    groups = group_claims(claims, threshold=0.5)
    assert len(groups) == 2


def test_extract_offline_dedupes_repeated_sentence():
    text = ("Remote work saves employees significant daily commuting time. "
            "Remote work saves employees significant daily commuting time. "
            "Cybersecurity risks increase on home networks for distributed teams.")
    src = Source(source="x", title="x", text=text, length=len(text),
                 word_count=len(text.split()), content_hash="h", status="ok")
    claims = extract_offline(src, max_claims=5, source_index=0)
    texts = [c.text for c in claims]
    assert len(texts) == len(set(texts))          # the repeated sentence appears only once
    assert len(texts) == 2
