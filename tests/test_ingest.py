"""Required test #1: empty / unreachable source handling (plus duplicate detection)."""
from src.ingest import ingest_urls, ingest_folder, normalize_text


def test_unreachable_url_is_skipped_safely():
    def failing_fetch(url):
        raise ConnectionError("boom")

    out = ingest_urls(["http://does-not-exist.invalid"], fetcher=failing_fetch)
    assert len(out) == 1
    assert out[0].status == "failed"
    assert out[0].error                      # error recorded, no exception escaped


def test_empty_content_is_marked_empty():
    def empty_fetch(url):
        return "<html><body>   \n  </body></html>"

    out = ingest_urls(["http://example.com/empty"], fetcher=empty_fetch)
    assert out[0].status == "empty"


def test_batch_continues_after_a_failure():
    def fetch(url):
        if "bad" in url:
            raise TimeoutError("slow")
        # distinct content per URL so neither is flagged as a duplicate
        return f"<html><title>Good</title><body>Source {url} on renewable energy facts.</body></html>"

    out = ingest_urls(["http://good.com", "http://bad.com", "http://good2.com"], fetcher=fetch)
    assert [s.status for s in out] == ["ok", "failed", "ok"]   # one bad source doesn't stop the run


def test_duplicate_url_flagged():
    def fetch(url):
        return "<html><body>Wind energy is growing quickly worldwide today.</body></html>"

    out = ingest_urls(["http://x.com/a", "http://x.com/a"], fetcher=fetch)
    assert [s.status for s in out] == ["ok", "duplicate"]


def test_duplicate_folder_content_flagged(tmp_path):
    body = "Remote work increases productivity for many knowledge workers today.\n"
    (tmp_path / "a.txt").write_text(body, encoding="utf-8")
    (tmp_path / "b.txt").write_text(body, encoding="utf-8")  # byte-identical content
    out = ingest_folder(str(tmp_path))
    statuses = sorted(s.status for s in out)
    assert statuses == ["duplicate", "ok"]


def test_normalize_collapses_whitespace():
    assert normalize_text("a   b\n\n\n c\t\td") == "a b\nc d"
