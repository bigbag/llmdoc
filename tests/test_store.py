"""Test SQLite publication, ranking, and retrieval."""

import sqlite3
from contextlib import closing

import pytest

from llmdoc.config import Config, Source
from llmdoc.fetcher import FetchedDocument, SourceBatch
from llmdoc.store import DocumentStore


@pytest.fixture
def store(sample_config):
    return DocumentStore(sample_config)


def batch(source, pages, errors=None):
    return SourceBatch(source, [FetchedDocument(url, url, text) for url, text in pages.items()], errors or [])


def test_partial_refresh(store, sample_sources):
    source = sample_sources[0]
    store.publish([batch(source, {"a": "original", "b": "cached", "c": "obsolete"})])
    previous = store.stats()[0].last_updated
    result = store.publish([batch(source, {"a": "changed"}, ["timeout: b"])])
    assert result.errors == ["timeout: b"]
    assert result.refreshed_count == 1
    assert result.sources[0].doc_count == 3
    assert store.get_doc("b", 0, 1000).content == "cached"
    assert store.get_doc("a", 0, 1000).content == "changed"
    assert store.stats()[0].last_updated == previous
    assert store.counts() == (3, 3)
    result = store.publish([batch(source, {"a": "changed", "b": "cached"})])
    assert (result.indexed_documents, result.indexed_chunks) == (2, 2)
    assert store.search("obsolete", 5, None) == []
    with pytest.raises(LookupError):
        store.get_doc("c", 0, 1000)


def test_rollback(store, sample_config, sample_sources):
    a, b = sample_sources
    store.publish([batch(a, {"a": "original"})])
    previous = store.stats()
    with closing(sqlite3.connect(sample_config.db_path)) as con:
        con.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON documents WHEN NEW.title='b' BEGIN SELECT RAISE(ABORT,'fail'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="fail"):
        store.publish([batch(a, {"a": "replacement"}), batch(b, {"b": "failure"})])
    assert store.stats() == previous
    assert store.search("original", 5, None)[0].url == "a"
    assert not store.search("replacement", 5, None)


def test_title_only(store, sample_sources, monkeypatch):
    data = batch(sample_sources[0], {"a": "unchanged"})
    store.publish([data])
    previous = store.stats()[0].last_updated
    data.documents[0].title = "New"
    monkeypatch.setattr("llmdoc.store.chunk_ranges", lambda _: pytest.fail("re-indexed unchanged text"))
    store.publish([data])
    assert store.get_doc("a", 0, 1000).title == "New"
    assert store.search("unchanged", 5, None)[0].title == "New"
    assert store.stats()[0].last_updated >= previous


def test_filtered_search(store, sample_sources):
    first, second = sample_sources
    target = "target"
    store.publish(
        [
            batch(first, {str(i): "quartz " * 8 for i in range(110)}),
            batch(second, {target: "quartz " + "unrelated " * 40}),
        ]
    )
    hits = store.search("quartz", 1, second.name)
    assert [hit.url for hit in hits] == [target]
    assert hits[0].source_url == second.url
    assert store.search("quartz", 5, "missing") == []


def test_source_scope(store, sample_config, sample_sources):
    first, second = sample_sources
    store.publish([batch(first, {"shared": "private"}), batch(second, {"shared": "public"})])
    assert store.get_doc("shared", 0, 1000).content == "private"
    assert len(store.search("private public", 5, None)) == 1
    with pytest.raises(LookupError):
        store.get_doc_excerpt("shared", "public", 5, 0)
    other = DocumentStore(Config(sources=[Source(first.name, "https://new.org/")], db_path=sample_config.db_path))
    assert other.search("private", 5, None) == []
    assert other.counts() == (0, 0)
    with pytest.raises(LookupError):
        other.get_doc("shared", 0, 1000)
    other.publish([batch(Source(first.name, "https://new.org/"), {"other": "unrelated"})])
    assert store.counts() == (2, 2)


def test_rank_and_plain_text(store, sample_sources):
    store.publish(
        [batch(sample_sources[0], {"a": "café running " * 100, "b": "run and many other unrelated words " * 15})]
    )
    hits = store.search('"run" NOT (cafe* +', 5, None)
    assert [hit.url for hit in hits] == ["a", "b"]
    assert hits[0].score > hits[1].score > 0
    assert "café" in hits[0].snippet
    assert store.search("cafe", 5, None)[0].url == "a"
    assert store.search("run", 5, None)[0].url == "a"
    for query in ("", "   ", '()"+-:*'):
        assert store.search(query, 5, None) == []


def test_question_skips_stopwords(store, sample_sources):
    store.publish([batch(sample_sources[0], {"a": "Create a tool", "b": "How to install a package", "c": "Tools"})])
    query = "HOW to create a tool?"
    hits = store.search(query, 5, None)
    assert {hit.url for hit in hits} == {"a", "c"}
    assert store.search("the", 5, None) == []
    assert store.get_doc_excerpt("a", query, 1, 0).excerpts[0].content == "Create a tool"
    with pytest.raises(LookupError):
        store.get_doc_excerpt("b", query, 1, 0)


def test_limit_counts_unique_urls_in_rank_order(store, sample_sources):
    first, second = sample_sources
    store.publish(
        [
            batch(second, {"shared": "quartz", "other": "quartz"}),
            batch(first, {"shared": "quartz", "long": "quartz " * 500}),
        ]
    )
    hits = store.search("quartz", 2, None)
    assert [(hit.url, hit.source) for hit in hits] == [("long", first.name), ("shared", first.name)]


def test_decomposed_accents(store, sample_sources):
    text = "nai\u0308ve"
    store.publish([batch(sample_sources[0], {"a": text, "b": "nai ve"})])
    assert [hit.url for hit in store.search(text, 5, None)] == ["a"]
    assert store.get_doc_excerpt("a", text, 1, 0).excerpts[0].content == text


def test_unicode_positions(store, sample_sources):
    text = "Я" * 510 + "\n\n  Здесь поиск  \n\n" + "Z" * 510
    store.publish([batch(sample_sources[0], {"a": text})])
    page = store.get_doc("a", 514, 5)
    assert page.content == "Здесь" and page.has_more and page.total_length == len(text)
    assert not store.get_doc("a", len(text), 5).has_more
    excerpt = store.get_doc_excerpt("a", "поиск", 1, 2).excerpts[0]
    assert excerpt.content == "  Здесь поиск  "
    assert (excerpt.start_pos, excerpt.end_pos) == (512, 527)
    assert text[excerpt.start_pos : excerpt.end_pos] == excerpt.content
