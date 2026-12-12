"""Test startup without an index rebuild."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from llmdoc.app import LLMDocApp
from llmdoc.fetcher import FetchedDocument, SourceBatch


def test_concurrent_start(sample_config, tmp_path):
    sample_config.db_path = str(tmp_path / "new dir" / "cache.sqlite3")
    start = Barrier(4)

    def create(_):
        start.wait(timeout=5)
        return LLMDocApp.create(sample_config)

    with ThreadPoolExecutor(max_workers=4) as pool:
        apps = list(pool.map(create, range(4)))
    page = FetchedDocument("url", "title", "visible")
    apps[0].store.publish([SourceBatch(sample_config.sources[0], [page], [])])
    for app in [*apps, LLMDocApp.create(sample_config)]:
        assert app.store.search("visible", 5, None)[0].url == "url"


@pytest.mark.parametrize("kind", ["foreign", "sqlite", "version"])
def test_foreign_file(sample_config, kind):
    path = Path(sample_config.db_path)
    if kind == "foreign":
        path.write_bytes(b"other database data")
    else:
        if kind == "version":
            LLMDocApp.create(sample_config)
        with closing(sqlite3.connect(path)) as con:
            con.execute("PRAGMA user_version=999")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="new path"):
        LLMDocApp.create(sample_config)
    assert path.read_bytes() == original


def test_empty_configuration(monkeypatch, temp_db_path, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLMDOC_SOURCES", raising=False)
    monkeypatch.setenv("LLMDOC_DB_PATH", temp_db_path)
    app = LLMDocApp.create()
    assert app.store.stats() == []
    assert app.store.search("anything", 5, None) == []
    assert app.store.counts() == (0, 0)
