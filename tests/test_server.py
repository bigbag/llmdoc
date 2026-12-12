"""Test refresh from simultaneous readers, writers, and MCP clients."""

import asyncio
import sqlite3
import sys
import threading
from contextlib import closing
from datetime import datetime, timedelta

import httpx
import pytest
from fastmcp import Client

from llmdoc.app import LLMDocApp
from llmdoc.config import Config, Source
from llmdoc.refresh import do_refresh
from llmdoc.server import mcp


@pytest.fixture
def config(temp_db_path):
    return Config(sources=[Source("docs", "https://example.org/llms.txt")], db_path=temp_db_path)


@pytest.mark.asyncio
async def test_successive_refreshes(config, http_transport):
    writer = LLMDocApp.create(config)
    reader = LLMDocApp.create(config)
    url = "https://example.org/doc.md"
    content = "initial"

    def serve(request):
        return httpx.Response(200, text=content if str(request.url) == url else "[Doc](doc.md)")

    http_transport(serve)
    await do_refresh(writer)
    for new in ("replacement", "latest"):
        old, content = content, new
        with closing(sqlite3.connect(config.db_path)) as snapshot:
            snapshot.execute("BEGIN")
            assert snapshot.execute("SELECT content FROM documents").fetchone() == (old,)
            result = await do_refresh(writer)
            assert snapshot.execute("SELECT content FROM documents").fetchone() == (old,)
        assert (result.refreshed_count, result.indexed_documents, result.indexed_chunks) == (1, 1, 1)
        for app in (reader, writer):
            assert app.store.search(old, 5, None) == []
            assert app.store.get_doc(url, 0, 1000).content == new
            assert app.store.search(new, 5, None)[0].snippet == new
            assert app.store.get_doc_excerpt(url, new, 1, 0).excerpts[0].content == new
            assert app.store.stats()[0].doc_count == 1


@pytest.mark.asyncio
async def test_empty_nested_list_keeps_cached_pages(config, http_transport):
    app = LLMDocApp.create(config)
    pages = {
        "/llms.txt": "[Intro](intro.md)\n[Build](_llms/build.txt)",
        "/_llms/build.txt": "[Tool](/tool.md)",
        "/intro.md": "Intro",
        "/tool.md": "Create a tool",
    }
    http_transport(lambda request: httpx.Response(200, text=pages[request.url.path]))
    await do_refresh(app)
    pages["/_llms/build.txt"] = "[Top](#top)"
    pages["/intro.md"] = "Updated"
    result = await do_refresh(app)
    assert result.errors and "_llms/build.txt" in result.errors[0]
    assert app.store.search("how to create a tool", 1, None)[0].snippet == "Create a tool"
    assert app.store.search("updated", 1, None)[0].snippet == "Updated"


@pytest.mark.asyncio
async def test_competing_refresh(config, http_transport):
    writer, other = LLMDocApp.create(config), LLMDocApp.create(config)
    started = asyncio.Event()
    calls = 0

    async def serve(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.Event().wait()
        return httpx.Response(200, text="[Doc](doc.md)")

    http_transport(serve)
    primary = asyncio.create_task(do_refresh(writer, force=False))
    try:
        await asyncio.wait_for(started.wait(), 5)
        result = await do_refresh(other)
        assert result.skipped and calls == 1
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            """
import asyncio, sys
from llmdoc.app import LLMDocApp
from llmdoc.config import Config, Source
from llmdoc.refresh import do_refresh
app = LLMDocApp.create(Config(db_path=sys.argv[1], sources=[Source('test', 'invalid')]))
assert asyncio.run(do_refresh(app)).skipped
""",
            config.db_path,
        )
        assert await asyncio.wait_for(process.wait(), 10) == 0
    finally:
        primary.cancel()
        with pytest.raises(asyncio.CancelledError):
            await primary
    assert other.store.counts() == (0, 0)
    assert (await do_refresh(other)).indexed_documents == 1


@pytest.mark.asyncio
async def test_cancel_writer(config, http_transport, monkeypatch):
    config.sources[0].url = "https://example.org/page.md"
    writer, reader = LLMDocApp.create(config), LLMDocApp.create(config)
    http_transport(lambda request: httpx.Response(200, text="original"))
    await do_refresh(writer)
    published = writer.store.publish
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    release = threading.Event()

    def paused(batches):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return published(batches)

    monkeypatch.setattr(writer.store, "publish", paused)
    existing_tasks = asyncio.all_tasks()
    primary = asyncio.create_task(do_refresh(writer))
    try:
        await asyncio.wait_for(started.wait(), 5)
        # Loop shutdown cancels the refresh and all tasks it started.
        for task in asyncio.all_tasks() - existing_tasks:
            task.cancel()
        await asyncio.sleep(0)
        primary.cancel()
        await asyncio.sleep(0)
        contender = await do_refresh(reader)
        assert contender.skipped and not primary.done()
        assert reader.store.search("original", 5, None)[0].snippet == "original"
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await primary
    assert not (await do_refresh(reader)).skipped


@pytest.mark.asyncio
async def test_automatic_refresh(config, http_transport):
    app = LLMDocApp.create(config)
    responses = iter(["[Page](doc.md)", "saved", "", "[Page](doc.md)", "changed"])
    http_transport(lambda request: httpx.Response(200, text=next(responses)))
    await do_refresh(app, force=False)
    assert (await do_refresh(app, force=False)).skipped
    assert (await do_refresh(app)).errors
    assert LLMDocApp.create(config).store.search("saved", 1, None)[0].snippet == "saved"
    with closing(sqlite3.connect(config.db_path)) as con, con:
        con.execute("UPDATE sources SET last_updated = ?", [(datetime.now() - timedelta(days=2)).isoformat()])
    assert (await do_refresh(app, force=False)).refreshed_count == 1
    assert app.store.search("changed", 1, None)[0].snippet == "changed"


@pytest.mark.asyncio
async def test_mcp_tools(config, monkeypatch, http_transport):
    config.skip_startup_refresh = True
    monkeypatch.setattr("llmdoc.server.load_config", lambda: config)
    http_transport(
        lambda request: httpx.Response(200, text="[API](api.md)" if request.url.path == "/llms.txt" else "café")
    )
    async with Client(mcp) as client:
        assert (await client.call_tool("list_sources", {})).structured_content["result"][0]["doc_count"] == 0
        result = await client.call_tool("refresh_sources", {})
        assert result.structured_content["indexed_documents"] == 1
        hits = await client.call_tool("search_docs", {"query": "cafe", "source": "docs"})
        url = hits.structured_content["result"][0]["url"]
        page = await client.call_tool("get_doc", {"url": url, "offset": 3})
        assert page.structured_content["content"] == "é" and page.structured_content["total_length"] == 4
        excerpt = await client.call_tool("get_doc_excerpt", {"url": url, "query": "cafe"})
        assert excerpt.structured_content["excerpts"][0]["content"] == "café"
        assert (await client.call_tool("list_sources", {})).structured_content["result"][0]["doc_count"] == 1
        assert "docs" in (await client.read_resource("doc://sources"))[0].text
        assert (await client.call_tool("get_doc", {"url": "absent"}, raise_on_error=False)).is_error
    assert not hasattr(mcp, "_llmdoc_app")
