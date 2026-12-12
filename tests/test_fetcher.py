"""Tests for llmdoc.fetcher module."""

import asyncio

import httpx2
import pytest

from llmdoc.config import Source
from llmdoc.fetcher import DocLink, DocumentFetcher, FetchedDocument


class TestDocLink:
    """Tests for DocLink class."""

    def test_create_doc_link(self):
        """Test creating a DocLink."""
        link = DocLink(
            title="Test Doc",
            url="https://example.com/doc.md",
            description="A test document",
        )
        assert link.title == "Test Doc"
        assert link.url == "https://example.com/doc.md"
        assert link.description == "A test document"

    def test_create_doc_link_no_description(self):
        """Test creating a DocLink without description."""
        link = DocLink(title="Test", url="https://example.com/doc.md")
        assert link.description is None


class TestFetchedDocument:
    """Tests for FetchedDocument class."""

    def test_create_fetched_document(self):
        """Test creating a FetchedDocument."""
        doc = FetchedDocument(
            url="https://example.com/doc.md",
            title="Test Doc",
            content="# Test\n\nContent here.",
        )
        assert doc.url == "https://example.com/doc.md"
        assert doc.title == "Test Doc"
        assert doc.content == "# Test\n\nContent here."


class TestDocumentFetcher:
    """Tests for DocumentFetcher class."""

    def test_create_fetcher(self):
        """Test creating a fetcher."""
        fetcher = DocumentFetcher(timeout=30.0, max_concurrent=10)
        assert fetcher.timeout == 30.0
        assert fetcher.max_concurrent == 10

    def test_create_fetcher_defaults(self):
        """Test fetcher default values."""
        fetcher = DocumentFetcher()
        assert fetcher.timeout == 30.0
        assert fetcher.max_concurrent == 5


class TestParseLlmsTxt:
    """Tests for llms.txt parsing."""

    def test_parse_basic_links(self, document_fetcher, sample_llms_txt):
        """Test parsing basic links from llms.txt."""
        links = document_fetcher.parse_llms_txt(sample_llms_txt, "https://example.com/llms.txt")

        assert len(links) == 3
        assert links[0].title == "Getting Started"
        assert links[0].url == "https://example.com/getting-started.md"
        assert links[0].description == "How to get started"

    def test_parse_resolves_relative_urls(self, document_fetcher):
        """Test that relative URLs are resolved."""
        content = "- [Doc](docs/page.md)"
        links = document_fetcher.parse_llms_txt(content, "https://example.com/llms.txt")

        assert len(links) == 1
        assert links[0].url == "https://example.com/docs/page.md"

    def test_parse_absolute_urls_unchanged(self, document_fetcher):
        """Test that absolute URLs are unchanged."""
        content = "- [External](https://other.com/doc.md)"
        links = document_fetcher.parse_llms_txt(content, "https://example.com/llms.txt")

        assert len(links) == 1
        assert links[0].url == "https://other.com/doc.md"

    def test_parse_link_without_description(self, document_fetcher):
        """Test parsing links without descriptions."""
        content = "- [Just a Link](page.md)"
        links = document_fetcher.parse_llms_txt(content, "https://example.com/llms.txt")

        assert len(links) == 1
        assert links[0].title == "Just a Link"
        assert links[0].description is None

    def test_parse_empty_content(self, document_fetcher):
        """Test parsing empty content."""
        links = document_fetcher.parse_llms_txt("", "https://example.com/llms.txt")
        assert links == []

    def test_parse_no_links(self, document_fetcher):
        """Test parsing content with no links."""
        content = "# Project\n\n> Description\n\nJust text, no links."
        links = document_fetcher.parse_llms_txt(content, "https://example.com/llms.txt")
        assert links == []


class TestUrlHelpers:
    """Tests for URL helper methods."""

    def test_is_markdown_url(self, document_fetcher):
        """Test detecting markdown URLs."""
        assert document_fetcher._is_markdown_url("https://example.com/doc.md")
        assert document_fetcher._is_markdown_url("https://example.com/doc.markdown")
        assert not document_fetcher._is_markdown_url("https://example.com/doc.html")
        assert not document_fetcher._is_markdown_url("https://example.com/doc.txt")

    def test_is_text_url(self, document_fetcher):
        """Test detecting text URLs."""
        assert document_fetcher._is_text_url("https://example.com/doc.txt")
        assert document_fetcher._is_text_url("https://example.com/llms.txt")
        assert not document_fetcher._is_text_url("https://example.com/doc.md")
        assert not document_fetcher._is_text_url("https://example.com/doc.html")

    def test_is_llms_txt_url(self, document_fetcher):
        """Test detecting llms.txt URLs."""
        assert document_fetcher.is_llms_txt_url("https://example.com/llms.txt")
        assert document_fetcher.is_llms_txt_url("https://example.com/path/llms.txt")
        assert not document_fetcher.is_llms_txt_url("https://example.com/other.txt")
        assert not document_fetcher.is_llms_txt_url("https://example.com/llms.md")

    def test_is_html_content(self, document_fetcher):
        """Test detecting HTML content."""
        assert document_fetcher._is_html("<!DOCTYPE html><html>...")
        assert document_fetcher._is_html("<html><head>...")
        assert document_fetcher._is_html("<body>Content</body>")
        assert not document_fetcher._is_html("# Markdown\n\nContent")
        assert not document_fetcher._is_html("Plain text")


class TestTitleExtraction:
    """Tests for title extraction."""

    def test_extract_title_from_markdown(self, document_fetcher, sample_markdown):
        """Test extracting title from markdown."""
        title = document_fetcher._extract_title_from_markdown(sample_markdown)
        assert title == "Getting Started"

    def test_extract_title_no_h1(self, document_fetcher):
        """Test extracting title when no H1 exists."""
        content = "## Second Level\n\nNo H1 heading."
        title = document_fetcher._extract_title_from_markdown(content)
        assert title is None

    def test_extract_title_h1_not_at_start(self, document_fetcher):
        """Test extracting title when H1 is not at the start."""
        content = "Some intro text\n\n# Title Here\n\nMore content."
        title = document_fetcher._extract_title_from_markdown(content)
        assert title == "Title Here"


class TestHtmlToMarkdown:
    """Tests for HTML to Markdown conversion."""

    def test_convert_simple_html(self, document_fetcher):
        """Test converting simple HTML to markdown."""
        html = "<h1>Title</h1><p>Paragraph text.</p>"
        md = document_fetcher._convert_html_to_markdown(html)

        assert "Title" in md
        assert "Paragraph text" in md

    def test_convert_strips_script_tags(self, document_fetcher):
        """Test that script tags are converted (markdownify strips tags but may keep text)."""
        html = "<p>Text</p><script>alert('evil')</script>"
        md = document_fetcher._convert_html_to_markdown(html)

        assert "Text" in md
        # Script tag itself should be removed
        assert "<script>" not in md


@pytest.mark.asyncio
async def test_fetch_sources(document_fetcher, http_transport):
    calls = []
    active = peak = 0

    async def serve(request):
        nonlocal active, peak
        path = request.url.path
        calls.append(path)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        if path == "/llms.txt":
            return httpx2.Response(200, text="[First](a.md)\n[Duplicate](./a.md)\n[Bad](bad.md)\n[Page](page.html)")
        if path == "/bad.md":
            return httpx2.Response(503)
        if path == "/page.html":
            return httpx2.Response(200, html="<h1>Heading</h1><p>Paragraph</p>")
        return httpx2.Response(200, text="Plain" if path == "/a.md" else "# Direct")

    http_transport(serve)
    sources = [Source(path, f"https://example.com/{path}") for path in ("llms.txt", "one.md", "two.md")]
    batches = await document_fetcher.fetch_sources(sources)

    assert calls.count("/a.md") == 1
    assert peak == 2
    assert [doc.title for doc in batches[0].documents] == ["First", "Heading"]
    assert "<h1>" not in batches[0].documents[1].content
    assert len(batches[0].errors) == 1 and "bad.md" in batches[0].errors[0]
    assert batches[1].documents[0].title == "Direct"


@pytest.mark.asyncio
async def test_nested_indexes(document_fetcher, sample_source, http_transport):
    pages = {
        "/llms.txt": "[Build](_llms/build.txt)\n[Python](_llms/build/python.txt)\n[Intro](intro.md)",
        "/_llms/build.txt": "[Python](build/python.txt)\n[Intro](/intro.md#setup)\n[More](/more/llms.txt)",
        "/_llms/build/python.txt": "[Root](/llms.txt#top)\n[API](api.md)",
        "/more/llms.txt": "[Build](/_llms/build.txt)\n[Notes](notes.txt)",
        "/intro.md": "Intro",
        "/_llms/build/api.md": "Reference",
        "/more/notes.txt": "See [unrelated](elsewhere.md)",
    }
    calls = []

    def serve(request):
        calls.append(request.url.path)
        return httpx2.Response(200, text=pages[request.url.path])

    http_transport(serve)
    (batch,) = await document_fetcher.fetch_sources([sample_source])
    assert not batch.errors
    assert sorted(calls) == sorted(pages)
    assert {doc.content for doc in batch.documents} == {"Intro", "Reference", "See [unrelated](elsewhere.md)"}


@pytest.mark.asyncio
async def test_nested_redirect_and_partial_failure(document_fetcher, http_transport):
    source = Source("docs", "https://example.com/_llms/build.txt")

    def serve(request):
        if request.url.path == "/_llms/build.txt":
            return httpx2.Response(302, headers={"location": "/v2/llms.txt"})
        if request.url.path == "/v2/llms.txt":
            return httpx2.Response(200, text="[Page](page.md)\n[Missing](missing/llms.txt)\n[Empty](empty/llms.txt)")
        if request.url.path == "/v2/page.md":
            return httpx2.Response(200, text="Updated")
        if request.url.path == "/v2/empty/llms.txt":
            return httpx2.Response(200, text="No links")
        return httpx2.Response(503)

    http_transport(serve)
    (batch,) = await document_fetcher.fetch_sources([source])
    assert [doc.url for doc in batch.documents] == ["https://example.com/v2/page.md"]
    assert len(batch.errors) == 2
    assert any("missing/llms.txt" in error for error in batch.errors)
    assert any("empty/llms.txt" in error for error in batch.errors)


@pytest.mark.asyncio
async def test_invalid_source_does_not_abort_others(document_fetcher, http_transport):
    http_transport(lambda request: httpx2.Response(200, text="Available"))
    sources = [Source("bad", "https://[broken/llms.txt#top"), Source("good", "https://example.com/intro.md")]
    bad, good = await document_fetcher.fetch_sources(sources)
    assert bad.errors and not bad.documents
    assert good.documents[0].content == "Available"


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "# Service unavailable", "[Invalid](javascript:void)"])
async def test_unusable_listing(document_fetcher, sample_source, http_transport, text):
    http_transport(lambda request: httpx2.Response(200, text=text))
    (batch,) = await document_fetcher.fetch_sources([sample_source])
    assert not batch.documents and batch.errors


@pytest.mark.asyncio
async def test_malformed_listing_link_keeps_valid_siblings(document_fetcher, sample_source, http_transport):
    def serve(request):
        if request.url.path == "/llms.txt":
            return httpx2.Response(200, text="[First](one.md)\n[Bad](https://[broken/page.md)\n[Second](two.md)")
        return httpx2.Response(200, text=request.url.path)

    http_transport(serve)
    (batch,) = await document_fetcher.fetch_sources([sample_source])
    assert [doc.content for doc in batch.documents] == ["/one.md", "/two.md"]
    assert batch.errors and "broken" in batch.errors[0]


@pytest.mark.asyncio
async def test_listing_balanced_parentheses_and_unsupported_schemes(document_fetcher, sample_source, http_transport):
    calls = []

    def serve(request):
        calls.append(str(request.url))
        if request.url.path == "/llms.txt":
            return httpx2.Response(
                200,
                text=(
                    "See [API](https://example.com/api(foo).md), [Relative](guide/a(b(c)).md)!\n"
                    "[Email](mailto:a@example.com) [Phone](tel:123) [FTP](ftp://example.com/a) "
                    "[Script](javascript:void(0))"
                ),
            )
        return httpx2.Response(200, text="Content")

    http_transport(serve)
    (batch,) = await document_fetcher.fetch_sources([sample_source])
    assert not batch.errors
    assert [doc.url for doc in batch.documents] == [
        "https://example.com/api(foo).md",
        "https://example.com/guide/a(b(c)).md",
    ]
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_unbalanced_link_does_not_fetch_truncated_url(document_fetcher, sample_source, http_transport):
    calls = []

    def serve(request):
        calls.append(request.url.path)
        if request.url.path == "/llms.txt":
            return httpx2.Response(200, text="[Broken](api(foo.md)\n[Good](good.md)")
        return httpx2.Response(200, text="Good")

    http_transport(serve)
    (batch,) = await document_fetcher.fetch_sources([sample_source])
    assert calls == ["/llms.txt", "/good.md"]
    assert [doc.content for doc in batch.documents] == ["Good"]
    assert batch.errors


@pytest.mark.asyncio
async def test_redirected_index_cycle_does_not_redownload(document_fetcher, sample_source, http_transport):
    calls = []

    def serve(request):
        path = request.url.path
        calls.append(path)
        if path == "/llms.txt":
            return httpx2.Response(302, headers={"location": "/v2/llms.txt"})
        if path == "/v2/llms.txt":
            return httpx2.Response(200, text="[Topics](_llms/topics.txt)\n[Page](page.md)")
        if path == "/v2/_llms/topics.txt":
            return httpx2.Response(200, text="[Root](../llms.txt)\n[Page](../page.md)")
        return httpx2.Response(200, text="Content")

    http_transport(serve)
    (batch,) = await document_fetcher.fetch_sources([sample_source])
    assert not batch.errors
    assert calls.count("/v2/llms.txt") == 1
    assert calls.count("/v2/page.md") == 1
    assert [doc.title for doc in batch.documents] == ["Page"]


@pytest.mark.asyncio
async def test_direct_source_fragment_removed_but_source_preserved(document_fetcher, http_transport):
    http_transport(lambda request: httpx2.Response(200, text="Content"))
    source = Source("doc", "https://example.com/page.md#section")
    (batch,) = await document_fetcher.fetch_sources([source])
    assert batch.source == source
    assert batch.documents[0].url == "https://example.com/page.md"


@pytest.mark.asyncio
async def test_redirected_indexes_are_seen_before_siblings_are_expanded(
    document_fetcher, sample_source, http_transport
):
    calls = []

    def serve(request):
        path = request.url.path
        calls.append(path)
        if path == "/llms.txt":
            return httpx2.Response(200, text="[Other](_llms/other.txt)\n[Alias](alias/llms.txt)")
        if path == "/_llms/other.txt":
            return httpx2.Response(200, text="[Root](/v2/llms.txt)")
        if path == "/alias/llms.txt":
            return httpx2.Response(302, headers={"location": "/v2/llms.txt"})
        if path == "/v2/llms.txt":
            return httpx2.Response(200, text="[Doc](/page.md)")
        return httpx2.Response(200, text="Content")

    http_transport(serve)
    batches = await document_fetcher.fetch_sources([sample_source, sample_source])
    assert all(not batch.errors for batch in batches)
    assert all(len(batch.documents) == 1 for batch in batches)
    assert calls.count("/v2/llms.txt") == 2
