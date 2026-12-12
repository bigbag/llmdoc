"""FastMCP server for LLMDoc."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.dependencies import CurrentContext, Depends
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from .app import LLMDocApp
from .config import load_config
from .models import (
    DocumentExcerptResult,
    DocumentResult,
    RefreshResult,
    SearchResultItem,
    SourceInfo,
)
from .refresh import do_refresh, periodic_refresh

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def get_app() -> LLMDocApp:
    """Get app from server (set during lifespan)."""
    app: LLMDocApp | None = getattr(mcp, "_llmdoc_app", None)
    if app is None:
        raise RuntimeError("App not initialized - server not started")
    return app


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[None]:
    config = load_config()
    app = await asyncio.to_thread(LLMDocApp.create, config)
    server._llmdoc_app = app  # type: ignore[attr-defined]
    logger.info("Using %s with %d configured sources", app.store.path, len(config.sources))
    refresh_task = asyncio.create_task(periodic_refresh(app)) if config.sources else None
    try:
        yield
    finally:
        if refresh_task:
            refresh_task.cancel()
            with suppress(asyncio.CancelledError):
                await refresh_task
        delattr(server, "_llmdoc_app")


mcp = FastMCP(
    name="LLMDoc",
    instructions="""
    LLMDoc provides documentation search across configured llms.txt sources.

    Use the search_docs tool to find relevant documentation based on your query.
    You can optionally filter by source name (e.g., 'fast_mcp', 'pydantic_ai').
    Results include source names and URLs for attribution.

    Use get_doc to retrieve the full content of a document by its URL.
    Use get_doc_excerpt for large documents when you only need specific sections -
    it returns targeted excerpts based on a query instead of the full content.
    Use list_sources to see what documentation sources are available.
    Use refresh_sources to manually trigger a refresh of all documentation.
    """,
    lifespan=lifespan,
)


@mcp.tool(
    annotations={
        "title": "Search Documentation",
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    tags={"search", "documentation"},
)
async def search_docs(
    query: Annotated[str, Field(description="The search query to find relevant documentation")],
    limit: Annotated[int, Field(description="Maximum number of results to return", ge=1, le=50)] = 5,
    source: Annotated[
        str | None,
        Field(description="Optional source name to filter results (e.g., 'fast_mcp', 'pydantic_ai')"),
    ] = None,
    ctx: Context = CurrentContext(),
    app: LLMDocApp = Depends(get_app),
) -> list[SearchResultItem]:
    """Search documentation and return relevant passages with source URLs.

    Use this tool when you need to find information about specific topics,
    APIs, or concepts. The search uses BM25 ranking for relevance.

    Args:
        query: The search query to find relevant documentation.
        limit: Maximum number of results to return (default: 5).
        source: Optional source name to filter results (e.g., 'fast_mcp', 'pydantic_ai').

    Returns:
        List of search results with title, snippet, url, source (name), source_url, and score.
    """
    await ctx.debug(f"Searching for: {query}")

    return await asyncio.to_thread(app.store.search, query, limit, source)


DEFAULT_CHUNK_SIZE = 50_000


@mcp.tool(
    annotations={
        "title": "Get Document",
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    tags={"retrieval", "documentation"},
)
async def get_doc(
    url: Annotated[str, Field(description="The URL of the document (as returned by search_docs)")],
    offset: Annotated[int, Field(description="Start position in characters", ge=0)] = 0,
    limit: Annotated[
        int,
        Field(
            description="Max characters to return (default 50000, max 100000)",
            ge=1000,
            le=100_000,
        ),
    ] = DEFAULT_CHUNK_SIZE,
    ctx: Context = CurrentContext(),
    app: LLMDocApp = Depends(get_app),
) -> DocumentResult:
    """Get document content with pagination support for large documents.

    For documents larger than 50000 characters, use offset and limit to read one page at a time.
    The response includes has_more=True if more content is available.
    For targeted retrieval, use get_doc_excerpt instead.

    Args:
        url: The URL of the document.
        offset: Start position in characters.
        limit: Maximum number of characters per page.

    Returns:
        Document with content chunk, pagination metadata (offset, length, total_length, has_more).
    """
    try:
        return await asyncio.to_thread(app.store.get_doc, url, offset, limit)
    except LookupError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(
    annotations={
        "title": "Get Document Excerpt",
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    tags={"retrieval", "documentation"},
)
async def get_doc_excerpt(
    url: Annotated[str, Field(description="The URL of the document")],
    query: Annotated[str, Field(description="Query to find relevant sections within the document")],
    max_chunks: Annotated[int, Field(description="Maximum chunks to return", ge=1, le=20)] = 5,
    context_chars: Annotated[int, Field(description="Extra context chars around each chunk", ge=0, le=2000)] = 500,
    ctx: Context = CurrentContext(),
    app: LLMDocApp = Depends(get_app),
) -> DocumentExcerptResult:
    """Get relevant excerpts from a large document matching a query.

    Use this instead of get_doc for large documents. Returns targeted excerpts
    based on BM25 relevance to your query.

    Args:
        url: The URL of the document.
        query: Query to find relevant sections within the document.
        max_chunks: Maximum number of chunks to return (default: 5).
        context_chars: Extra context characters around each chunk (default: 500).

    Returns:
        Document metadata with list of relevant excerpts, each containing
        content, position, and relevance score.
    """
    try:
        return await asyncio.to_thread(app.store.get_doc_excerpt, url, query, max_chunks, context_chars)
    except LookupError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(
    annotations={
        "title": "List Sources",
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    tags={"metadata", "sources"},
)
async def list_sources(
    ctx: Context = CurrentContext(),
    app: LLMDocApp = Depends(get_app),
) -> list[SourceInfo]:
    """List all configured documentation sources with their statistics.

    Use this to discover what documentation sources are available for searching.
    Each source has a name that can be used to filter search_docs results.

    Returns:
        List of sources with name, url, doc_count, and last_updated.
    """
    return await asyncio.to_thread(app.store.stats)


@mcp.tool(
    annotations={
        "title": "Refresh Sources",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
    tags={"admin", "refresh"},
)
async def refresh_sources(
    ctx: Context = CurrentContext(),
    app: LLMDocApp = Depends(get_app),
) -> RefreshResult:
    """Manually trigger a refresh of all documentation sources.

    This fetches documentation from all configured llms.txt URLs and updates
    the local index. Use this when you need the latest documentation content.

    Returns:
        Dictionary with refreshed_count, indexed_documents, indexed_chunks, sources, and any errors.
    """
    logger.info("Starting manual refresh...")
    return await do_refresh(app)


@mcp.resource(
    "doc://sources",
    annotations={"audience": ["user", "assistant"]},
)
def get_sources_resource(
    app: LLMDocApp = Depends(get_app),
) -> dict[str, Any]:
    """Provides list of documentation sources as a resource.

    Returns configured sources and refresh interval settings.
    """
    return {
        "sources": [{"name": s.name, "url": s.url} for s in app.config.sources],
        "refresh_interval_hours": app.config.refresh_interval_hours,
    }


def main() -> None:
    """Main entry point for the server."""
    mcp.run()


if __name__ == "__main__":
    main()
