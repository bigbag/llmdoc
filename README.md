# LLMDoc

[![CI](https://github.com/bigbag/llmdoc/workflows/CI/badge.svg)](https://github.com/bigbag/llmdoc/actions?query=workflow%3ACI)
[![pypi](https://img.shields.io/pypi/v/llmdoc.svg)](https://pypi.python.org/pypi/llmdoc)
[![downloads](https://img.shields.io/pypi/dm/llmdoc.svg)](https://pypistats.org/packages/llmdoc)
[![versions](https://img.shields.io/pypi/pyversions/llmdoc.svg)](https://github.com/bigbag/llmdoc)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/bigbag/llmdoc/blob/main/LICENSE)

MCP server for llms.txt documentation. Search local documentation with SQLite FTS5 while the server updates the cache in the background.

## Features

- **llms.txt support** - Automatically parses and indexes documentation from llms.txt files
- **Full-text search** - SQLite ranks matching passages with BM25
- **Named sources** - Configure sources with names like `fast_mcp:https://...` for easy filtering
- **Source filtering** - Search across all sources or filter by specific source name
- **Persistent storage** - MCP clients on the same machine share one SQLite index
- **Background refresh** - Configurable auto-refresh interval (default: 6 hours)
- **Source attribution** - Every search result includes source name and URL

## Quick Start

1. Add to Claude Code (`~/.claude/claude_code_config.json`):

```json
{
  "mcpServers": {
    "llmdoc": {
      "command": "uvx",
      "args": ["llmdoc"],
      "env": {
        "LLMDOC_SOURCES": "fast_mcp:https://gofastmcp.com/llms.txt"
      }
    }
  }
}
```

2. Restart Claude Code - the server will automatically fetch and index documentation.

3. Ask Claude questions like "How do I create a tool in FastMCP?" and it will search the indexed docs.

## What is llms.txt?

[llms.txt](https://llmstxt.org) is a specification for providing LLM-friendly documentation. Websites add a `/llms.txt` markdown file to their root directory containing curated, concise content optimized for AI consumption. LLMDoc indexes these files and their linked documents to enable semantic search.

Example sources:
- [FastMCP](https://gofastmcp.com/llms.txt)
- [PydanticAI](https://ai.pydantic.dev/llms.txt)
- [Pydantic](https://docs.pydantic.dev/latest/llms.txt)
- [LangGraph](https://langchain-ai.github.io/langgraph/llms.txt)

## Installation

Use Python 3.11.5 or later with SQLite FTS5 on a POSIX system. Put the cache on a local disk, not a network share.

Use SQLite 3.51.3 or later. Releases 3.44.6 and 3.50.7 also include the [WAL-reset fix](https://www.sqlite.org/wal.html#the_wal_reset_bug). Check the SQLite library that the server's Python interpreter uses:

```bash
python -c "import sqlite3; print(sqlite3.sqlite_version)"
```

If your version lacks the fix, update the SQLite library or use a Python build with a fixed version. Restart all clients after the update.

LLMDoc 1.0 uses HTTPX2 and the system trust store for HTTPS. If your documentation server uses a private certificate authority, add it to the system trust store or set `SSL_CERT_FILE` for the server process.

On first use, the server updates the existing SQLite search index for Unicode matching. It keeps the original documents and their character offsets. Stop older clients before you open the cache with the new version.

**Upgrading from DuckDB:** The server builds a new index from your sources. It leaves `~/.llmdoc/index.db` alone. If you set a custom database path, choose a new file. The server does not convert the old file. FTS5 is required. The `enable_fts` option no longer applies.

```bash
# Run directly with uvx (no install needed)
uvx llmdoc

# Or install with uv
uv tool install llmdoc

# Or install with pip
pip install llmdoc

# Or install with pipx
pipx install llmdoc
```

## Configuration

### Source Format

Sources can be specified in two formats:
- **Named**: `name:url` - e.g., `fast_mcp:https://gofastmcp.com/llms.txt`
- **Unnamed**: Just the URL - name is auto-generated from domain

Named sources allow you to filter search results by source name.

### Environment Variables

```bash
# Comma-separated list of sources (named or unnamed)
export LLMDOC_SOURCES="fast_mcp:https://gofastmcp.com/llms.txt,pydantic_ai:https://ai.pydantic.dev/llms.txt"

# Optional: Custom database path (default: ~/.llmdoc/index.sqlite3)
export LLMDOC_DB_PATH="/path/to/index.sqlite3"

# Optional: Refresh interval in hours (default: 6)
export LLMDOC_REFRESH_INTERVAL="6"

# Optional: Max concurrent document fetches (default: 5)
export LLMDOC_MAX_CONCURRENT="5"

# Optional: Skip refresh on startup (default: false)
export LLMDOC_SKIP_STARTUP_REFRESH="true"
```

### Config File

Create `llmdoc.json` in the working directory:

```json
{
  "sources": [
    "fast_mcp:https://gofastmcp.com/llms.txt",
    "pydantic_ai:https://ai.pydantic.dev/llms.txt"
  ],
  "db_path": "~/.llmdoc/index.sqlite3",
  "refresh_interval_hours": 6,
  "max_concurrent_fetches": 5,
  "skip_startup_refresh": false
}
```

Or with explicit name/url objects:

```json
{
  "sources": [
    {"name": "fast_mcp", "url": "https://gofastmcp.com/llms.txt"},
    {"name": "pydantic_ai", "url": "https://ai.pydantic.dev/llms.txt"}
  ]
}
```

## Running the Server

LLMDoc uses stdio transport and is designed to be launched by MCP clients. Configure it in your MCP client (see below), and the client will start the server automatically.

For manual testing:

```bash
# Using uvx
uvx llmdoc

# Or as module
python -m llmdoc
```

## MCP Tools

- `search_docs(query, limit, source)` - Search documentation and return relevant passages with source URLs. Optional `source` parameter filters by source name (e.g., `fast_mcp`)
- `get_doc(url, offset, limit)` - Read a page of text. `offset` counts characters from zero. `limit` defaults to 50000 characters and cannot exceed 100000. `has_more` and `total_length` indicate how much text remains.
- `get_doc_excerpt(url, query, max_chunks, context_chars)` - Get relevant excerpts from a large document matching a query
- `list_sources()` - List all configured documentation sources with statistics
- `refresh_sources()` - Manually trigger a refresh of all documentation

## MCP Resources

- `doc://sources` - Returns JSON with configured sources list and refresh interval

## Adding to MCP Clients

### Claude Code

Add to `~/.claude/claude_code_config.json`:

```json
{
  "mcpServers": {
    "llmdoc": {
      "command": "uvx",
      "args": ["llmdoc"],
      "env": {
        "LLMDOC_SOURCES": "fast_mcp:https://gofastmcp.com/llms.txt,pydantic_ai:https://ai.pydantic.dev/llms.txt"
      }
    }
  }
}
```

### Standard MCP Configuration

Add to your MCP client's configuration file:

```json
{
  "mcpServers": {
    "llmdoc": {
      "command": "uvx",
      "args": ["llmdoc"],
      "env": {
        "LLMDOC_SOURCES": "fast_mcp:https://gofastmcp.com/llms.txt"
      }
    }
  }
}
```

## Example Usage

Once configured, the LLM can use these tools:

```
User: How do I create a tool in FastMCP?

LLM: [calls search_docs("create tool FastMCP")]

Result:
[
  {
    "title": "Tools",
    "snippet": "Creating a tool is as simple as decorating a Python function with @mcp.tool...",
    "url": "https://gofastmcp.com/servers/tools.md",
    "source": "fast_mcp",
    "source_url": "https://gofastmcp.com/llms.txt",
    "score": 12.5
  }
]
```

### Filtering by Source

You can filter results to a specific documentation source:

```
User: How do I create an agent in PydanticAI?

LLM: [calls search_docs("create agent", source="pydantic_ai")]

Result:
[
  {
    "title": "Agents",
    "snippet": "Agents are the primary interface for interacting with LLMs in PydanticAI...",
    "url": "https://ai.pydantic.dev/agents.md",
    "source": "pydantic_ai",
    "source_url": "https://ai.pydantic.dev/llms.txt",
    "score": 10.2
  }
]
```

### Getting Full Document Content

Use `get_doc` to retrieve document content (supports pagination for large documents):

```
LLM: [calls get_doc("https://ai.pydantic.dev/agents.md")]

Result:
{
  "title": "Agents",
  "content": "# Agents\n\nAgents are the primary interface for interacting with LLMs in PydanticAI...",
  "url": "https://ai.pydantic.dev/agents.md",
  "source": "pydantic_ai",
  "source_url": "https://ai.pydantic.dev/llms.txt",
  "offset": 0,
  "length": 5432,
  "total_length": 5432,
  "has_more": false
}
```

## Search and updates

The server follows nested `llms.txt` and `/_llms/*.txt` lists up to 10 levels deep. Other HTTP and HTTPS URLs, including ordinary `.txt` files, are documents. The server ignores link fragments and non-web links. It downloads each distinct link once per source. A malformed link does not block other downloads. One connection pool serves the refresh. The request limit applies across all sources. The server converts HTML to Markdown.

SQLite FTS5 indexes passages of up to 500 characters. Long paragraphs can have up to 100 characters of overlap. Search and excerpt queries accept plain text, not FTS expressions. They ignore common English words such as `how`, `to`, and `a`. A query with only these words has no matches. Search matches any remaining word and uses English Porter stemming. It treats `cafe` and `café` as the same word. Results include the best matching passage per URL. Higher BM25 scores indicate better matches. Source filters apply before the result limit.

Clients that share a database see only their configured sources. The source name and source URL identify a source. If several sources list the same document URL, URL-only reads use the first configured match.

Startup and scheduled refreshes check for missing or expired sources. The server records refresh times in UTC. `refresh_sources` requests all configured sources. Only one process fetches updates at a time. A competing manual refresh returns `skipped` with a reason. A competing automatic refresh checks again after 60 seconds.

Readers can search while an update runs. Each call sees a consistent version. After the update commits, the next call in each client sees the new data. A write error rolls back the update.

An unavailable or empty list does not erase cached pages. If a download fails, the server saves successful downloads but keeps older pages and the last complete refresh time. Only a complete refresh removes pages absent from the list. Unchanged text keeps its index entries.

## License

[MITNC-1.0](LICENSE). The [original MIT notice](LICENSE-MIT) applies to upstream material.
