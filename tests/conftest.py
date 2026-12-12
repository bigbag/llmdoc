"""Shared test fixtures for LLMDoc tests."""

from functools import partial
from pathlib import Path

import httpx2
import pytest

from llmdoc.config import Config, Source
from llmdoc.fetcher import DocumentFetcher


@pytest.fixture
def temp_db_path(tmp_path: Path) -> str:
    """Provide a temporary database path."""
    return str(tmp_path / "test.db")


@pytest.fixture
def sample_source() -> Source:
    """Provide a sample source."""
    return Source(name="test_source", url="https://example.com/llms.txt")


@pytest.fixture
def sample_sources() -> list[Source]:
    """Provide sample sources."""
    return [
        Source(name="source_a", url="https://a.example.com/llms.txt"),
        Source(name="source_b", url="https://b.example.com/llms.txt"),
    ]


@pytest.fixture
def sample_config(temp_db_path: str, sample_sources: list[Source]) -> Config:
    """Provide a sample configuration."""
    return Config(
        sources=sample_sources,
        db_path=temp_db_path,
        refresh_interval_hours=1,
        max_concurrent_fetches=2,
    )


@pytest.fixture
def http_transport(monkeypatch):
    def install(handler):
        client = partial(httpx2.AsyncClient, transport=httpx2.MockTransport(handler))
        monkeypatch.setattr(httpx2, "AsyncClient", client)

    return install


@pytest.fixture
def document_fetcher() -> DocumentFetcher:
    """Provide a document fetcher."""
    return DocumentFetcher(timeout=10.0, max_concurrent=2)


@pytest.fixture
def sample_llms_txt() -> str:
    """Provide sample llms.txt content."""
    return """# Example Project

> A sample project for testing.

## Documentation

- [Getting Started](getting-started.md): How to get started
- [API Reference](api/reference.md): Full API documentation
- [Examples](examples/index.md)
"""


@pytest.fixture
def sample_markdown() -> str:
    """Provide sample markdown content."""
    return """# Getting Started

Welcome to the getting started guide.

## Installation

Install using pip:

```bash
pip install example
```

## Usage

Here's how to use it:

```python
import example
example.run()
```
"""
