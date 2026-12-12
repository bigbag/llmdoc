"""Application state for one MCP server."""

from dataclasses import dataclass

from .config import Config, load_config
from .fetcher import DocumentFetcher
from .store import DocumentStore


@dataclass
class LLMDocApp:
    config: Config
    store: DocumentStore
    fetcher: DocumentFetcher

    @classmethod
    def create(cls, config: Config | None = None) -> "LLMDocApp":
        config = config or load_config()
        return cls(config, DocumentStore(config), DocumentFetcher(max_concurrent=config.max_concurrent_fetches))
