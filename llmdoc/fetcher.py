"""Download documentation from direct URLs and llms.txt lists."""

import asyncio
import re
from dataclasses import dataclass, field
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from markdownify import markdownify

from .config import Source

MAX_INDEX_DEPTH = 10


@dataclass
class DocLink:
    title: str
    url: str
    description: str | None = None


@dataclass
class FetchedDocument:
    url: str
    title: str | None
    content: str


@dataclass
class SourceBatch:
    source: Source
    documents: list[FetchedDocument] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class DocumentFetcher:
    def __init__(self, timeout: float = 30.0, max_concurrent: int = 5) -> None:
        self.timeout = timeout
        self.max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)

    def parse_llms_txt(self, content: str, base_url: str) -> list[DocLink]:
        base_url = urldefrag(base_url).url
        links: dict[str, DocLink] = {}
        for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)(?:[ \t]*:[ \t]*(.+))?", content):
            title, href, description = match.groups()
            url = urldefrag(urljoin(base_url, href.strip())).url
            if url != base_url and url not in links:
                links[url] = DocLink(title.strip(), url, description.strip() if description else None)
        return list(links.values())

    def _is_markdown_url(self, url: str) -> bool:
        return urlparse(url).path.lower().endswith((".md", ".markdown"))

    def _is_text_url(self, url: str) -> bool:
        return urlparse(url).path.lower().endswith(".txt")

    def is_llms_txt_url(self, url: str) -> bool:
        path = urlparse(url).path.lower()
        return path.endswith("/llms.txt") or ("/_llms/" in path and path.endswith(".txt"))

    def _is_html(self, content: str) -> bool:
        return bool(re.search(r"<(!DOCTYPE|html|head|body)", content, re.IGNORECASE))

    def _extract_title_from_markdown(self, content: str) -> str | None:
        match = re.search(r"^#\s+(.+?)$", content, re.MULTILINE)
        return match.group(1).strip() if match else None

    def _convert_html_to_markdown(self, html: str) -> str:
        return markdownify(html, heading_style="ATX", strip=["script", "style"])

    async def _get(self, client: httpx.AsyncClient, url: str) -> httpx.Response:
        if urlparse(url).scheme not in ("http", "https"):
            raise ValueError("Expected an HTTP or HTTPS URL")
        async with self._semaphore:
            response = await client.get(url)
            return response.raise_for_status()

    async def _fetch(self, client: httpx.AsyncClient, link: DocLink) -> FetchedDocument | list[DocLink]:
        response = await self._get(client, link.url)
        text = response.text
        if self.is_llms_txt_url(link.url):
            links = self.parse_llms_txt(text, str(response.url))
            if not links:
                raise ValueError("No document links in llms.txt")
            return links
        content_type = response.headers.get("content-type", "")
        plain = self._is_markdown_url(link.url) or self._is_text_url(link.url) or "text/markdown" in content_type
        if not plain and ("text/html" in content_type or self._is_html(text)):
            text = await asyncio.to_thread(self._convert_html_to_markdown, text)
        if not text.strip():
            raise ValueError("Empty document")
        return FetchedDocument(link.url, self._extract_title_from_markdown(text) or link.title or None, text)

    async def _source(self, client: httpx.AsyncClient, source: Source) -> SourceBatch:
        batch = SourceBatch(source)
        links = [DocLink("", source.url)]
        seen = {source.url.partition("#")[0]}
        for _ in range(MAX_INDEX_DEPTH + 1):
            results = await asyncio.gather(*(self._fetch(client, link) for link in links), return_exceptions=True)
            pending = []
            for link, result in zip(links, results, strict=True):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                if isinstance(result, BaseException):
                    batch.errors.append(f"Failed to fetch {link.url}: {result}")
                elif isinstance(result, FetchedDocument):
                    batch.documents.append(result)
                else:
                    for child in result:
                        if child.url not in seen:
                            seen.add(child.url)
                            pending.append(child)
            if not pending:
                break
            links = pending
        else:
            batch.errors.append(f"Too many nested indexes in {source.url}")
        if not batch.documents and not batch.errors:
            batch.errors.append(f"No document links in {source.url}")
        return batch

    async def fetch_sources(self, sources: list[Source]) -> list[SourceBatch]:
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
            return list(await asyncio.gather(*(self._source(client, source) for source in sources)))
