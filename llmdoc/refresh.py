"""Coordinate manual and scheduled updates of the local cache."""

import asyncio
import fcntl
import logging
from datetime import datetime, timedelta

from .app import LLMDocApp
from .models import RefreshResult

logger = logging.getLogger(__name__)


async def _skipped(app: LLMDocApp, reason: str) -> RefreshResult:
    documents, chunks = await asyncio.to_thread(app.store.counts)
    return RefreshResult(
        refreshed_count=0, indexed_documents=documents, indexed_chunks=chunks, sources=[], skipped=True, reason=reason
    )


async def do_refresh(app: LLMDocApp, *, force: bool = True) -> RefreshResult:
    with open(f"{app.store.path}.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return await _skipped(app, "Refresh in progress")

        sources = app.config.sources
        if not force:
            threshold = datetime.now() - timedelta(hours=app.config.refresh_interval_hours)
            stats = await asyncio.to_thread(app.store.stats)
            stale = {(s.name, s.url) for s in stats if s.last_updated is None or s.last_updated < threshold}
            sources = [s for s in sources if (s.name, s.url) in stale]
        if not sources:
            return await _skipped(app, "No sources need a refresh")

        batches = await app.fetcher.fetch_sources(sources)
        writer = asyncio.get_running_loop().run_in_executor(None, app.store.publish, batches)
        # A cancelled request must keep the lock until the worker commits or rolls back.
        cancelled = False
        while not writer.done():
            try:
                await asyncio.shield(writer)
            except asyncio.CancelledError:
                cancelled = True
        result = writer.result()
        if cancelled:
            raise asyncio.CancelledError
        return result


async def periodic_refresh(app: LLMDocApp) -> None:
    interval = app.config.refresh_interval_hours * 3600
    if app.config.skip_startup_refresh:
        await asyncio.sleep(interval)
    while True:
        try:
            result = await do_refresh(app, force=False)
            if result.errors:
                logger.warning("Refresh errors: %s", result.errors)
        except Exception:
            logger.exception("Background refresh failed")
        await asyncio.sleep(interval)
