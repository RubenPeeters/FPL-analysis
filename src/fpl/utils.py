"""Shared utilities: rate limiting, retry logic."""

from __future__ import annotations

import logging
import time
from functools import wraps

import requests

logger = logging.getLogger(__name__)


def retry_request(
    url: str,
    session: requests.Session | None = None,
    max_retries: int = 3,
    backoff_factor: int = 2,
    **kwargs,
) -> requests.Response:
    """GET a URL with retries and exponential backoff.

    Raises requests.HTTPError after all retries are exhausted.
    """
    requester = session or requests
    last_exc = None

    for attempt in range(max_retries):
        try:
            resp = requester.get(url, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                wait = backoff_factor ** attempt
                logger.warning(
                    "Request to %s failed (attempt %d/%d): %s. Retrying in %ds...",
                    url, attempt + 1, max_retries, exc, wait,
                )
                time.sleep(wait)
            else:
                logger.error(
                    "Request to %s failed after %d attempts: %s",
                    url, max_retries, exc,
                )
    raise last_exc


class RateLimiter:
    """Simple rate limiter that enforces a minimum delay between calls."""

    def __init__(self, min_interval: float = 0.5):
        self.min_interval = min_interval
        self._last_call = 0.0

    def wait(self):
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.time()
