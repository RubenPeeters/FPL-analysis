"""Tests for the FPL scraper utilities."""

import time

from fpl.utils import RateLimiter, retry_request
from fpl.solver import compute_selling_price


def test_rate_limiter_enforces_delay():
    limiter = RateLimiter(min_interval=0.1)

    start = time.time()
    limiter.wait()
    limiter.wait()
    elapsed = time.time() - start

    # Second call should wait ~0.1s
    assert elapsed >= 0.09


def test_rate_limiter_no_delay_first_call():
    limiter = RateLimiter(min_interval=1.0)

    start = time.time()
    limiter.wait()
    elapsed = time.time() - start

    # First call should not wait (or minimal)
    assert elapsed < 0.1
