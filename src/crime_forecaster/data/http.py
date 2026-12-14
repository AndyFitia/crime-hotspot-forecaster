from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES: int = 4
DEFAULT_BASE_RETRY_DELAY_SECONDS: float = 1.0
DEFAULT_MAX_RETRY_DELAY_SECONDS: float = 60.0
DEFAULT_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def parse_retry_after(response: httpx.Response, max_delay: float) -> float | None:
    raw_value = response.headers.get("Retry-After")
    if raw_value is None:
        return None
    try:
        seconds = float(raw_value.strip())
    except ValueError:
        return None
    return min(max(0.0, seconds), max_delay)


def get_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, str] | None = None,
    *,
    source_label: str = "external",
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_RETRY_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
    retryable_status_codes: frozenset[int] = DEFAULT_RETRYABLE_STATUS_CODES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt >= max_retries:
                raise
            delay = min(base_delay * (2**attempt) + random.uniform(0.0, 0.5), max_delay)
            logger.warning(
                "[%s] Transient HTTP error (%s). Retry %d/%d in %.2fs.",
                source_label,
                exc,
                attempt + 1,
                max_retries,
                delay,
            )
            sleep_fn(delay)
            continue

        if response.status_code in retryable_status_codes:
            if attempt >= max_retries:
                response.raise_for_status()
            retry_after = parse_retry_after(response, max_delay)
            delay = (
                retry_after
                if retry_after is not None
                else min(base_delay * (2**attempt) + random.uniform(0.0, 0.5), max_delay)
            )
            logger.warning(
                "[%s] Received HTTP %d. Retry %d/%d in %.2fs.",
                source_label,
                response.status_code,
                attempt + 1,
                max_retries,
                delay,
            )
            sleep_fn(delay)
            continue

        response.raise_for_status()
        return response
    raise RuntimeError("Exhausted HTTP retries unexpectedly.")
