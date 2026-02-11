"""
Parallel LLM API call utility with token-based rate limiting.

Provides run_parallel_sync() for running many LLM calls concurrently
with sliding-window TPM/RPM rate limiting and automatic retries.
"""

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import (
    Awaitable,
    Callable,
    Generic,
    List,
    Optional,
    TypeVar,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


# =============================================================================
# Data classes
# =============================================================================


@dataclass
class RateLimitConfig:
    """Configuration for rate limiting and retries."""

    rpm: int = 500  # Requests per minute
    tpm: int = 200_000  # Tokens per minute
    max_concurrency: int = 10  # Max simultaneous requests
    max_retries: int = 3  # Per-item retry count
    initial_backoff: float = 1.0  # Seconds before first retry
    max_backoff: float = 60.0  # Maximum backoff in seconds
    tpm_headroom: float = 0.85  # Launch new requests only when below this % of TPM


@dataclass
class TokenUsage:
    """Token counts from a single API call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResult(Generic[R]):
    """Result of processing a single item."""

    index: int
    value: Optional[R] = None
    error: Optional[Exception] = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    retries: int = 0

    @property
    def succeeded(self) -> bool:
        return self.error is None


@dataclass
class BatchResult(Generic[R]):
    """Aggregated results from a parallel batch."""

    results: List[LLMResult[R]]
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    succeeded: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens


# =============================================================================
# Sliding window rate limiter
# =============================================================================


class _SlidingWindowRateLimiter:
    """
    Tracks RPM and TPM over a trailing 60-second window.

    Uses deques of (timestamp, count) entries. Old entries are evicted
    when they fall outside the window.
    """

    def __init__(self, config: RateLimitConfig):
        self._config = config
        self._request_timestamps: deque = deque()  # (timestamp,)
        self._token_entries: deque = deque()  # (timestamp, token_count)
        self._lock = asyncio.Lock()

    def _evict_old(self, now: float) -> None:
        """Remove entries older than 60 seconds."""
        cutoff = now - 60.0
        while self._request_timestamps and self._request_timestamps[0] < cutoff:
            self._request_timestamps.popleft()
        while self._token_entries and self._token_entries[0][0] < cutoff:
            self._token_entries.popleft()

    def _current_rpm(self) -> int:
        return len(self._request_timestamps)

    def _current_tpm(self) -> int:
        return sum(tokens for _, tokens in self._token_entries)

    async def wait_for_capacity(self, estimated_tokens: int = 0) -> None:
        """Block until there is capacity for a new request."""
        while True:
            async with self._lock:
                now = time.monotonic()
                self._evict_old(now)

                rpm_ok = self._current_rpm() < self._config.rpm
                tpm_ok = (
                    self._current_tpm() + estimated_tokens
                    < self._config.tpm * self._config.tpm_headroom
                )

                if rpm_ok and tpm_ok:
                    # Reserve the request slot
                    self._request_timestamps.append(now)
                    return

            # Back off briefly before re-checking
            await asyncio.sleep(0.1)

    async def record_usage(self, usage: TokenUsage) -> None:
        """Record actual token usage after an API call completes."""
        async with self._lock:
            now = time.monotonic()
            self._token_entries.append((now, usage.total_tokens))


# =============================================================================
# Retry helpers
# =============================================================================


def _is_retryable(error: Exception) -> bool:
    """Classify whether an error should be retried."""
    error_str = str(error).lower()

    # openai / httpx status-code errors
    if hasattr(error, "status_code"):
        code = error.status_code
        if code == 429:  # Rate limited
            return True
        if code >= 500:  # Server errors
            return True
        return False

    # Connection / timeout errors
    retryable_names = (
        "connectionerror",
        "timeout",
        "remotedisconnected",
        "connecttimeout",
        "readtimeout",
    )
    error_type = type(error).__name__.lower()
    if any(name in error_type for name in retryable_names):
        return True

    # Check error message for common retryable indicators
    if "rate limit" in error_str or "429" in error_str:
        return True
    if "server error" in error_str or "502" in error_str or "503" in error_str:
        return True

    return False


# =============================================================================
# Core processing
# =============================================================================


async def _process_item(
    index: int,
    item: T,
    async_fn: Callable[[T], Awaitable[tuple]],
    semaphore: asyncio.Semaphore,
    rate_limiter: _SlidingWindowRateLimiter,
    config: RateLimitConfig,
    estimated_tokens_fn: Optional[Callable[[T], int]],
    on_result: Optional[Callable],
) -> LLMResult:
    """Process a single item with rate limiting, semaphore, and retries."""
    estimated = estimated_tokens_fn(item) if estimated_tokens_fn else 0
    retries = 0

    for attempt in range(config.max_retries + 1):
        async with semaphore:
            await rate_limiter.wait_for_capacity(estimated)

            try:
                value, usage = await async_fn(item)
                await rate_limiter.record_usage(usage)

                result = LLMResult(
                    index=index, value=value, usage=usage, retries=retries
                )
                if on_result:
                    on_result(result)
                return result

            except Exception as e:
                retries = attempt + 1

                if attempt < config.max_retries and _is_retryable(e):
                    backoff = min(
                        config.initial_backoff * (2**attempt),
                        config.max_backoff,
                    )
                    logger.warning(
                        f"Item {index}: retryable error (attempt {attempt + 1}/"
                        f"{config.max_retries + 1}), retrying in {backoff:.1f}s: {e}"
                    )
                    await asyncio.sleep(backoff)
                    continue

                # Non-retryable or exhausted retries
                logger.error(f"Item {index}: failed after {retries} attempt(s): {e}")
                result = LLMResult(
                    index=index, error=e, retries=retries
                )
                if on_result:
                    on_result(result)
                return result

    # Should not reach here, but satisfy type checker
    return LLMResult(index=index, error=RuntimeError("Unexpected retry exhaustion"))


async def run_parallel(
    items: List[T],
    async_fn: Callable[[T], Awaitable[tuple]],
    config: Optional[RateLimitConfig] = None,
    estimated_tokens_fn: Optional[Callable[[T], int]] = None,
    on_result: Optional[Callable] = None,
) -> BatchResult:
    """
    Run async_fn over items in parallel with rate limiting.

    Args:
        items: List of inputs to process.
        async_fn: Async callable taking one item, returning (result, TokenUsage).
        config: Rate limit configuration. Uses defaults if None.
        estimated_tokens_fn: Optional function estimating tokens for an item
            (used for pre-flight gating).
        on_result: Optional callback invoked as each item completes.

    Returns:
        BatchResult with ordered results and aggregate statistics.
    """
    if not items:
        return BatchResult(results=[])

    cfg = config or RateLimitConfig()
    semaphore = asyncio.Semaphore(cfg.max_concurrency)
    rate_limiter = _SlidingWindowRateLimiter(cfg)

    start = time.monotonic()

    tasks = [
        _process_item(
            index=i,
            item=item,
            async_fn=async_fn,
            semaphore=semaphore,
            rate_limiter=rate_limiter,
            config=cfg,
            estimated_tokens_fn=estimated_tokens_fn,
            on_result=on_result,
        )
        for i, item in enumerate(items)
    ]

    results: List[LLMResult] = await asyncio.gather(*tasks)

    # Sort by original index to preserve input order
    results.sort(key=lambda r: r.index)

    elapsed = time.monotonic() - start

    batch = BatchResult(
        results=results,
        total_prompt_tokens=sum(r.usage.prompt_tokens for r in results),
        total_completion_tokens=sum(r.usage.completion_tokens for r in results),
        succeeded=sum(1 for r in results if r.succeeded),
        failed=sum(1 for r in results if not r.succeeded),
        elapsed_seconds=round(elapsed, 2),
    )

    logger.info(
        f"Batch complete: {batch.succeeded}/{len(results)} succeeded, "
        f"{batch.total_tokens} tokens, {batch.elapsed_seconds}s"
    )

    return batch


def run_parallel_sync(
    items: List[T],
    async_fn: Callable[[T], Awaitable[tuple]],
    config: Optional[RateLimitConfig] = None,
    estimated_tokens_fn: Optional[Callable[[T], int]] = None,
    on_result: Optional[Callable] = None,
) -> BatchResult:
    """
    Synchronous wrapper around run_parallel().

    Use this from synchronous code to run parallel LLM calls.
    """
    return asyncio.run(
        run_parallel(
            items=items,
            async_fn=async_fn,
            config=config,
            estimated_tokens_fn=estimated_tokens_fn,
            on_result=on_result,
        )
    )
