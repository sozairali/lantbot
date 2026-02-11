"""Tests for the parallel LLM processing utility."""

import asyncio
import time

import pytest

from lantbot.utils.parallel_llm import (
    BatchResult,
    LLMResult,
    RateLimitConfig,
    TokenUsage,
    _SlidingWindowRateLimiter,
    _is_retryable,
    run_parallel,
    run_parallel_sync,
)


# =============================================================================
# TokenUsage tests
# =============================================================================


class TestTokenUsage:
    def test_total_tokens(self):
        usage = TokenUsage(prompt_tokens=100, completion_tokens=50)
        assert usage.total_tokens == 150

    def test_defaults(self):
        usage = TokenUsage()
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0


# =============================================================================
# LLMResult tests
# =============================================================================


class TestLLMResult:
    def test_succeeded(self):
        result = LLMResult(index=0, value="hello")
        assert result.succeeded is True

    def test_failed(self):
        result = LLMResult(index=0, error=ValueError("bad"))
        assert result.succeeded is False

    def test_default_usage(self):
        result = LLMResult(index=0, value="x")
        assert result.usage.total_tokens == 0


# =============================================================================
# _is_retryable tests
# =============================================================================


class TestIsRetryable:
    def test_rate_limit_429(self):
        err = Exception("rate limit exceeded")
        assert _is_retryable(err) is True

    def test_server_error_in_message(self):
        err = Exception("server error 503")
        assert _is_retryable(err) is True

    def test_status_code_429(self):
        err = Exception("too many requests")
        err.status_code = 429  # type: ignore[attr-defined]
        assert _is_retryable(err) is True

    def test_status_code_500(self):
        err = Exception("internal server error")
        err.status_code = 500  # type: ignore[attr-defined]
        assert _is_retryable(err) is True

    def test_status_code_400_not_retryable(self):
        err = Exception("bad request")
        err.status_code = 400  # type: ignore[attr-defined]
        assert _is_retryable(err) is False

    def test_connection_error(self):
        class ConnectionError(Exception):
            pass

        assert _is_retryable(ConnectionError("failed")) is True

    def test_timeout_error(self):
        class ReadTimeout(Exception):
            pass

        assert _is_retryable(ReadTimeout("timed out")) is True

    def test_value_error_not_retryable(self):
        assert _is_retryable(ValueError("bad input")) is False

    def test_key_error_not_retryable(self):
        assert _is_retryable(KeyError("missing")) is False


# =============================================================================
# _SlidingWindowRateLimiter tests
# =============================================================================


class TestSlidingWindowRateLimiter:
    @pytest.mark.asyncio
    async def test_allows_requests_under_limit(self):
        config = RateLimitConfig(rpm=10, tpm=10000, max_concurrency=5)
        limiter = _SlidingWindowRateLimiter(config)

        # Should not block for first few requests
        for _ in range(5):
            await limiter.wait_for_capacity()

    @pytest.mark.asyncio
    async def test_rpm_blocking(self):
        """When RPM is exhausted, wait_for_capacity should block."""
        config = RateLimitConfig(rpm=2, tpm=100000, max_concurrency=10)
        limiter = _SlidingWindowRateLimiter(config)

        # Use up the RPM
        await limiter.wait_for_capacity()
        await limiter.wait_for_capacity()

        # Third request should block (we test by timing out)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(limiter.wait_for_capacity(), timeout=0.3)

    @pytest.mark.asyncio
    async def test_tpm_blocking(self):
        """When TPM headroom is reached, wait_for_capacity should block."""
        config = RateLimitConfig(
            rpm=1000, tpm=100, max_concurrency=10, tpm_headroom=0.85
        )
        limiter = _SlidingWindowRateLimiter(config)

        # Record tokens that exceed headroom (85 of 100 = 85%)
        await limiter.wait_for_capacity()
        await limiter.record_usage(TokenUsage(prompt_tokens=80, completion_tokens=0))

        # Next request with estimated tokens should block
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                limiter.wait_for_capacity(estimated_tokens=10), timeout=0.3
            )

    @pytest.mark.asyncio
    async def test_record_usage(self):
        config = RateLimitConfig(rpm=100, tpm=10000, max_concurrency=10)
        limiter = _SlidingWindowRateLimiter(config)

        await limiter.record_usage(TokenUsage(prompt_tokens=50, completion_tokens=30))

        # Verify the usage was recorded
        assert len(limiter._token_entries) == 1
        assert limiter._token_entries[0][1] == 80

    @pytest.mark.asyncio
    async def test_old_entries_evicted(self):
        config = RateLimitConfig(rpm=100, tpm=10000, max_concurrency=10)
        limiter = _SlidingWindowRateLimiter(config)

        # Manually insert an old entry (>60s ago)
        old_time = time.monotonic() - 61
        limiter._request_timestamps.append(old_time)
        limiter._token_entries.append((old_time, 5000))

        # Eviction happens during wait_for_capacity
        await limiter.wait_for_capacity()

        # Old token entry should be gone (only the new request timestamp remains)
        assert len(limiter._token_entries) == 0
        # The old request timestamp should be evicted, leaving only the new one
        assert len(limiter._request_timestamps) == 1


# =============================================================================
# run_parallel tests
# =============================================================================


class TestRunParallel:
    @pytest.mark.asyncio
    async def test_empty_input(self):
        async def fn(x):
            return x, TokenUsage()

        result = await run_parallel([], fn)
        assert isinstance(result, BatchResult)
        assert result.results == []
        assert result.succeeded == 0
        assert result.failed == 0

    @pytest.mark.asyncio
    async def test_preserves_order(self):
        """Results should be in the same order as input items."""

        async def fn(x):
            # Add variable delays to test ordering
            await asyncio.sleep(0.01 * (5 - x))
            return x * 10, TokenUsage(prompt_tokens=x, completion_tokens=x)

        config = RateLimitConfig(rpm=1000, tpm=100000, max_concurrency=5)
        result = await run_parallel([1, 2, 3, 4, 5], fn, config=config)

        assert [r.value for r in result.results] == [10, 20, 30, 40, 50]
        assert [r.index for r in result.results] == [0, 1, 2, 3, 4]

    @pytest.mark.asyncio
    async def test_error_isolation(self):
        """One item failing should not affect others."""

        async def fn(x):
            if x == 3:
                raise ValueError("item 3 failed")
            return x, TokenUsage(prompt_tokens=10, completion_tokens=10)

        config = RateLimitConfig(
            rpm=1000, tpm=100000, max_concurrency=5, max_retries=0
        )
        result = await run_parallel([1, 2, 3, 4, 5], fn, config=config)

        assert result.succeeded == 4
        assert result.failed == 1
        assert result.results[2].error is not None
        assert result.results[0].value == 1
        assert result.results[4].value == 5

    @pytest.mark.asyncio
    async def test_token_aggregation(self):
        async def fn(x):
            return x, TokenUsage(prompt_tokens=100, completion_tokens=50)

        config = RateLimitConfig(rpm=1000, tpm=100000, max_concurrency=5)
        result = await run_parallel([1, 2, 3], fn, config=config)

        assert result.total_prompt_tokens == 300
        assert result.total_completion_tokens == 150
        assert result.total_tokens == 450

    @pytest.mark.asyncio
    async def test_callback_invoked(self):
        """on_result callback should fire for each item."""
        callback_results = []

        async def fn(x):
            return x, TokenUsage()

        def on_result(result: LLMResult):
            callback_results.append(result.index)

        config = RateLimitConfig(rpm=1000, tpm=100000, max_concurrency=5)
        await run_parallel([1, 2, 3], fn, config=config, on_result=on_result)

        assert sorted(callback_results) == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_retries_on_retryable_error(self):
        """Retryable errors should be retried up to max_retries."""
        attempt_count = [0]

        async def fn(x):
            attempt_count[0] += 1
            if attempt_count[0] <= 2:
                err = Exception("rate limit exceeded")
                raise err
            return x, TokenUsage()

        config = RateLimitConfig(
            rpm=1000,
            tpm=100000,
            max_concurrency=5,
            max_retries=3,
            initial_backoff=0.01,  # Fast backoff for tests
        )
        result = await run_parallel([1], fn, config=config)

        assert result.succeeded == 1
        assert result.results[0].retries == 2  # Failed twice, succeeded on third

    @pytest.mark.asyncio
    async def test_no_retry_on_non_retryable(self):
        """Non-retryable errors should fail immediately."""
        attempt_count = [0]

        async def fn(x):
            attempt_count[0] += 1
            raise ValueError("bad input")

        config = RateLimitConfig(
            rpm=1000,
            tpm=100000,
            max_concurrency=5,
            max_retries=3,
            initial_backoff=0.01,
        )
        result = await run_parallel([1], fn, config=config)

        assert result.failed == 1
        assert attempt_count[0] == 1  # Only tried once

    @pytest.mark.asyncio
    async def test_exhausted_retries(self):
        """After max_retries, item should be marked failed."""

        async def fn(x):
            raise Exception("rate limit exceeded")

        config = RateLimitConfig(
            rpm=1000,
            tpm=100000,
            max_concurrency=5,
            max_retries=2,
            initial_backoff=0.01,
        )
        result = await run_parallel([1], fn, config=config)

        assert result.failed == 1
        assert result.results[0].retries == 3  # 1 initial + 2 retries

    @pytest.mark.asyncio
    async def test_estimated_tokens_fn(self):
        """estimated_tokens_fn should be called for pre-flight gating."""
        estimates = []

        async def fn(x):
            return x, TokenUsage(prompt_tokens=10, completion_tokens=10)

        def estimate(x):
            estimates.append(x)
            return x * 100

        config = RateLimitConfig(rpm=1000, tpm=100000, max_concurrency=5)
        await run_parallel([1, 2, 3], fn, config=config, estimated_tokens_fn=estimate)

        assert sorted(estimates) == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_elapsed_seconds_populated(self):
        async def fn(x):
            await asyncio.sleep(0.05)
            return x, TokenUsage()

        config = RateLimitConfig(rpm=1000, tpm=100000, max_concurrency=5)
        result = await run_parallel([1], fn, config=config)

        assert result.elapsed_seconds > 0


# =============================================================================
# run_parallel_sync tests
# =============================================================================


class TestRunParallelSync:
    def test_sync_wrapper_works(self):
        """run_parallel_sync should work from synchronous code."""

        async def fn(x):
            return x * 2, TokenUsage(prompt_tokens=5, completion_tokens=5)

        config = RateLimitConfig(rpm=1000, tpm=100000, max_concurrency=5)
        result = run_parallel_sync([1, 2, 3], fn, config=config)

        assert isinstance(result, BatchResult)
        assert result.succeeded == 3
        assert [r.value for r in result.results] == [2, 4, 6]
        assert result.total_tokens == 30

    def test_sync_empty_input(self):
        async def fn(x):
            return x, TokenUsage()

        result = run_parallel_sync([], fn)
        assert result.results == []

    def test_sync_with_errors(self):
        async def fn(x):
            if x == 2:
                raise ValueError("bad")
            return x, TokenUsage()

        config = RateLimitConfig(
            rpm=1000, tpm=100000, max_concurrency=5, max_retries=0
        )
        result = run_parallel_sync([1, 2, 3], fn, config=config)

        assert result.succeeded == 2
        assert result.failed == 1
