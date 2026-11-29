import asyncio

import pytest

from app.resilience import (CircuitBreaker, CircuitOpenError, NotConfiguredError, TTLCache, ToolError,
                            retry_async, with_fallbacks)
from app.telemetry import current_trace


async def test_retry_succeeds_after_transient_failures():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("temporary")
        return "ok"

    assert await retry_async(flaky, name="flaky", attempts=3, base_delay=0.01) == "ok"
    assert calls["n"] == 3
    assert sum(1 for e in current_trace() if e["kind"] == "retry") == 2


async def test_retry_gives_up_with_tool_error():
    async def broken():
        raise ConnectionError("down")

    with pytest.raises(ToolError):
        await retry_async(broken, name="broken", attempts=2, base_delay=0.01)


async def test_non_retryable_error_is_not_retried():
    calls = {"n": 0}

    async def not_configured():
        calls["n"] += 1
        raise NotConfiguredError("no key")

    with pytest.raises(ToolError):
        await retry_async(not_configured, name="nc", attempts=5, base_delay=0.01)
    assert calls["n"] == 1


async def test_timeout_is_enforced():
    async def slow():
        await asyncio.sleep(1)

    with pytest.raises(ToolError):
        await retry_async(slow, name="slow", attempts=1, timeout=0.05)


async def test_circuit_breaker_opens_and_half_opens():
    cb = CircuitBreaker("svc", failure_threshold=2, reset_after_s=0.05)

    async def fail():
        raise RuntimeError("x")

    async def ok():
        return 1

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await cb.call(fail)
    assert cb.state == "open"
    with pytest.raises(CircuitOpenError):
        await cb.call(ok)
    await asyncio.sleep(0.06)
    assert cb.state == "half_open"
    assert await cb.call(ok) == 1
    assert cb.state == "closed"


async def test_fallback_chain_uses_next_provider():
    async def a():
        raise RuntimeError("a down")

    async def b():
        return "from-b"

    res = await with_fallbacks("test", [("a", a), ("b", b)])
    assert res.value == "from-b" and res.provider == "b" and "a" in res.errors and res.degraded


async def test_fallback_chain_all_fail():
    async def a():
        raise RuntimeError("a")

    with pytest.raises(ToolError):
        await with_fallbacks("test", [("a", a)])


def test_ttl_cache_serves_stale_on_request():
    c = TTLCache(ttl_s=0.0)
    c.set("k", 1)
    assert c.get("k") is None
    assert c.get("k", allow_stale=True) == 1
