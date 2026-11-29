"""Recovery from tool failures: retries with backoff, timeouts, circuit breakers, fallbacks and caching."""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, TypeVar

from app.telemetry import record_event

T = TypeVar("T")


class ToolError(Exception):
    """Raised when a tool fails after all retries."""


class NonRetryableError(ToolError):
    """Errors where retrying cannot help (missing config, open circuit, bad input)."""


class CircuitOpenError(NonRetryableError):
    pass


class NotConfiguredError(NonRetryableError):
    pass


# ---------------------------------------------------------------- retry + timeout
async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    name: str,
    attempts: int = 3,
    base_delay: float = 0.4,
    max_delay: float = 4.0,
    timeout: Optional[float] = 15.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """Call `fn` up to `attempts` times with exponential backoff + jitter and a per-attempt timeout."""
    last: Optional[BaseException] = None
    for i in range(1, attempts + 1):
        try:
            coro = fn()
            return await (asyncio.wait_for(coro, timeout) if timeout else coro)
        except retry_on as e:  # type: ignore[misc]
            last = e
            if isinstance(e, NonRetryableError):
                break
            record_event("retry", name, attempt=i, error=f"{type(e).__name__}: {str(e)[:120]}")
            if i < attempts:
                delay = min(max_delay, base_delay * 2 ** (i - 1)) * (0.5 + random.random())
                await asyncio.sleep(delay)
    raise ToolError(f"{name} failed after {attempts} attempts: {type(last).__name__}: {last}") from last


# ---------------------------------------------------------------- circuit breaker
@dataclass
class CircuitBreaker:
    """Stops calling a provider that keeps failing, then lets one trial call through after `reset_after_s`."""
    name: str
    failure_threshold: int = 3
    reset_after_s: float = 60.0
    failures: int = 0
    opened_at: Optional[float] = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if time.monotonic() - self.opened_at >= self.reset_after_s:
            return "half_open"
        return "open"

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        if self.state == "open":
            raise CircuitOpenError(f"circuit '{self.name}' is open")
        try:
            result = await fn()
        except Exception:
            self.failures += 1
            if self.failures >= self.failure_threshold or self.state == "half_open":
                if self.opened_at is None or self.state == "half_open":
                    record_event("circuit", self.name, state="open", failures=self.failures)
                self.opened_at = time.monotonic()
            raise
        if self.failures or self.opened_at:
            record_event("circuit", self.name, state="closed")
        self.failures, self.opened_at = 0, None
        return result

    def reset(self) -> None:
        self.failures, self.opened_at = 0, None


# ---------------------------------------------------------------- fallback chain
@dataclass
class FallbackResult:
    value: Any
    provider: str
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def degraded(self) -> bool:
        return bool(self.errors)


async def with_fallbacks(name: str, providers: list[tuple[str, Callable[[], Awaitable[T]]]]) -> FallbackResult:
    """Try providers in order; return the first success and remember why the others failed."""
    errors: dict[str, str] = {}
    for pname, fn in providers:
        try:
            value = await fn()
            if errors:
                record_event("fallback", name, used=pname, failed=list(errors))
            return FallbackResult(value=value, provider=pname, errors=errors)
        except Exception as e:
            errors[pname] = f"{type(e).__name__}: {str(e)[:160]}"
    raise ToolError(f"all providers failed for {name}: {errors}")


# ---------------------------------------------------------------- cache
class TTLCache:
    """Tiny TTL cache that can also serve stale values when every live provider is down."""

    def __init__(self, ttl_s: float = 900.0, max_items: int = 512):
        self.ttl_s, self.max_items = ttl_s, max_items
        self._d: dict[Any, tuple[float, Any]] = {}

    def get(self, key: Any, allow_stale: bool = False) -> Any:
        hit = self._d.get(key)
        if not hit:
            return None
        ts, val = hit
        if allow_stale or time.monotonic() - ts < self.ttl_s:
            return val
        return None

    def set(self, key: Any, val: Any) -> None:
        if len(self._d) >= self.max_items:
            self._d.pop(next(iter(self._d)))
        self._d[key] = (time.monotonic(), val)

    def clear(self) -> None:
        self._d.clear()
