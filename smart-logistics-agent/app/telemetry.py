"""Telemetry: structured JSON logs, OpenTelemetry spans, in-process metrics and a per-request trace.

- Every agent node and tool call is wrapped in `span(...)`.
- Spans are exported via OTLP if OTEL_EXPORTER_OTLP_ENDPOINT is set (Jaeger, Grafana Tempo, Langfuse...).
- Independently, each span is appended as one JSON line to logs/telemetry.jsonl and to the
  current request's trace (returned by the API so the UI can show "what each agent did").
"""
from __future__ import annotations

import contextvars
import json
import logging
import statistics
import threading
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Optional

from app.config import get_settings

log = logging.getLogger("logistics")

# ---------------------------------------------------------------- logging
_SECRET_HINTS = ("key", "token", "secret", "password", "authorization")


def _redact(d: dict) -> dict:
    return {k: ("***" if any(h in k.lower() for h in _SECRET_HINTS) else v) for k, v in d.items()}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(time.time(), 3), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(_redact(extra))
        rid = request_id_var.get()
        if rid:
            payload["request_id"] = rid
        return json.dumps(payload, default=str)


_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("logistics")
    root.handlers = [handler]
    root.setLevel(get_settings().log_level.upper())
    root.propagate = False
    _configured = True


# ---------------------------------------------------------------- OpenTelemetry (optional)
_tracer = None


def _get_tracer():
    global _tracer
    if _tracer is not None:
        return _tracer
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "smart-logistics-agent"}))
        endpoint = get_settings().otel_exporter_otlp_endpoint
        if endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer("smart-logistics-agent")
    except Exception:  # OTel not installed -> local telemetry only
        _tracer = False
    return _tracer


# ---------------------------------------------------------------- metrics
class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, int] = defaultdict(int)
        self.latencies: dict[str, list[float]] = defaultdict(list)

    def incr(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def observe(self, name: str, ms: float) -> None:
        with self._lock:
            arr = self.latencies[name]
            arr.append(ms)
            if len(arr) > 500:
                del arr[: len(arr) - 500]

    def snapshot(self) -> dict:
        with self._lock:
            lat = {}
            for k, v in self.latencies.items():
                if v:
                    s = sorted(v)
                    lat[k] = {"count": len(s), "avg_ms": round(statistics.mean(s), 1),
                              "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 1)}
            return {"counters": dict(self.counters), "latency": lat}

    def reset(self) -> None:
        with self._lock:
            self.counters.clear()
            self.latencies.clear()


metrics = Metrics()

# ---------------------------------------------------------------- per-request trace
request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("request_id", default=None)
_trace_var: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar("trace", default=None)


def start_request_trace(request_id: Optional[str] = None) -> str:
    rid = request_id or uuid.uuid4().hex[:12]
    request_id_var.set(rid)
    _trace_var.set([])
    return rid


def current_trace() -> list[dict]:
    return list(_trace_var.get() or [])


def record_event(kind: str, name: str, **fields: Any) -> None:
    """Add a point-in-time event (e.g. 'fallback used') to the request trace + logs."""
    evt = {"kind": kind, "name": name, "ts": round(time.time(), 3), **_redact(fields)}
    tr = _trace_var.get()
    if tr is not None:
        tr.append(evt)
    _write_jsonl(evt)
    metrics.incr(f"{kind}.{name}")
    log.info(f"{kind}:{name}", extra={"extra_fields": fields})


def _write_jsonl(obj: dict) -> None:
    try:
        path = Path(get_settings().telemetry_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {**obj, "request_id": request_id_var.get()}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, default=str) + "\n")
    except Exception:
        pass  # telemetry must never break the app


class _SpanCtx:
    def __init__(self, kind: str, name: str, attrs: dict):
        self.kind, self.name, self.attrs = kind, name, dict(attrs)
        self.status = "ok"
        self.error: Optional[str] = None

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)


def _finish(sc: _SpanCtx, t0: float) -> None:
    ms = (time.perf_counter() - t0) * 1000
    key = f"{sc.kind}.{sc.name}"
    metrics.incr(f"{key}.calls")
    metrics.observe(key, ms)
    if sc.status != "ok":
        metrics.incr(f"{key}.errors")
    evt = {"kind": sc.kind, "name": sc.name, "status": sc.status, "duration_ms": round(ms, 1),
           "ts": round(time.time(), 3), **_redact(sc.attrs)}
    if sc.error:
        evt["error"] = sc.error[:300]
    tr = _trace_var.get()
    if tr is not None:
        tr.append(evt)
    _write_jsonl(evt)


@contextmanager
def span(kind: str, name: str, **attrs: Any):
    """Sync span. kind = agent | tool | llm | api."""
    sc = _SpanCtx(kind, name, attrs)
    tracer = _get_tracer()
    otel_cm = tracer.start_as_current_span(f"{kind}.{name}") if tracer else None
    otel_span = otel_cm.__enter__() if otel_cm else None
    t0 = time.perf_counter()
    try:
        yield sc
    except Exception as e:
        sc.status, sc.error = "error", f"{type(e).__name__}: {e}"
        raise
    finally:
        _finish(sc, t0)
        if otel_span is not None:
            for k, v in sc.attrs.items():
                if isinstance(v, (str, int, float, bool)):
                    otel_span.set_attribute(k, v)
            otel_span.set_attribute("status", sc.status)
            otel_cm.__exit__(None, None, None)


@asynccontextmanager
async def aspan(kind: str, name: str, **attrs: Any):
    with span(kind, name, **attrs) as sc:
        yield sc
