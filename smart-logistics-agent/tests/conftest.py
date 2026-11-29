"""Test configuration: everything runs offline and deterministic (mock LLM, offline router, climatology)."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="logistics-tests-")
os.environ.update({
    "LLM_PROVIDER": "mock",
    "GEMINI_API_KEY": "",
    "ORS_API_KEY": "",
    "ROUTING_PROVIDERS": "offline",
    "WEATHER_ENABLED": "false",
    "RAG_BACKEND": "bm25",
    "API_KEYS": "test-key",
    "RATE_LIMIT_PER_MINUTE": "1000",
    "DATABASE_URL": f"sqlite:///{Path(_tmp, 'test.db').as_posix()}",
    "TELEMETRY_LOG_PATH": str(Path(_tmp, "telemetry.jsonl")),
    "LOG_LEVEL": "WARNING",
})
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app.db import ShipmentStore, set_store  # noqa: E402
from app.telemetry import start_request_trace  # noqa: E402
from app.tools import routing, weather  # noqa: E402
from app.tools.alerts import get_alerts  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state(tmp_path):
    set_store(ShipmentStore(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"))
    get_alerts().reset()
    routing._cache.clear()
    weather._cache.clear()
    for b in routing.breakers.values():
        b.reset()
    weather.breaker.reset()
    start_request_trace()
    yield
