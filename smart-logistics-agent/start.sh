#!/bin/sh
# Container entrypoint.
#   APP_MODE=all (default): FastAPI on an internal port + Streamlit UI on $PORT (one public URL)
#   APP_MODE=api          : only the REST API on $PORT
set -e
PORT="${PORT:-8501}"
MODE="${APP_MODE:-all}"

# Secure by default: if no API key was provided, generate a random one for this container.
if [ -z "$API_KEYS" ]; then
  API_KEYS="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
  export API_KEYS
fi

if [ "$MODE" = "api" ]; then
  exec uvicorn app.api:app --host 0.0.0.0 --port "$PORT" --proxy-headers
fi

# all-in-one: the API listens only on localhost (not reachable from the internet);
# the Streamlit UI is the single public entry point and talks to it with the first API key.
export API_URL="http://127.0.0.1:8000"
export API_KEY="${API_KEY:-$(echo "$API_KEYS" | cut -d, -f1)}"
export HIDE_SETTINGS="${HIDE_SETTINGS:-true}"
uvicorn app.api:app --host 127.0.0.1 --port 8000 &
exec streamlit run ui/streamlit_app.py --server.port "$PORT" --server.address 0.0.0.0 --server.headless true
