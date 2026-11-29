FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY cli.py start.sh ./

# run as an unprivileged user
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/data /app/logs \
    && sed -i 's/\r$//' start.sh && chmod +x start.sh && chown -R appuser /app
USER appuser

# Render / Cloud Run / Railway set $PORT. Secrets are injected as env vars, never baked into the image.
#   APP_MODE=all (default): Streamlit UI public + API internal   |   APP_MODE=api: REST API only
EXPOSE 8501
CMD ["./start.sh"]
