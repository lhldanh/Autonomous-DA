# Two stages: dependencies are resolved in a builder that never ships; the runtime image carries the
# virtualenv, Java 17 (Spark needs it) and the code, runs as a non-root user and has a health check.
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project --extra spark --extra llm --extra s3 --extra otel
COPY dataworker ./dataworker
COPY apps ./apps
RUN uv sync --frozen --no-dev --extra spark --extra llm --extra s3 --extra otel

FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /opt/java \
    && useradd --system --uid 10001 --create-home --home-dir /home/dw dw \
    && mkdir -p /data && chown dw:dw /data
ENV JAVA_HOME=/opt/java \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/data/artifacts \
    DATASOURCES_DIR=/data/datasources
WORKDIR /app
COPY --from=builder --chown=dw:dw /app /app
USER dw
VOLUME ["/data"]
EXPOSE 7860
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/healthz', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
