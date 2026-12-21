# Three stages: the web console is built in a Node stage and dependencies are resolved in a builder; neither
# ships. The runtime image carries the virtualenv, Java 17 (Spark needs it), the code and `web/dist`, runs as a
# non-root user and has a health check.
# The run console (web/) is built in its own stage, so the runtime image carries only `web/dist`
# (static files served by the API) and no Node. `--ignore-scripts`: no package runs code on install.
FROM node:24-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY web ./
RUN npm run build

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
COPY --from=web --chown=dw:dw /web/dist /app/web/dist
USER dw
VOLUME ["/data"]
EXPOSE 7860
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/healthz', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
