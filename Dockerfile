# Lean multi-stage production Dockerfile for FastAPI serving
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim AS runtime

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY .dvc/config ./.dvc/config
COPY dvc.lock ./dvc.lock
COPY artifacts/models ./artifacts/models
RUN mkdir -p /app/artifacts/models /app/data/processed /app/data/predictions \
    && chown -R appuser:appuser /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CONFIGS_DIR=/app/configs \
    DATA_DIR=/app/data \
    ARTIFACTS_DIR=/app/artifacts \
    PORT=8000

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["sh", "-c", "uvicorn crime_forecaster.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
