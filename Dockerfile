FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

# Non-root user owns /app from the start, so no recursive chown over the virtualenv later.
RUN useradd --create-home app && mkdir /app && chown app /app
USER app
WORKDIR /app

# Dependencies first, from the hash-locked lockfile, so code edits reuse this layer.
COPY --chown=app pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY --chown=app src ./src
COPY --chown=app config ./config
COPY --chown=app alembic.ini ./
COPY --chown=app migrations ./migrations
RUN uv sync --locked --no-dev

# Bake the embedding model into the image so containers never download it at runtime.
ENV FASTEMBED_CACHE_PATH=/app/.fastembed_cache
RUN uv run --no-sync python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

# Router and calibrator files and benchmark results, if they exist yet.
COPY --chown=app models ./models
COPY --chown=app docs ./docs

EXPOSE 8000
CMD ["sh", "-c", "uv run --no-sync alembic upgrade head && uv run --no-sync uvicorn neuroroute.api.app:app --host 0.0.0.0 --port 8000"]
