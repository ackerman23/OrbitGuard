# Multi-stage non-root container for OrbitGuard FastAPI server
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install ".[server,fetch,cli]"

FROM python:3.12-slim AS runtime

RUN groupadd --system orbitguard && useradd --system --gid orbitguard --create-home orbitguard
WORKDIR /app
COPY --from=builder /install /usr/local
COPY web/public/data ./web/public/data

USER orbitguard
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "orbitguard.server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
