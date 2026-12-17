# RAGLight HTTP server: docker build -t raglight . && docker run -p 8000:8000 raglight
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# Extras baked into the image; override with --build-arg EXTRAS=...
ARG EXTRAS="server,server-redis,ollama,openai,qdrant,chroma,documents,langfuse"
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv venv /opt/venv \
    && VIRTUAL_ENV=/opt/venv uv pip install --no-cache ".[${EXTRAS}]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 raglight \
    && mkdir -p /data /config && chown raglight /data
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    RAGLIGHT_CONFIG=/config/raglight.yaml \
    RAGLIGHT__HTTP__HOST=0.0.0.0 \
    RAGLIGHT__INGESTION__DATA_DIR=/data
USER raglight
WORKDIR /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
ENTRYPOINT ["raglight", "serve"]
