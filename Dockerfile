# CPU image (int8). For local development; latency numbers from it do not count.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra inference --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra inference --no-editable

FROM python:3.12-slim
RUN useradd --system --uid 10001 --create-home whisper \
    && mkdir -p /models && chown whisper:whisper /models
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE_TYPE=int8 \
    WHISPER_MODEL_DIR=/models \
    HF_HOME=/models/hf
USER whisper
EXPOSE 9000
CMD ["uvicorn", "whisper_streaming_no_vad.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "9000"]
