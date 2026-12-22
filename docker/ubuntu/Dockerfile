ARG DEVICE
ARG UV_OVERRIDE

FROM nvidia/cuda:12.6.3-base-ubuntu22.04 AS gpu
ENV SYNC_ARGS="--extra all --extra cu126"

FROM ubuntu:22.04 AS cpu
ENV SYNC_ARGS="--extra all --extra cpu"

FROM ${DEVICE:-gpu} AS build
ARG UV_OVERRIDE
ENV SYNC_ARGS=${UV_OVERRIDE:-$SYNC_ARGS}

RUN apt update && \
    apt install -y --no-install-recommends \
        python3.11 && \
    apt clean

COPY --from=ghcr.io/astral-sh/uv:0.7.13 /uv /uvx /bin/
ENV UV_PYTHON=3.11 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project ${SYNC_ARGS}

COPY . .
RUN uv pip install --no-cache --no-deps .

RUN useradd mmore
USER mmore:mmore

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["/bin/bash"]
