# Multi-stage build for llm-bawt
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-venv \
    python3-dev \
    curl \
    openssh-client \
    build-essential \
    cmake \
    ninja-build \
    libpq-dev \
    git \
    ffmpeg \
    cuda-compat-12-9 \
    && rm -rf /var/lib/apt/lists/*

# Install uv
ARG UV_VERSION=0.10.8
RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
ENV PATH="/root/.local/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy ONLY files needed for dependency installation first (for layer caching)
# This ensures source code changes don't invalidate the venv cache
COPY pyproject.toml setup.cfg uv.lock ./

# The dependency sync and the CUDA-aware llama-cpp layer below are separate.
ARG WITH_CUDA=true
ARG CUDA_ARCHS="120"
ENV CUDA_ARCHS=$CUDA_ARCHS
ENV LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs
ENV LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64/stubs
RUN echo "/usr/local/cuda/compat" > /etc/ld.so.conf.d/cuda-compat.conf && ldconfig
ENV UV_HTTP_TIMEOUT=600
# Add CUDA stubs for linking during build (no GPU available in docker build)
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH
# Install dependencies only (without project) - this layer is cached
RUN uv sync --frozen --inexact --no-install-project --extra mcp --extra service --extra search --extra memory --extra huggingface

# Install llama-cpp-python with CUDA (separate cached layer)
# From GitHub, for model architectures newer than the last release. To upgrade,
# move the commit.
ARG LLAMA_CPP_COMMIT=c4efd1b38fdf97a6c6c132ae5fa8c80f6bfbd400
RUN if [ "$WITH_CUDA" = "true" ]; then \
        CUDA_ARCHS="${CUDA_ARCHS:-120}" \
        CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}" \
        uv pip install "llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python.git@${LLAMA_CPP_COMMIT}" --reinstall; \
    else \
        uv pip install "llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python.git@${LLAMA_CPP_COMMIT}"; \
    fi

# Install vLLM with CUDA (separate cached layer). Pinned to the uv.lock version
# so this layer never fetches a newer vllm that the frozen sync then replaces.
RUN if [ "$WITH_CUDA" = "true" ]; then \
        uv pip install "vllm==0.32.0"; \
    else \
        echo "Skipping vLLM install (requires CUDA)"; \
    fi

# Wan 2.2 video pipeline. The worker imports this lazily; chat and embeddings do
# not load video weights. Keep the dependency in this GPU image, not the app.
RUN uv pip install 'diffusers==0.40.0' 'ftfy>=6.0' 'imageio>=2.30' 'imageio-ffmpeg>=0.5.1'

# NOW copy source code and other files needed for project install
# Changes to src/ won't invalidate the venv/deps layer above
COPY src/ ./src/
COPY server.sh ./
COPY docker/agent-bridge-constraints.txt ./docker/
# Alembic config + revisions (TASK-631); upgrade with `make migrate`.
COPY alembic.ini ./
COPY migrations/ ./migrations/
RUN chmod +x server.sh

# Install the project itself (fast since deps + llama-cpp + vllm are cached)
RUN uv sync --frozen --inexact --extra mcp --extra service --extra search --extra memory --extra huggingface \
        $([ "$WITH_CUDA" = "true" ] && echo "--extra vllm")

# Runtime stage
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

# Install runtime dependencies
# NOTE: gcc/g++ are required at RUNTIME by Triton/FlashInfer, which JIT-compile
# CUDA kernels on first use. Gemma 4 on vLLM forces the TRITON_ATTN backend
# (heterogeneous head dims), so without a C compiler the model fails to load
# with "Failed to find C compiler". The CUDA toolkit (nvcc/ptxas) comes from the
# pip nvidia-* wheels; gcc is the missing host compiler.
RUN apt-get update && apt-get install -y \
    python3 \
    libpq5 \
    libgomp1 \
    curl \
    openssh-client \
    tzdata \
    gcc \
    g++ \
    python3-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install uv
ARG UV_VERSION=0.10.8
RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

# Copy virtual environment and source from base
COPY --from=base /app/.venv /app/.venv
COPY --from=base /app/src /app/src
COPY --from=base /app/pyproject.toml /app/pyproject.toml
COPY --from=base /app/setup.cfg /app/setup.cfg
COPY --from=base /app/server.sh /app/server.sh
COPY --from=base /app/docker/agent-bridge-constraints.txt /app/docker/agent-bridge-constraints.txt
COPY --from=base /app/alembic.ini /app/alembic.ini
COPY --from=base /app/migrations /app/migrations

# Runtime dirs. The entrypoint gives them to the user it runs the command as.
RUN mkdir -p /app/.run /app/.logs /app/storage /app/models /root/.config/llm-bawt \
        /root/.cache/huggingface /root/.cache/llm-bawt/models

# The token table tiktoken otherwise downloads in the middle of the first turn
# that uses a tool, which waits forever on an install with no way out.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN mkdir -p /opt/tiktoken && /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('o200k_base')" \
    && chmod -R a+rX /opt/tiktoken
COPY docker/run-as-app-user.py /usr/local/libexec/run-as-app-user.py

# Container timezone; a tenant sets it with the TZ build arg (compose passes .env TZ).
ARG TZ=UTC
# Set environment variables
ENV PATH="/app/.venv/bin:$PATH" \
    TZ=${TZ} \
    PYTHONUNBUFFERED=1

# Set system timezone
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Expose ports
EXPOSE 8001 8642

# Health check. A first start sets up the whole database, slow on a slow disk; the
# first passing check ends the start period, so a normal start isn't held up.
HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=3 \
    CMD curl -f http://localhost:8642/health || exit 1

# The base image's own entrypoint, then the command as the data folders' owner
# (or LLM_BAWT_UID), never root.
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "/usr/bin/python3", "-I", "/usr/local/libexec/run-as-app-user.py"]
# Default command starts both MCP server and LLM service
CMD ["/app/server.sh", "start", "--stdout", "--verbose"]
