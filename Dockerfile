# Dockerfile
FROM python:3.11-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake libgomp1 curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY eval ./eval

# Build llama-cpp-python from source with native optimizations
ENV CMAKE_ARGS="-DGGML_NATIVE=on -DGGML_BLAS=OFF"
RUN pip install --no-cache-dir -e ".[server]"

EXPOSE 8000
# Model is mounted, not baked:
#   docker run -v $(pwd)/models:/app/models -p 8000:8000 edge-agent
CMD ["uvicorn", "edge_agent.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
