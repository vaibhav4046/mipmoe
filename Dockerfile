FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the CPU/OpenMP benchmark inside the container. CUDA is intentionally off.
RUN cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DMIPMOE_ENABLE_CUDA=OFF \
    && cmake --build engine/build --config Release --target cpu_avx2_lod_bench

EXPOSE 8080
ENV MIPMOE_BACKEND_URL=http://llama-server:8081
ENV PYTHONPATH=/app
CMD ["uvicorn", "server.guardrail_proxy:app", "--host", "0.0.0.0", "--port", "8080"]
