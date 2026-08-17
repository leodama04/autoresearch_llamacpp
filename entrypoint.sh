#!/bin/bash
set -e

# ---- Config server llama.cpp (LFM2.5-8B-A1B) ----
MODEL_DIR="${MODEL_DIR:-/models}"       # montato read-only da fuori, vedi run_docker.sh
MODEL_NAME="${MODEL_NAME:-LFM2.5-8B-A1B-Q4_K_M.gguf}"
LLAMA_API_KEY="${LLAMA_API_KEY:-local-llamacpp-key}"
PORT="${PORT:-8080}"
N_GPU_LAYERS="${N_GPU_LAYERS:-999}"
CTX_SIZE="${CTX_SIZE:-32000}"
PARALLEL="${PARALLEL:-1}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
FLASH_ATTN="${FLASH_ATTN:-on}"

echo "Starting llama-server (${MODEL_NAME}) in background..."
/app/llama-server \
  -m "${MODEL_DIR}/${MODEL_NAME}" \
  --api-key "${LLAMA_API_KEY}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --n-gpu-layers "${N_GPU_LAYERS}" \
  --ctx-size "${CTX_SIZE}" \
  --parallel "${PARALLEL}" \
  --flash-attn "${FLASH_ATTN}" \
  --batch-size "${BATCH_SIZE}" \
  --jinja \
  > /workspace/llamacpp-server.log 2>&1 &
LLAMA_PID=$!

cleanup() {
    echo "Stopping llama-server (pid ${LLAMA_PID})..."
    kill "${LLAMA_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for llama-server to be ready on port ${PORT}..."
until curl -sf -o /dev/null \
    -H "Authorization: Bearer ${LLAMA_API_KEY}" \
    "http://127.0.0.1:${PORT}/v1/models"; do
    if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
        echo "llama-server crashed during startup. Log:"
        cat /workspace/llamacpp-server.log
        exit 1
    fi
    sleep 2
done
echo "llama-server ready."

echo "Running uv sync..."
uv sync

echo "Running prepare.py..."
uv run prepare.py --num-shards 10

echo "Running main.py..."
uv run main.py