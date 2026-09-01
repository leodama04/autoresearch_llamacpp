#!/bin/bash
set -euo pipefail

PHYS_DIR="/home/damario/test_llamacpp"
MODEL_DIR="/llms"        # cartella con i .gguf, es. LFM2.5-8B-A1B-Q4_K_M.gguf
CACHE_DIR="/home/damario/.cache/test_llamacpp"

docker run \
    -v "$PHYS_DIR":/workspace \
    -v "$MODEL_DIR":/models:ro \
    -v "$CACHE_DIR":/root/.cache/test_llamacpp \
    --env-file "$PHYS_DIR/.env" \
    --rm \
    --memory="30g" \
    --gpus '"device='"${CUDA_VISIBLE_DEVICES:-0}"'"' \
    -e MODEL_NAME="${MODEL_NAME:-LFM2.5-8B-A1B-Q4_K_M.gguf}" \
    -e LLAMA_API_KEY="${LLAMA_API_KEY:-local-llamacpp-key}" \
    -e USE_JSON_FALLBACK="${USE_JSON_FALLBACK:-1}" \
    test_llamacpp:latest