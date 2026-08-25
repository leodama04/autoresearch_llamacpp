FROM ghcr.io/ggml-org/llama.cpp:server-cuda
LABEL maintainer="UniboNLP"
ENV DEBIAN_FRONTEND=noninteractive
ENV LD_LIBRARY_PATH="/app"

# NB: NON tocchiamo /app: e' dove l'immagine base tiene il binario
# llama-server e le sue librerie. Il progetto lo mettiamo in /workspace.
WORKDIR /workspace
ENV APP_PATH=/workspace

RUN apt-get update -y && \
    apt-get install -y \
        curl \
        git \
        bash \
        nano \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        build-essential \
        libssl-dev \
        ca-certificates \
        zstd && \
    apt-get autoremove -y && \
    apt-get clean -y && \
    rm -rf /var/lib/apt/lists/*

# uv
RUN curl -LsSf https://astral.sh/uv/install.sh | bash
ENV PATH="/root/.local/bin:$PATH"

COPY entrypoint.sh main.py prepare.py train.py program.md pyproject.toml uv.lock ./
RUN chmod +x /workspace/entrypoint.sh

# Sovrascrive l'ENTRYPOINT ereditato dall'immagine base (che di suo sarebbe
# ["/app/llama-server"]): qui l'entrypoint fa partire llama-server in
# background E POI l'agente, nello stesso container.
ENTRYPOINT ["bash", "/workspace/entrypoint.sh"]