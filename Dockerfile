FROM ghcr.io/ggml-org/llama.cpp:server-cuda
LABEL maintainer="UniboNLP"
ENV DEBIAN_FRONTEND=noninteractive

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
        python3.11 \
        python3.11-dev \
        python3-pip \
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

COPY . .
RUN chmod +x /workspace/entrypoint.sh

ENTRYPOINT ["bash", "/workspace/entrypoint.sh"]