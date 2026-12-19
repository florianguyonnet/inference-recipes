# llama.cpp (HIP/ROCm 10.2) for Qwen4-35B-A3B GGUF — Radeon AI PRO R9700 (gfx1201, 32 GB).
#
# Matches the host ROCm userland (amdrocm 10.2 from repo.radeon.com/rocmradeon/apt/26.17
# on Ubuntu 26.04 resolute), so KFD/HIP interfaces stay aligned without pulling a large
# PyTorch base image.

FROM ubuntu:26.04 AS builder

ARG LLAMA_CPP_REF=517de4be6d22b2a9d6612a384d8d4520ba519cd5
ARG GPU_TARGETS=gfx1201
ARG BUILD_JOBS=6

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git ninja-build pkg-config libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY amdgpu.gpg /etc/apt/keyrings/amdgpu.gpg
RUN printf 'deb [arch=amd64 signed-by=/etc/apt/keyrings/amdgpu.gpg] https://repo.radeon.com/rocmradeon/apt/26.17 resolute main\n' \
        > /etc/apt/sources.list.d/rocm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends amdrocm-core-dev10.2-gfx1201 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init . \
    && git remote add origin https://github.com/ggml-org/llama.cpp \
    && git fetch --depth 1 origin "${LLAMA_CPP_REF}" \
    && git checkout FETCH_HEAD

ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIPCXX=/opt/rocm/llvm/bin/clang++

RUN cmake -B build -G Ninja \
        -DGGML_HIP=ON \
        -DGPU_TARGETS="${GPU_TARGETS}" \
        -DAMDGPU_TARGETS="${GPU_TARGETS}" \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --target llama-server llama-cli llama-bench -j "${BUILD_JOBS}"

# --- Runtime stage (ROCm runtime only, no LLVM/dev headers) ---
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libcurl4t64 libgomp1 python3 python3-pip \
    && pip3 install --no-cache-dir --break-system-packages huggingface_hub \
    && rm -rf /var/lib/apt/lists/*

COPY amdgpu.gpg /etc/apt/keyrings/amdgpu.gpg
RUN printf 'deb [arch=amd64 signed-by=/etc/apt/keyrings/amdgpu.gpg] https://repo.radeon.com/rocmradeon/apt/26.17 resolute main\n' \
        > /etc/apt/sources.list.d/rocm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends amdrocm-core10.2-gfx1201 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=builder /src/build/bin/llama-cli /usr/local/bin/llama-cli
COPY --from=builder /src/build/bin/llama-bench /usr/local/bin/llama-bench

ENV PATH="/opt/rocm/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/rocm/lib" \
    HF_XET_HIGH_PERFORMANCE=1

# Build-time sanity check (no GPU needed).
RUN llama-server --version

EXPOSE 8000
ENTRYPOINT ["llama-server"]
