# TabbyAPI + ExLlamaV3 for Qwen3.8-Flash-Next (qwen4_exp).
#
# TabbyAPI already ships a CUDA 13 Dockerfile that pins torch 2.11.0+cu130 and
# the exllamav3 1.4.8+cu132 wheels; this is that file with the repo cloned at a
# pinned commit instead of copied from a checkout, so the recipe is one file.
# exllamav3 >= 1.4.5 is what the quants require (qwen4_exp landed there);
# 1.4.8 adds quantized cache for the QSA indexer, which is what makes 400k fit.
FROM nvidia/cuda:13.2.1-runtime-ubuntu24.04

ARG TABBY_REF=92198cca1aa48f83121027f5b9058c24d7c2d894

# python3.12-dev supplies Python.h for Triton's runtime JIT (flash-linear-attention
# compiles the gated-delta-net kernels on first use). See tabbyAPI#453.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git \
        python3.12 python3.12-dev python3-pip python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip

WORKDIR /app
RUN git init . \
    && git remote add origin https://github.com/theroyallab/tabbyAPI \
    && git fetch --depth 1 origin "${TABBY_REF}" \
    && git checkout FETCH_HEAD

RUN pip install --no-cache-dir .[cu13]

# Fail the build here rather than three minutes into a model load. The arch
# module is only checked for presence: importing it pulls in the CUDA extension,
# which has no GPU to bind to during a build.
RUN python3 -c "\
import torch, importlib.util; \
from exllamav3.version import __version__ as v; \
print('torch', torch.__version__, '| exllamav3', v); \
assert importlib.util.find_spec('exllamav3.architecture.qwen4_exp'), 'no qwen4_exp support'"

EXPOSE 5000
ENTRYPOINT ["python3"]
CMD ["main.py", "--host", "0.0.0.0"]
