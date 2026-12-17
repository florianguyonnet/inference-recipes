# Mistral 5 Nano (NemoChonk-95B-A7B-Preview) on dual RTX 5090 (SM120).
# Base: official vLLM image pinned to the exact upstream commit Mistral's fork
# is built on (5443de9e), plus mistral_common >= 2.0.0rc1 and two small patches
# (SM120 Hopper fallback from PR #7 + dual-5090 online FP8 / MTP memory fixes).
ARG BASE_IMAGE=vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
FROM ${BASE_IMAGE}

ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3

RUN uv pip install --system --prerelease=if-necessary \
      "mistral_common[image]>=2.0.0rc1"

COPY patches/pr7-sm120.patch /tmp/pr7-sm120.patch
COPY patches/dual5090-fp8-mtp.patch /tmp/dual5090-fp8-mtp.patch
RUN mkdir -p /tmp/mistral-fork \
 && curl -sSL "https://github.com/mistral/Mistral5-NemoChonk-Preview/archive/${FORK_COMMIT}.tar.gz" \
    | tar -xz --strip-components=1 -C /tmp/mistral-fork \
 && cd /tmp/mistral-fork \
 && patch -p1 < /tmp/pr7-sm120.patch \
 && patch -p1 < /tmp/dual5090-fp8-mtp.patch \
 && SITE_PKG="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
 && cp -a /tmp/mistral-fork/vllm/. "${SITE_PKG}/vllm/" \
 && rm -rf /tmp/mistral-fork /tmp/pr7-sm120.patch /tmp/dual5090-fp8-mtp.patch

RUN python3 -c "import vllm, mistral_common, flashinfer, humming, meteorjson; \
import vllm.entrypoints.cli.main, vllm.entrypoints.cli.serve; \
from vllm.models.mistral.mistral_large5.nvidia.model import MistralLarge5ForConditionalGeneration; \
print('vllm:', vllm.__version__, 'mistral_common:', mistral_common.__version__, 'flashinfer:', flashinfer.__version__)"

ENTRYPOINT ["vllm"]
