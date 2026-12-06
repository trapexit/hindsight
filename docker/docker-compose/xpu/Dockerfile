# Example: Intel Arc GPU acceleration for in-process embedding and reranking.
# Linux x86_64 only; PyTorch does not publish XPU wheels for aarch64.
#
# Keep Intel's compiler, graphics driver, and GMM library from one tested release.
# Runtime and compiler artifacts are verified against the upstream release sums.

ARG HINDSIGHT_BASE=images.hindsight.ai/hindsight:${HINDSIGHT_VERSION}
FROM ${HINDSIGHT_BASE}

ARG PYTORCH_XPU_INDEX=https://download.pytorch.org/whl/xpu
ARG INTEL_COMPUTE_RUNTIME_VERSION=25.18.33578.6
ARG INTEL_IGC_VERSION=v2.11.7

USER root
WORKDIR /tmp/intel-runtime

# Debian userspace versions are intentionally pinned alongside the tested Intel
# Compute Runtime, rather than silently mixing later patch releases.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl=8.14.1-2+deb13u7 libze1=1.20.6-1 ocl-icd-libopencl1=2.3.3-1 \
    && rm -rf /var/lib/apt/lists/* \
    && IGC_BASE_URL="https://github.com/intel/intel-graphics-compiler/releases/download/${INTEL_IGC_VERSION}" \
    && RUNTIME_BASE_URL="https://github.com/intel/compute-runtime/releases/download/${INTEL_COMPUTE_RUNTIME_VERSION}" \
    && curl --fail --silent --show-error --location --retry 3 \
        "${RUNTIME_BASE_URL}/intel-opencl-icd_${INTEL_COMPUTE_RUNTIME_VERSION}-0_amd64.deb" \
        -o "intel-opencl-icd_${INTEL_COMPUTE_RUNTIME_VERSION}-0_amd64.deb" \
    && curl --fail --silent --show-error --location --retry 3 \
        "${RUNTIME_BASE_URL}/libigdgmm12_22.7.0_amd64.deb" \
        -o libigdgmm12_22.7.0_amd64.deb \
    && curl --fail --silent --show-error --location --retry 3 \
        "${RUNTIME_BASE_URL}/libze-intel-gpu1_${INTEL_COMPUTE_RUNTIME_VERSION}-0_amd64.deb" \
        -o "libze-intel-gpu1_${INTEL_COMPUTE_RUNTIME_VERSION}-0_amd64.deb" \
    && curl --fail --silent --show-error --location --retry 3 \
        "${IGC_BASE_URL}/intel-igc-core-2_2.11.7+19146_amd64.deb" \
        -o intel-igc-core-2_2.11.7+19146_amd64.deb \
    && curl --fail --silent --show-error --location --retry 3 \
        "${IGC_BASE_URL}/intel-igc-opencl-2_2.11.7+19146_amd64.deb" \
        -o intel-igc-opencl-2_2.11.7+19146_amd64.deb \
    && printf '%s\n' \
        'f522954a3cd85bafcfb16c303f808b6fc41af54b96637ecebe2d88f7c8a9655a intel-opencl-icd_25.18.33578.6-0_amd64.deb' \
        '3360af2bc0efaf05ad77c7f04a72320bf02ee6ae4989415d7256a656ee1ed37e libigdgmm12_22.7.0_amd64.deb' \
        '8c61b62e91e96e481f64bc74c011601bdcf8fb3c13b990037a0f87e9eb736e15 libze-intel-gpu1_25.18.33578.6-0_amd64.deb' \
        'f9a593d38ddcca83325725b12289fb3972a737fb821ddb8d7e4adbe616140f1a intel-igc-core-2_2.11.7+19146_amd64.deb' \
        '632b9665712f85c906a51ad8d43f5913ef0a026e8f74d78c3cf36857f702b1b8 intel-igc-opencl-2_2.11.7+19146_amd64.deb' \
    | sha256sum --check --strict \
    && apt-get install -y ./intel-igc-core-2_*_amd64.deb ./intel-igc-opencl-2_*_amd64.deb ./intel-opencl-icd_*_amd64.deb ./libigdgmm12_*_amd64.deb ./libze-intel-gpu1_*_amd64.deb \
    && rm -rf /tmp/intel-runtime

WORKDIR /
RUN TORCH_BASE_VERSION=$(/app/api/.venv/bin/python -c \
        'import torch; print(torch.__version__.split("+", 1)[0])') \
    && TORCHVISION_BASE_VERSION=$(/app/api/.venv/bin/python -c \
        'from importlib.metadata import version; print(version("torchvision").split("+", 1)[0])') \
    && uv pip install --python /app/api/.venv/bin/python --no-cache \
        --index "$PYTORCH_XPU_INDEX" --upgrade \
        "torch==${TORCH_BASE_VERSION}+xpu" \
        "torchvision==${TORCHVISION_BASE_VERSION}+xpu" \
    && uv pip check --python /app/api/.venv/bin/python \
    && /app/api/.venv/bin/python -c \
        'import torch, torchvision; assert torch.version.xpu, "XPU-enabled PyTorch wheel was not installed"; assert torchvision.__version__.endswith("+xpu"), "XPU-enabled torchvision wheel was not installed"; print(f"PyTorch XPU runtime: {torch.version.xpu}")'

ENV ONEAPI_DEVICE_SELECTOR=level_zero:gpu

USER hindsight
