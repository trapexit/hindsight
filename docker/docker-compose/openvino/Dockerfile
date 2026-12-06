# Optional OpenVINO ONNX embeddings on Intel GPUs, outside the release pipeline.
# Linux x86_64 only: the Intel packages below publish amd64 binaries.
ARG BASE_IMAGE=images.hindsight.ai/hindsight:dev-slim
FROM ${BASE_IMAGE}

ARG OPENVINO_VERSION=2026.5.0
# Keep the compiler, compute runtime, GMM library, and Level Zero loader from
# one compatible Intel release family. Overrides must update the matching sums.
ARG INTEL_COMPUTE_RUNTIME_VERSION=26.05.37020.3
ARG INTEL_IGC_VERSION=2.28.4
ARG INTEL_IGC_BUILD=20760
ARG INTEL_GMMLIB_VERSION=22.9.0
ARG INTEL_LEVEL_ZERO_VERSION=1.27.0
ARG INTEL_LEVEL_ZERO_PLATFORM=24.04
ARG OCL_ICD_VERSION=2.3.3-1
ARG INTEL_OPENCL_ICD_SHA256=2129fb9ecf3634b8fccfc98e8892265f381f2b3aeb552fe3616f634f35998db4
ARG INTEL_GPU_LEVEL_ZERO_SHA256=59dc363ee5afcb827def9c6e3b52211a41663a991a5e414a7a0c520dc5ba7c20
ARG INTEL_GMMLIB_SHA256=9d712f71c18baee076de9961dda71e8089291e1bd0deb5d649ab5ba5de114f97
ARG INTEL_IGC_CORE_SHA256=3eea502b74ca57d6050e259838a91f5384805b5bb73c9fcecc055c6f8d32389f
ARG INTEL_IGC_OPENCL_SHA256=9fae8175c95def354534e6d322dd1b2661eb92dec96916f50ee1f5d31c7a4f65
ARG INTEL_LEVEL_ZERO_SHA256=0a0fd1dbc06dcce4d6118ca0086a14978efb3ce20c8b76908fb98d21ebbad591

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /tmp/intel-runtime

# The host supplies only its kernel driver and /dev/dri nodes. All GPU userspace
# comes from pinned official Debian packages, so no host library path is needed.
RUN dpkg --print-architecture | grep -qx amd64 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        curl "ocl-icd-libopencl1=${OCL_ICD_VERSION}" \
    && IGC_BASE_URL="https://github.com/intel/intel-graphics-compiler/releases/download/v${INTEL_IGC_VERSION}" \
    && RUNTIME_BASE_URL="https://github.com/intel/compute-runtime/releases/download/${INTEL_COMPUTE_RUNTIME_VERSION}" \
    && LEVEL_ZERO_BASE_URL="https://github.com/oneapi-src/level-zero/releases/download/v${INTEL_LEVEL_ZERO_VERSION}" \
    && IGC_PACKAGE_VERSION="${INTEL_IGC_VERSION}+${INTEL_IGC_BUILD}" \
    && LEVEL_ZERO_PACKAGE_VERSION="${INTEL_LEVEL_ZERO_VERSION}+u${INTEL_LEVEL_ZERO_PLATFORM}" \
    && download() { curl --fail --silent --show-error --location --retry 3 -o "$2" "$1"; } \
    && download "${RUNTIME_BASE_URL}/intel-opencl-icd_${INTEL_COMPUTE_RUNTIME_VERSION}-0_amd64.deb" intel-opencl-icd.deb \
    && download "${RUNTIME_BASE_URL}/libze-intel-gpu1_${INTEL_COMPUTE_RUNTIME_VERSION}-0_amd64.deb" libze-intel-gpu1.deb \
    && download "${RUNTIME_BASE_URL}/libigdgmm12_${INTEL_GMMLIB_VERSION}_amd64.deb" libigdgmm12.deb \
    && download "${IGC_BASE_URL}/intel-igc-core-2_${IGC_PACKAGE_VERSION}_amd64.deb" intel-igc-core-2.deb \
    && download "${IGC_BASE_URL}/intel-igc-opencl-2_${IGC_PACKAGE_VERSION}_amd64.deb" intel-igc-opencl-2.deb \
    && download "${LEVEL_ZERO_BASE_URL}/level-zero_${LEVEL_ZERO_PACKAGE_VERSION}_amd64.deb" level-zero.deb \
    && printf '%s  %s\n' \
        "${INTEL_OPENCL_ICD_SHA256}" intel-opencl-icd.deb \
        "${INTEL_GPU_LEVEL_ZERO_SHA256}" libze-intel-gpu1.deb \
        "${INTEL_GMMLIB_SHA256}" libigdgmm12.deb \
        "${INTEL_IGC_CORE_SHA256}" intel-igc-core-2.deb \
        "${INTEL_IGC_OPENCL_SHA256}" intel-igc-opencl-2.deb \
        "${INTEL_LEVEL_ZERO_SHA256}" level-zero.deb \
    | sha256sum --check --strict \
    && apt-get install -y --no-install-recommends \
        ./intel-opencl-icd.deb ./libze-intel-gpu1.deb ./libigdgmm12.deb \
        ./intel-igc-core-2.deb ./intel-igc-opencl-2.deb ./level-zero.deb \
    && rm -rf /var/lib/apt/lists/* /tmp/intel-runtime

WORKDIR /
# Use the base release's extra to retain its tokenizer/version constraints.
# OpenVINO and ONNX Runtime own different Python modules, so installing both in
# the application environment does not shadow Magika's required CPU runtime.
RUN API_VERSION=$(/app/api/.venv/bin/python -c 'from importlib.metadata import version; print(version("hindsight-api-slim"))') \
    && uv pip install --python /app/api/.venv/bin/python --no-cache \
        "hindsight-api-slim[local-onnx]==${API_VERSION}" \
        "openvino==${OPENVINO_VERSION}" \
    && uv pip check --python /app/api/.venv/bin/python

# Docker copies this directory's ownership into a fresh named volume. Create it
# once at build time so the unprivileged user can seed the persistent cache.
RUN install -d -m 0755 -o 1000 -g 1000 /home/hindsight/.cache/huggingface

# Import/link checks do not claim that a GPU is usable during the image build.
# Hindsight's startup compilation and warm-up prove that on the target machine.
COPY verify_runtime.py /tmp/openvino-verify-runtime.py
RUN /app/api/.venv/bin/python /tmp/openvino-verify-runtime.py "${OPENVINO_VERSION}" \
    && rm /tmp/openvino-verify-runtime.py

USER hindsight
