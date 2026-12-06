# Hindsight with Intel OpenVINO ONNX embeddings

This recipe builds a private slim Hindsight image that compiles the ONNX embedding graph directly with OpenVINO on an Intel GPU. It retains ONNX pooling and query/passage prefix behavior; the local `onnxruntime` package also remains available to Magika. No NVIDIA libraries, PyTorch, PyTorch XPU, or external embeddings sidecar are installed. The LLM remains external by default.

## Requirements and defaults

- Linux x86_64, a supported Intel GPU, and a host kernel driver exposing matching `/dev/dri/card*` and `/dev/dri/renderD*` nodes.
- Docker or Podman. The commands below use Podman; equivalent Docker commands work.
- Permission to pass both device nodes and their numeric host supplementary group GIDs.

The base defaults to `images.hindsight.ai/hindsight:dev-slim`; it must contain the `device=openvino` ONNX implementation. Pin `BASE_IMAGE` to a compatible release tag or immutable digest for repeatable production deployments. Other defaults are:

| Setting | Default |
| --- | --- |
| OpenVINO wheel | `2026.5.0` |
| ONNX device / OpenVINO device | `openvino` / `GPU.0`; use `CPU` or an explicit `GPU`/`GPU.index`, never implicit `AUTO` |
| Inference precision | FP32, explicitly preserving CPU ONNX precision instead of inheriting a reduced-precision GPU default |
| Model | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `onnx/model.onnx`, 384 dimensions |
| Pooling / normalization | `cls` / enabled |
| ONNX query and passage prefixes | both empty by default; these are optional BGE v1.5 defaults, not universal model requirements |
| Hugging Face downloads | `HF_HUB_OFFLINE=0`, allowing the first startup to seed a fresh cache |
| Reranker | `rrf` (no CPU reranker model) |
| Intel compute runtime / IGC / GMM | `26.05.37020.3` / `2.28.4+20760` / `22.9.0` |
| Level Zero loader / OpenCL ICD loader | `1.27.0+u24.04` / `2.3.3-1` |

Intel's official release packages are SHA256-checked during the build. Their versions and checksums are configurable with the `INTEL_*` build arguments shown in the Dockerfile and Compose file. When selecting another release, update the compiler build number, GMM version, and every affected checksum together. `OCL_ICD_VERSION` selects the Debian OpenCL loader package. The Intel packages provide the complete GPU userspace: do **not** inject a host `LD_LIBRARY_PATH`.

## Discover devices and GIDs

Choose the video and render nodes for the **same physical GPU**. The defaults are only conventional single-GPU names, not automatic GPU discovery. Read the numeric GIDs from the actual nodes rather than assuming distribution-specific `video` or `render` group numbers. `stat -L` follows a symlink to the real device node:

```bash
export VIDEO_NODE=/dev/dri/card0
export RENDER_NODE=/dev/dri/renderD128
export VIDEO_GID="$(stat -L -c '%g' "$VIDEO_NODE")"
export RENDER_GID="$(stat -L -c '%g' "$RENDER_NODE")"
printf 'video: %s gid=%s\nrender: %s gid=%s\n' \
  "$VIDEO_NODE" "$VIDEO_GID" "$RENDER_NODE" "$RENDER_GID"
```

Prefer the validated helper, which also follows symlinks and fails for a missing node or group 0:

```bash
export VIDEO_GID="$(python3 docker/docker-compose/openvino/verify_runtime.py --device-gid "$VIDEO_NODE")"
export RENDER_GID="$(python3 docker/docker-compose/openvino/verify_runtime.py --device-gid "$RENDER_NODE")"
```

Compose interpolation only requires these GID variables to be nonempty. It does not reject group 0 or otherwise validate the supplied values, so do not bypass the helper's checks.

Numeric `group_add` is the **rootful Docker or rootful Podman** deployment path. Rootless Podman cannot add arbitrary host GIDs. For rootless Podman with `crun`, use `--userns=keep-id:uid=1000,gid=1000 --group-add keep-groups` to preserve the image's `hindsight` UID/GID and home directory while retaining supplementary groups. Ensure the invoking host user already belongs to groups matching both device GIDs, and that device-cgroup policy permits both nodes. Rootless GPU access is host-dependent and was not hardware-verified by this patch.

## Build and run with rootful Podman Compose

From the repository root:

```bash
set -e
export HINDSIGHT_API_LLM_API_KEY=sk-xxx
export VIDEO_NODE=/dev/dri/card0
export RENDER_NODE=/dev/dri/renderD128
VIDEO_GID="$(python3 docker/docker-compose/openvino/verify_runtime.py --device-gid "$VIDEO_NODE")"
RENDER_GID="$(python3 docker/docker-compose/openvino/verify_runtime.py --device-gid "$RENDER_NODE")"
export VIDEO_GID RENDER_GID

podman compose -f docker/docker-compose/openvino/docker-compose.yaml up --build -d
podman compose -f docker/docker-compose/openvino/docker-compose.yaml ps
```

The API is at <http://localhost:8888> and, when included by the base image, the Control Plane is at <http://localhost:9999>. `pg_data` persists PostgreSQL data; `model_cache` persists both Hugging Face downloads and OpenVINO compiled-model blobs. The 75-second stop grace period allows the standard startup script's 60-second shutdown wait to finish. Copy `.env.example` to `.env` in this recipe directory to expose the model, pooling, prefix, revision, device, and offline settings without editing Compose.

The `dev-slim` base with `INCLUDE_LOCAL_MODELS=false` does not pre-download the ONNX model. `HF_HUB_OFFLINE` therefore defaults to `0`: first startup must have network access so it can download the pinned snapshot into a fresh persistent `model_cache`. Download and authentication failures remain visible and fail startup. Only after confirming that the pinned snapshot is seeded should you set `HF_HUB_OFFLINE=1` for offline-only restarts. Setting it to `1` with an empty or incomplete cache cannot download the missing files.

For an unreleased checkout, first build its API-only base and select it. That base serves port 8888 but not the Control Plane on port 9999:

```bash
podman build --target api-only \
  --build-arg INCLUDE_LOCAL_MODELS=false \
  --build-arg PRELOAD_ML_MODELS=false \
  -f docker/standalone/Dockerfile \
  -t localhost/hindsight-openvino-base:dev .
BASE_IMAGE=localhost/hindsight-openvino-base:dev \
  podman compose -f docker/docker-compose/openvino/docker-compose.yaml up --build -d
```

## Exact manual rootful Podman build/run equivalent

```bash
set -e
podman build -t localhost/hindsight-openvino:dev docker/docker-compose/openvino

export HINDSIGHT_API_LLM_API_KEY=sk-xxx
export VIDEO_NODE=/dev/dri/card0
export RENDER_NODE=/dev/dri/renderD128
VIDEO_GID="$(python3 docker/docker-compose/openvino/verify_runtime.py --device-gid "$VIDEO_NODE")"
RENDER_GID="$(python3 docker/docker-compose/openvino/verify_runtime.py --device-gid "$RENDER_NODE")"
export VIDEO_GID RENDER_GID

podman run --rm --name hindsight-openvino --stop-timeout=75 \
  --device "$VIDEO_NODE:/dev/dri/card0" \
  --device "$RENDER_NODE:/dev/dri/renderD128" \
  --group-add "$VIDEO_GID" --group-add "$RENDER_GID" \
  -p 8888:8888 -p 9999:9999 \
  -v hindsight-openvino-pg:/home/hindsight/.pg0 \
  -v hindsight-openvino-models:/home/hindsight/.cache/huggingface \
  -e HINDSIGHT_API_LLM_PROVIDER=openai \
  -e HINDSIGHT_API_LLM_API_KEY \
  -e HINDSIGHT_API_LLM_MODEL=gpt-4o-mini \
  -e HINDSIGHT_API_RERANKER_PROVIDER=rrf \
  -e HINDSIGHT_API_EMBEDDINGS_PROVIDER=onnx \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_DEVICE=openvino \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_OPENVINO_DEVICE=GPU.0 \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_OPENVINO_CACHE_DIR=/home/hindsight/.cache/huggingface/openvino \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_ID=BAAI/bge-small-en-v1.5 \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_REVISION=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_FILE=onnx/model.onnx \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_DIMENSIONS=384 \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_POOLING=cls \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_QUERY_PREFIX= \
  -e HINDSIGHT_API_EMBEDDINGS_ONNX_PASSAGE_PREFIX= \
  -e HF_HUB_OFFLINE=0 \
  localhost/hindsight-openvino:dev
```

## Rootless Podman invocation

For rootless Podman, use the complete rootful command above with the same image, devices, volumes, ports, and environment, but replace `--group-add "$VIDEO_GID" --group-add "$RENDER_GID"` with:

```bash
--runtime crun --userns=keep-id:uid=1000,gid=1000 --group-add keep-groups
```

The invoking host user must already belong to supplementary groups matching both GIDs reported by the validated helper, and rootless device-cgroup policy must permit the mapped nodes. Keep-ID and keep-groups do not grant arbitrary host groups or bypass cgroup denials. As noted above, this host-dependent path was not hardware-verified by this patch.

## Model-specific overrides

The empty prefixes are optional defaults for BGE v1.5, not universal requirements. For short-query-to-passage retrieval, you can set `HINDSIGHT_API_EMBEDDINGS_ONNX_QUERY_PREFIX` to `Represent this sentence for searching relevant passages: ` while leaving `HINDSIGHT_API_EMBEDDINGS_ONNX_PASSAGE_PREFIX` empty. Measure whether that instruction helps your workload before migrating an existing bank.

For an alternate model, explicitly set `HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_ID`, `HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_REVISION`, `HINDSIGHT_API_EMBEDDINGS_ONNX_FILE`, `HINDSIGHT_API_EMBEDDINGS_ONNX_DIMENSIONS`, `HINDSIGHT_API_EMBEDDINGS_ONNX_POOLING`, and both prefix settings according to that model's contract. Do not reuse BGE's CLS pooling, dimensions, or empty prefixes by assumption.

## Tests

Unit tests need neither a GPU nor model downloads. Install both optional execution backends so the opt-in real-model test can compare CPU ONNX with OpenVINO:

```bash
uv sync --frozen --package hindsight-api-slim --extra local-onnx --extra local-openvino --extra embedded-db
.venv/bin/pytest -c hindsight-api-slim/pyproject.toml hindsight-api-slim/tests/test_onnx_embeddings.py hindsight-api-slim/tests/test_onnx_cuda.py hindsight-api-slim/tests/test_onnx_openvino.py -n 0
```

For real inference, download a snapshot including `onnx/model.onnx` and its tokenizer files, then run the model and public-client lifecycle tests. The generic test default model is `intfloat/multilingual-e5-small` with mean pooling. To test this recipe's exact model instead, use a `BAAI/bge-small-en-v1.5` snapshot and set the model ID, CLS pooling, and both test prefixes to empty as shown:

```bash
export HINDSIGHT_TEST_ONNX_MODEL_DIR=/absolute/path/to/bge-small-onnx-snapshot
export HINDSIGHT_TEST_ONNX_MODEL_ID=BAAI/bge-small-en-v1.5
export HINDSIGHT_TEST_ONNX_QUERY_PREFIX=
export HINDSIGHT_TEST_ONNX_PASSAGE_PREFIX=
export HINDSIGHT_TEST_ONNX_POOLING=cls
export HINDSIGHT_TEST_ONNX_OPENVINO_DEVICE=GPU.0
.venv/bin/pytest -c hindsight-api-slim/pyproject.toml hindsight-api-slim/tests/test_onnx_runtime.py -n 0 -s
uv sync --project hindsight-system-tests --frozen
hindsight-system-tests/.venv/bin/pytest hindsight-system-tests/tests/test_76_onnx_embeddings.py -v
```

Keep the API environment's optional dependencies installed; the system-test API process uses `UV_NO_SYNC=1`. Omit `HINDSIGHT_TEST_ONNX_OPENVINO_DEVICE` for real CPU-only tests. An explicit OpenVINO run fails instead of skipping an unusable device. Without a local model directory, real-model and API story tests skip and ordinary unit tests still run. Runtime tests cover batching, normalization, concurrent calls, numerical agreement, and invalid device rejection. The public-client story starts CPU and OpenVINO API processes with a real database, retains facts, waits for background consolidation, recalls semantic results, and replaces a document. LLM and reranker responses are scripted through HTTP; no live LLM service is required.

## GPU verification and failure behavior

The Dockerfile checks package imports, dependency consistency, and preservation of the CPU ONNX Runtime needed by Magika; a build machine need not have a GPU. Require the serving readiness endpoint first, then confirm the startup log's actual execution target. A compiled graph with a failed warm-up does not become ready:

```bash
set -e
ready=0
for _ in $(seq 1 120); do
  if podman exec hindsight-openvino /app/api/.venv/bin/python -c \
    'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8888/health/ready").read()' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
test "$ready" -eq 1
podman logs hindsight-openvino 2>&1 | grep 'OpenVINO compiled for GPU.0.*execution devices:.*GPU.0'
```

There is no configured whole-session CPU fallback. If `GPU.0` cannot be selected or model compilation/warm-up fails, startup fails; missing device nodes, GIDs, or Intel userspace must be fixed rather than silently accepting CPU inference. Change `HINDSIGHT_API_EMBEDDINGS_ONNX_OPENVINO_DEVICE` only to another explicitly available OpenVINO device.

Hardware validation on 2026-12-06 used the exact derived image with OpenVINO `2026.5.0` and compute runtime `26.05.37020.3` on an Intel Iris Xe selected as `GPU.0`. Rootful Podman mapped only the iGPU's video/render nodes. The full API returned readiness HTTP 200, startup reported `execution devices: ('GPU.0',)`, and the pinned CLS-pooled BGE model produced three normalized 384-dimensional embeddings with CPU cosine similarities `[1.0, 1.0, 1.0]`. An earlier host proof using compute runtime `26.04.36272.5` measured cosine similarity `0.99999821`. Validation remains limited to one Iris Xe, three short inputs, and startup/inference correctness; it does not cover other GPU generations, production throughput, or the host-dependent rootless invocation above. Validate the selected image and model on each deployment GPU.

## Model migration warning

Keep `pg_data` and `model_cache` when upgrading the same model/runtime recipe. **Never mix this deployment with an existing bank populated by a different embedding model**, even when that model also has 384 dimensions. Use a fresh `pg_data`/bank or a deliberate supported re-embedding migration. Switching model dimensions without re-embedding is incompatible with stored vectors; switching models at the same dimension still silently makes old and new semantic vectors incomparable. Pooling and query/passage-prefix changes also alter the vectors and require re-embedding, even when the model and dimension stay unchanged. Likewise, changing an existing bank from the usual mean-pooled, prefixed E5 ONNX model to this CLS-pooled, explicitly unprefixed BGE model requires migration, not merely a container restart.
