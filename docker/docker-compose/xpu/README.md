# Hindsight with Intel XPU GPU Acceleration

Example setup that builds a custom Hindsight image with **XPU-enabled PyTorch**
for Intel GPU-accelerated local embeddings and reranking.

## When to use this

- You use local in-process embeddings (`HINDSIGHT_API_EMBEDDINGS_PROVIDER: local`)
  and reranking (`HINDSIGHT_API_RERANKER_PROVIDER: local`) on Linux x86_64.
- You have a supported Intel GPU, such as an Arc card, and a kernel driver that
  exposes a render node under `/dev/dri/`.

This accelerates Hindsight's in-process PyTorch models. The LLM used for
retain/recall/reflect is external by default.

## Prerequisites

1. Linux x86_64 with an Intel GPU supported by
   [Intel Compute Runtime 25.18.33578.6](https://github.com/intel/compute-runtime/releases/tag/25.18.33578.6).
2. Docker or Podman with permission to pass a specific `/dev/dri/renderD*`
   node and its numeric host GID to the container.
3. A kernel-mode GPU driver on the host. The Dockerfile installs the userspace
   OpenCL/Level Zero drivers; `libze1` comes from Debian, matching the runtime
   release's Level Zero 1.21 series.

The default pins install Intel's compiler and compute-runtime userspace from
one tested release. Their `.deb` files are checked against that release's
published SHA256 sums. PyTorch's XPU wheels are selected using the base image's
installed `torch` version and the corresponding XPU `torchvision` wheel; they
do not upgrade that PyTorch version.

## Quick start

On a multi-GPU host, verify which render node identifies the correct GPU;
`/dev/dri/renderD128` is only a default (matching the CUDA example's default
device index). A different GPU's node cannot be substituted automatically.

```bash
export HINDSIGHT_API_LLM_API_KEY=sk-xxx
export RENDER_NODE=/dev/dri/renderD128
# Container GPU access must match the host render group's numeric GID.
export RENDER_GID="$(stat -c %g "$RENDER_NODE")"

docker compose -f docker/docker-compose/xpu/docker-compose.yaml up --build
```

Change `RENDER_NODE` to select another Intel GPU's host render node.
`ONEAPI_DEVICE_SELECTOR=level_zero:gpu` is configured in the image.

- API: <http://localhost:8888>
- Control Plane: <http://localhost:9999>

Pin a released base image for reproducible builds:

```bash
HINDSIGHT_VERSION=1.3.1 docker compose \
  -f docker/docker-compose/xpu/docker-compose.yaml up --build
```

For Podman, enable its Compose provider (for example, `podman compose` with
`podman-compose`) or invoke `podman-compose -f ...`. Podman Compose does not
forward the host's supplementary groups, so use the documented `RENDER_GID`.

## Building manually

```bash
docker build -t hindsight:xpu docker/docker-compose/xpu/
```

Then run it:

```bash
export RENDER_NODE=/dev/dri/renderD128
docker run --rm --name hindsight-xpu \
  --device "$RENDER_NODE:/dev/dri/renderD128" \
  --group-add "$(stat -c %g "$RENDER_NODE")" \
  -p 8888:8888 -p 9999:9999 \
  -e HINDSIGHT_API_LLM_API_KEY=sk-xxx \
  hindsight:xpu
```

## Verifying XPU acceleration

Check that PyTorch can see the selected GPU:

```bash
docker exec hindsight-xpu python -c \
  'import torch; assert torch.xpu.is_available(); print(torch.xpu.get_device_name(0))'
```

Both local models should report `device: xpu` in startup logs:

```bash
docker logs hindsight-xpu | grep -i "device:"
```

No CUDA or external TEI sidecar is required.
