"""Build-time import checks and host-side device GID validation."""

import sys
from pathlib import Path


def device_gid(node):
    """Resolve a device symlink and return its nonzero numeric host GID."""
    try:
        gid = Path(node).stat().st_gid
    except OSError as exc:
        raise SystemExit(f"cannot stat device node {node!r}: {exc.strerror}") from exc
    if gid == 0:
        raise SystemExit(f"device node {node!r} has root group 0; refusing unsafe group_add")
    return gid


def verify_runtime(openvino_version):
    """Check the derived image without claiming build-time GPU availability."""
    import importlib.util
    from importlib.metadata import version

    import huggingface_hub
    import numpy
    import onnxruntime as ort
    import openvino as ov
    import transformers
    from hindsight_api.config import HindsightConfig
    from hindsight_api.engine.embeddings import OnnxEmbeddings
    from magika import Magika

    assert version("openvino") == openvino_version
    assert "CPUExecutionProvider" in ort.get_available_providers()
    assert "CUDAExecutionProvider" not in ort.get_available_providers()
    assert importlib.util.find_spec("torch") is None
    for module in (ov, ort, numpy, transformers, huggingface_hub):
        assert Path(module.__file__).is_relative_to("/app/api/.venv"), module.__file__
        print(module.__name__, module.__file__)

    config = HindsightConfig.from_env()
    assert config.embeddings_onnx_device == "cpu"
    assert config.embeddings_openvino_device == "GPU.0"
    assert config.embeddings_openvino_cache_dir is None
    assert OnnxEmbeddings is not None
    Magika()

    core = ov.Core()
    print("OpenVINO", version("openvino"), "build-visible devices:", core.available_devices)
    print("ONNX Runtime", ort.__version__, ort.get_available_providers())


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--device-gid":
        print(device_gid(sys.argv[2]))
        return
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_runtime.py OPENVINO_VERSION\n       verify_runtime.py --device-gid DEVICE_NODE")
    verify_runtime(sys.argv[1])


if __name__ == "__main__":
    main()
