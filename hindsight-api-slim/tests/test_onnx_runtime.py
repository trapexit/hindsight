"""Opt-in real model/device tests; see the CUDA and OpenVINO ONNX recipes.

No mocks replace inference. CUDA profiling must record real GPU kernels and
OpenVINO must compile for its explicit target. Ordinary CPU CI needs no downloads.
"""

import asyncio
import json
import os
from pathlib import Path

import numpy as np
import pytest

from hindsight_api.engine.embeddings import OnnxEmbeddings

MODEL_DIR = os.environ.get("HINDSIGHT_TEST_ONNX_MODEL_DIR")
MODEL_ID = os.environ.get("HINDSIGHT_TEST_ONNX_MODEL_ID", "intfloat/multilingual-e5-small")
POOLING = os.environ.get("HINDSIGHT_TEST_ONNX_POOLING", "mean")
pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="set HINDSIGHT_TEST_ONNX_MODEL_DIR to a local ONNX snapshot")


def real_embedder(device: str, **kwargs) -> OnnxEmbeddings:
    root = Path(MODEL_DIR)
    return OnnxEmbeddings(
        model_id=MODEL_ID,
        model_path=str(root / "onnx/model.onnx"),
        tokenizer_name_or_path=str(root),
        query_prefix=os.environ.get("HINDSIGHT_TEST_ONNX_QUERY_PREFIX", "query: "),
        passage_prefix=os.environ.get("HINDSIGHT_TEST_ONNX_PASSAGE_PREFIX", "passage: "),
        pooling=POOLING,
        device=device,
        batch_size=2,
        **kwargs,
    )


async def test_real_cpu_batched_multilingual_embeddings():
    emb = real_embedder("cpu")
    await emb.initialize()
    texts = ["Alice lives in Berlin", "爱丽丝住在柏林", "A blue bicycle", "", "résumé 🎻"]
    batched = np.array(await emb.encode_documents(texts))
    singles = np.concatenate([await emb.encode_documents([text]) for text in texts])
    assert batched.shape == (5, 384)
    assert np.isfinite(batched).all()
    np.testing.assert_allclose(np.linalg.norm(batched, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(batched, singles, atol=1e-5, rtol=1e-4)
    assert await emb.encode([]) == []
    assert emb._session.get_providers() == ["CPUExecutionProvider"]
    if POOLING == "cls":
        # Independent reference: raw ONNX last_hidden_state -> CLS -> normalize.
        import onnxruntime as ort
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(Path(MODEL_DIR)), local_files_only=True)
        encoded = tokenizer(
            [emb.passage_prefix + text for text in texts],
            padding=True,
            truncation=True,
            max_length=emb.max_tokens,
            return_tensors="np",
        )
        raw_session = ort.InferenceSession(str(Path(MODEL_DIR) / "onnx/model.onnx"), providers=["CPUExecutionProvider"])
        input_names = {item.name for item in raw_session.get_inputs()}
        feed = {name: value for name, value in encoded.items() if name in input_names}
        if "token_type_ids" in input_names and "token_type_ids" not in feed:
            feed["token_type_ids"] = np.zeros_like(encoded["input_ids"])
        expected = raw_session.run(None, feed)[0][:, 0]
        expected = expected / np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(batched, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    os.environ.get("HINDSIGHT_TEST_ONNX_CUDA") != "1", reason="set HINDSIGHT_TEST_ONNX_CUDA=1 on a GPU host"
)
async def test_real_cuda_parity_concurrency_and_kernel_execution(monkeypatch, tmp_path):
    import onnxruntime as ort

    # Only enable ORT's profiler; graph execution and tokenization remain real.
    session_options = ort.SessionOptions

    def profiled_options():
        options = session_options()
        options.enable_profiling = True
        options.profile_file_prefix = str(tmp_path / "ort")
        return options

    cpu = real_embedder("cpu")
    await cpu.initialize()
    monkeypatch.setattr(ort, "SessionOptions", profiled_options)
    gpu = real_embedder("cuda")
    await gpu.initialize()
    assert gpu._session.get_providers()[0] == "CUDAExecutionProvider"
    texts = ["Alice lives in Berlin", "爱丽丝住在柏林", "A blue bicycle", "", "résumé 🎻"]
    reference = np.array(await cpu.encode_documents(texts))
    actual = np.array(await gpu.encode_documents(texts))
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-3)
    results = await asyncio.gather(*(gpu.encode_documents(texts) for _ in range(3)))
    for result in results:
        np.testing.assert_allclose(result, actual, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        await gpu.encode_query(["Where does Alice live?"]),
        await cpu.encode_query(["Where does Alice live?"]),
        atol=1e-4,
        rtol=1e-3,
    )
    assert await gpu.encode([]) == []
    profile_path = Path(gpu._session.end_profiling())
    events = json.loads(profile_path.read_text())
    cuda_nodes = [event for event in events if event.get("args", {}).get("provider") == "CUDAExecutionProvider"]
    assert cuda_nodes, "CUDA was listed but no graph nodes actually executed on the GPU"
    print(f"CUDA kernel events: {len(cuda_nodes)}; max vector delta: {np.max(np.abs(actual - reference)):.8f}")


@pytest.mark.skipif(os.environ.get("HINDSIGHT_TEST_ONNX_CUDA") != "1", reason="requires explicit CUDA validation")
async def test_real_invalid_cuda_device_never_returns_cpu_session():
    emb = real_embedder("cuda", cuda_device_id=999999)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="CUDA"):
            await emb.initialize()
        assert emb._session is None
        assert emb._tokenizer is None


@pytest.mark.skipif(
    not os.environ.get("HINDSIGHT_TEST_ONNX_OPENVINO_DEVICE"),
    reason="set HINDSIGHT_TEST_ONNX_OPENVINO_DEVICE=GPU.0 on an OpenVINO device",
)
async def test_real_openvino_parity_concurrency_and_device(tmp_path):
    cpu = real_embedder("cpu")
    await cpu.initialize()
    gpu = real_embedder(
        "openvino",
        openvino_device=os.environ["HINDSIGHT_TEST_ONNX_OPENVINO_DEVICE"],
        openvino_cache_dir=str(tmp_path / "openvino-cache"),
    )
    await gpu.initialize()
    assert gpu._session.get_providers() == ["OpenVINOExecutionProvider"]
    assert gpu._session.device_name
    assert any(str(device).upper().startswith("GPU") for device in gpu._session.execution_devices)
    texts = ["Alice lives in Berlin", "爱丽丝住在柏林", "A blue bicycle", "", "résumé 🎻"]
    reference = np.array(await cpu.encode_documents(texts))
    actual = np.array(await gpu.encode_documents(texts))
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-3)
    query_reference = await cpu.encode_query([texts[0]])
    results = await asyncio.gather(gpu.encode_query([texts[0]]), gpu.encode_documents(texts[1:]))
    np.testing.assert_allclose(results[0], query_reference, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(results[1], reference[1:], atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        await gpu.encode_query(["Where does Alice live?"]),
        await cpu.encode_query(["Where does Alice live?"]),
        atol=1e-4,
        rtol=1e-3,
    )
    assert await gpu.encode([]) == []
    print(f"OpenVINO device: {gpu._session.device_name}; max vector delta: {np.max(np.abs(actual - reference)):.8f}")


@pytest.mark.skipif(
    not os.environ.get("HINDSIGHT_TEST_ONNX_OPENVINO_DEVICE"), reason="requires explicit OpenVINO validation"
)
async def test_real_invalid_openvino_device_never_returns_cpu_session():
    # Format errors reject the target synchronously, before model loading.
    with pytest.raises(ValueError, match="explicitly select"):
        real_embedder("openvino", openvino_device="GPU.invalid")
