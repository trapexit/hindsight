"""OpenVINO execution contracts without requiring GPU CI."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hindsight_api.engine.embeddings import OnnxEmbeddings, create_embeddings_from_env
from tests.test_onnx_embeddings import FakeLengthOnnxSession, FakeLengthTokenizer, _fresh_config  # noqa: F401


class FakeElementType:
    def __init__(self, name):
        self._name = name

    def get_type_name(self):
        return self._name

    def __str__(self):
        display = "bfloat16" if self._name == "bf16" else self._name
        return f"<Type: '{display}'>"


class FakePort:
    def __init__(self, name, aliases=(), element_type="f32"):
        self.any_name = name
        self._names = {name, *aliases}
        self.element_type = FakeElementType(element_type)

    def get_names(self):
        return self._names


class FakeInferRequest:
    def __init__(self, compiled):
        self.compiled = compiled

    def infer(self, inputs):
        # Only the request adapter is faked here; pooling and normalization use production code.
        canonical = {
            port.any_name: value
            for name, value in inputs.items()
            for port in self.compiled.inputs
            if name in port.get_names()
        }
        token_embeddings = self.compiled.onnx.run(None, canonical)[0]
        result = {self.compiled.outputs[0]: token_embeddings}
        if len(self.compiled.outputs) > 1:
            result[self.compiled.outputs[1]] = token_embeddings[:, :2, :].mean(axis=1)[:, ::-1]
        return result


class FakeCompiledModel:
    def __init__(self):
        self.inputs = [
            FakePort("input_ids", aliases=("ids",)),
            FakePort("attention_mask"),
            FakePort("token_type_ids"),
        ]
        self.outputs = [FakePort("last_hidden_state")]
        self.onnx = FakeLengthOnnxSession()
        self.requests = []

    def output(self, name):
        for output in self.outputs:
            if name in output.get_names():
                return output
        raise RuntimeError(f"missing output: {name}")

    def get_property(self, name):
        assert name == "EXECUTION_DEVICES"
        return ["GPU.0"]

    def create_infer_request(self):
        request = FakeInferRequest(self)
        self.requests.append(request)
        return request


@pytest.fixture
def openvino_runtime(monkeypatch):
    compiled = FakeCompiledModel()
    core = SimpleNamespace(
        read_model=MagicMock(return_value="parsed model"),
        compile_model=MagicMock(return_value=compiled),
        get_property=MagicMock(return_value="Intel(R) Iris(R) Xe Graphics"),
        get_available_devices=MagicMock(return_value=["CPU"]),
    )
    tokenizer = MagicMock(return_value=FakeLengthTokenizer())
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=MagicMock(return_value=core)))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer))
    )
    return SimpleNamespace(core=core, compiled=compiled, tokenizer=tokenizer)


def embedder(**kwargs) -> OnnxEmbeddings:
    return OnnxEmbeddings(
        model_id="intfloat/multilingual-e5-small",
        model_path="/models/e5/onnx/model.onnx",
        tokenizer_name_or_path="/models/e5",
        device="openvino",
        **kwargs,
    )


async def test_device_cache_warmup_and_concurrent_requests(openvino_runtime, caplog):
    emb = embedder(openvino_device="GPU.0", openvino_cache_dir="/models/openvino-cache")
    await emb.initialize()
    await emb.initialize()

    runtime = openvino_runtime
    runtime.core.read_model.assert_called_once_with("/models/e5/onnx/model.onnx")
    assert runtime.core.compile_model.call_args.args == ("parsed model", "GPU.0")
    assert runtime.core.compile_model.call_args.kwargs["config"] == {
        "CACHE_DIR": "/models/openvino-cache",
        "INFERENCE_PRECISION_HINT": "f32",
    }
    runtime.core.get_property.assert_called_once_with("GPU.0", "FULL_DEVICE_NAME")
    runtime.core.compile_model.assert_called_once()
    assert emb.device == "openvino"
    assert emb.dimension == 2
    assert emb._session.get_providers() == ["OpenVINOExecutionProvider"]
    assert emb._session.execution_devices == ("GPU.0",)
    assert "Intel(R) Iris(R) Xe Graphics" in caplog.text

    results = await asyncio.gather(emb.encode_query(["weather"]), emb.encode_query(["rain"]))
    weather_length = len("query: weather")
    rain_length = len("query: rain")
    assert results == [
        [pytest.approx([weather_length / (weather_length**2 + 1) ** 0.5, 1 / (weather_length**2 + 1) ** 0.5])],
        [pytest.approx([rain_length / (rain_length**2 + 1) ** 0.5, 1 / (rain_length**2 + 1) ** 0.5])],
    ]
    # One warmup and two independent real calls; no infer request is shared concurrently.
    assert len(runtime.compiled.requests) == 3


async def test_named_output_selection_and_missing_output_error(openvino_runtime):
    runtime = openvino_runtime
    runtime.compiled.outputs.append(FakePort("pooled_embedding", aliases=("pooled",)))

    class AliasTokenizer(FakeLengthTokenizer):
        def __call__(self, *args, **kwargs):
            encoded = super().__call__(*args, **kwargs)
            encoded["ids"] = encoded.pop("input_ids")
            return encoded

    runtime.tokenizer.return_value = AliasTokenizer()
    emb = embedder(output_name="pooled")
    await emb.initialize()

    # Exercise both an output alias that is not any_name and a tokenizer input alias.
    assert await emb.encode(["weather"]) == [pytest.approx([1 / 50**0.5, 7 / 50**0.5])]
    emb.output_name = "missing_output"
    with pytest.raises(ValueError, match="missing_output.*not present"):
        await emb.encode(["weather"])


async def test_bf16_output_is_rejected_before_inference(openvino_runtime):
    openvino_runtime.compiled.outputs[0].element_type = FakeElementType("bf16")
    emb = embedder()
    with pytest.raises(ValueError, match="BF16"):
        await emb.initialize()
    assert emb._session is None
    assert emb._tokenizer is None
    assert not openvino_runtime.compiled.requests


async def test_unavailable_explicit_target_fails_before_loading(openvino_runtime):
    openvino_runtime.core.get_property.side_effect = RuntimeError("GPU missing")
    emb = OnnxEmbeddings(
        model_id="intfloat/multilingual-e5-small",
        tokenizer_name_or_path="/models/e5",
        device="openvino",
        openvino_device="GPU.9",
    )
    with pytest.raises(RuntimeError, match="GPU.9.*before model loading"):
        await emb.initialize()
    openvino_runtime.tokenizer.assert_not_called()
    openvino_runtime.core.read_model.assert_not_called()
    openvino_runtime.core.compile_model.assert_not_called()


@pytest.mark.parametrize("missing_module", ["openvino", "transformers"])
async def test_missing_dependency_advice(monkeypatch, openvino_runtime, missing_module):
    monkeypatch.setitem(sys.modules, missing_module, None)
    emb = embedder()
    with pytest.raises(ImportError, match=r"hindsight-api-slim\[local-openvino\]") as raised:
        await emb.initialize()
    assert "docker/docker-compose/openvino/" in str(raised.value)
    assert isinstance(raised.value.__cause__, ImportError)
    assert emb._session is None
    assert emb._tokenizer is None


async def test_compile_failure_never_falls_back_and_can_be_retried(openvino_runtime):
    failure = RuntimeError("GPU missing")
    openvino_runtime.core.compile_model.side_effect = failure
    emb = embedder(openvino_device="GPU.0")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="OpenVINO.*GPU.0") as raised:
            await emb.initialize()
        assert raised.value.__cause__ is failure
        assert "never falls back to CPU" in str(raised.value)
        assert emb._session is None
        assert emb._tokenizer is None
    assert openvino_runtime.core.compile_model.call_count == 2
    assert not openvino_runtime.compiled.requests


async def test_inference_error_propagates_without_reinitialization(openvino_runtime):
    emb = embedder()
    await emb.initialize()
    openvino_runtime.compiled.onnx.run = MagicMock(side_effect=RuntimeError("GPU inference failed"))
    with pytest.raises(RuntimeError, match="GPU inference failed"):
        await emb.encode(["hello"])
    assert openvino_runtime.core.compile_model.call_count == 1


@pytest.mark.usefixtures("_fresh_config")
def test_openvino_environment(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "onnx")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ONNX_DEVICE", "OPENVINO")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ONNX_OPENVINO_DEVICE", "GPU.1")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ONNX_OPENVINO_CACHE_DIR", "/models/cache")
    emb = create_embeddings_from_env()
    assert emb.device == "openvino"
    assert emb.openvino_device == "GPU.1"
    assert emb.openvino_cache_dir == "/models/cache"


def test_empty_openvino_device_is_rejected():
    with pytest.raises(ValueError, match="OpenVINO device must not be empty"):
        embedder(openvino_device=" ")


@pytest.mark.parametrize("target", ["AUTO", "AUTO:GPU", "GPU.invalid", "MULTI:GPU,CPU", "NPU"])
def test_implicit_or_composite_openvino_devices_are_rejected(target):
    with pytest.raises(ValueError, match="explicitly select"):
        embedder(openvino_device=target)


@pytest.mark.usefixtures("_fresh_config")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unused_empty_openvino_device_does_not_block_other_backends(monkeypatch, device):
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "onnx")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ONNX_DEVICE", device)
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_ONNX_OPENVINO_DEVICE", "")
    emb = create_embeddings_from_env()
    assert emb.device == device
