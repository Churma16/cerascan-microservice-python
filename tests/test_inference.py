import io
import os
import pytest
import numpy as np
from PIL import Image
from inference_service import CeramicInferenceService


@pytest.fixture
def sample_image_bytes():
    image = Image.new("RGB", (100, 100), color=(255, 0, 0))
    byte_buffer = io.BytesIO()
    image.save(byte_buffer, format="JPEG")
    return byte_buffer.getvalue()


@pytest.fixture
def sample_rgba_image_bytes():
    image = Image.new("RGBA", (100, 100), color=(0, 255, 0, 128))
    byte_buffer = io.BytesIO()
    image.save(byte_buffer, format="PNG")
    return byte_buffer.getvalue()


def test_prepare_image_shape_and_range(sample_image_bytes):
    service = CeramicInferenceService(model_file_path="dummy_path.onnx")
    image_array = service.prepare_image(sample_image_bytes)

    assert isinstance(image_array, np.ndarray)
    assert image_array.shape == (1, 224, 224, 3)
    assert image_array.dtype == np.float32
    assert 0.0 <= image_array.min() <= image_array.max() <= 1.0


def test_prepare_image_converts_rgba_to_rgb(sample_rgba_image_bytes):
    service = CeramicInferenceService(model_file_path="dummy_path.onnx")
    image_array = service.prepare_image(sample_rgba_image_bytes)

    assert isinstance(image_array, np.ndarray)
    assert image_array.shape == (1, 224, 224, 3)


def test_predict_format_with_mocked_model(sample_image_bytes):
    service = CeramicInferenceService(model_file_path="dummy_path.onnx")
    # Mocking probabilities for 4 classes: ["crack", "normal", "scratch", "stain"]
    # Predict "normal" (index 1) with 0.85 confidence
    service._run_inference = lambda prepared_array: np.array([[0.05, 0.85, 0.08, 0.02]])
    service.model = object()

    result = service.predict(sample_image_bytes)

    assert isinstance(result, dict)
    assert "prediction" in result
    assert "confidence_score" in result
    assert result["prediction"] == "normal"
    assert result["confidence_score"] == 85.0


def test_predict_raises_runtime_error_when_model_is_none(sample_image_bytes):
    service = CeramicInferenceService(model_file_path="dummy_path.onnx")
    service.model = None

    with pytest.raises(RuntimeError) as exc_info:
        service.predict(sample_image_bytes)

    assert "Model is not initialized" in str(exc_info.value)


def test_model_path_can_be_overridden_by_environment(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "models/custom_model.onnx")
    service = CeramicInferenceService()

    assert service.model_file_path == "models/custom_model.onnx"


def test_explicit_model_path_takes_precedence(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "models/custom_model.onnx")
    service = CeramicInferenceService(model_file_path="explicit.onnx")

    assert service.model_file_path == "explicit.onnx"


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "models", "ceramic_vgg19.onnx")),
    reason="Converted ONNX model is not present in this checkout",
)
def test_predict_with_real_onnx_model(sample_image_bytes):
    service = CeramicInferenceService()

    result = service.predict(sample_image_bytes)

    assert result["prediction"] in CeramicInferenceService.CLASS_LABELS
    assert 0.0 <= result["confidence_score"] <= 100.0
