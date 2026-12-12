"""End-to-end smoke check: old TF pipeline vs new ONNX service, on real JPEG bytes.

Compares the public `predict()` payloads (prediction + confidence_score) for a
handful of generated JPEG/PNG images that go through the same PIL preprocessing
path the API uses.

Usage (needs the TensorFlow toolchain venv):
    python scripts/smoke_compare_service.py
"""

import io
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from PIL import Image  # noqa: E402

from keras_model import CLASS_LABELS, load_keras_model  # noqa: E402
from inference_service import CeramicInferenceService  # noqa: E402

WEIGHTS = os.path.join(REPO_ROOT, "models", "ceramic_defect_vgg19.h5")
SAMPLE_COUNT = 12


def make_image_bytes(rng, index):
    size = int(rng.integers(80, 640))
    mode = "RGB" if index % 3 else "RGBA"
    channels = 4 if mode == "RGBA" else 3
    pixels = rng.integers(0, 256, size=(size, size, channels), dtype=np.uint8)
    image = Image.fromarray(pixels, mode=mode)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG" if mode == "RGBA" else "JPEG")
    return buffer.getvalue(), size, mode


def main() -> int:
    rng = np.random.default_rng(4242)
    tf_model = load_keras_model(WEIGHTS)
    service = CeramicInferenceService()
    if service.model is None:
        print("[error] ONNX model failed to load")
        return 1

    failures = 0
    for index in range(SAMPLE_COUNT):
        image_bytes, size, mode = make_image_bytes(rng, index)

        batch = service.prepare_image(image_bytes)
        tf_probabilities = np.asarray(tf_model.predict(batch, verbose=0))[0]
        tf_index = int(np.argmax(tf_probabilities))
        tf_payload = {
            "prediction": CLASS_LABELS[tf_index],
            "confidence_score": round(float(tf_probabilities[tf_index]) * 100, 2),
        }

        onnx_payload = service.predict(image_bytes)
        match = onnx_payload == tf_payload
        failures += 0 if match else 1
        status = "ok  " if match else "FAIL"
        print(f"[{status}] #{index} {size}px {mode}: tf={tf_payload} onnx={onnx_payload}")

    print(f"[result] {SAMPLE_COUNT - failures}/{SAMPLE_COUNT} identical payloads")
    print("[result] PASS" if failures == 0 else "[result] FAIL")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
