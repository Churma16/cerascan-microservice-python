"""One-time offline conversion: models/ceramic_defect_vgg19.h5 -> models/ceramic_vgg19.onnx

Requires the TensorFlow + tf2onnx toolchain (see scripts/README.md). The serving
container only needs `onnxruntime`, so this script is never shipped in the image.

Usage:
    python scripts/convert_to_onnx.py [--weights PATH] [--output PATH] [--opset 13]
"""

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf  # noqa: E402
import tf2onnx  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from keras_model import INPUT_SHAPE, load_keras_model  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(REPO_ROOT, "models", "ceramic_defect_vgg19.h5")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "models", "ceramic_vgg19.onnx")
INPUT_NAME = "input"
OUTPUT_NAME = "probabilities"


def convert(weights_path: str, output_path: str, opset: int) -> str:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Keras weights not found: {weights_path}")

    print(f"[info] Loading Keras weights: {weights_path}")
    model = load_keras_model(weights_path)

    @tf.function(input_signature=[tf.TensorSpec((None, *INPUT_SHAPE), tf.float32, name=INPUT_NAME)])
    def infer(image_batch):
        return model(image_batch, training=False)

    # tf2onnx.convert.from_keras fails on Keras 3 (KeyError: 'keras_tensor_...');
    # wrapping the model in a tf.function and using from_function works.
    print(f"[info] Converting to ONNX (opset {opset}) -> {output_path}")
    tf2onnx.convert.from_function(
        infer,
        input_signature=[tf.TensorSpec((None, *INPUT_SHAPE), tf.float32, name=INPUT_NAME)],
        opset=opset,
        output_path=output_path,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[info] Wrote {output_path} ({size_mb:.1f} MB)")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    convert(args.weights, args.output, args.opset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
