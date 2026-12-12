"""Parity gate: TensorFlow (.h5) vs ONNX Runtime (.onnx) predictions.

Fails (exit 1) unless every sample satisfies:
  * argmax matches
  * max abs diff < 1e-4

Usage:
    python scripts/validate_onnx_parity.py [--samples 30] [--images DIR]
"""

import argparse
import glob
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from keras_model import CLASS_LABELS, INPUT_SHAPE, load_keras_model  # noqa: E402

DEFAULT_WEIGHTS = os.path.join(REPO_ROOT, "models", "ceramic_defect_vgg19.h5")
DEFAULT_ONNX = os.path.join(REPO_ROOT, "models", "ceramic_vgg19.onnx")

MAX_ABS_DIFF_TOLERANCE = 1e-4
SIDE = INPUT_SHAPE[0]


def _random_noise(rng):
    return rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)


def _gaussian_noise(rng):
    return np.clip(rng.normal(128, 60, size=(SIDE, SIDE, 3)), 0, 255).astype(np.uint8)


def _linear_gradient(_rng):
    row = np.linspace(0, 255, SIDE, dtype=np.float32)
    col = np.linspace(0, 255, SIDE, dtype=np.float32)
    channel_r = np.tile(row, (SIDE, 1))
    channel_g = np.tile(col[:, None], (1, SIDE))
    channel_b = (channel_r + channel_g) / 2.0
    return np.stack([channel_r, channel_g, channel_b], axis=-1).astype(np.uint8)


def _stripes(rng):
    frequency = int(rng.integers(2, 12))
    phase = int(rng.integers(0, 2))
    pattern = (((np.arange(SIDE) * frequency // SIDE) + phase) % 2) * 255
    tile = np.tile(pattern, (SIDE, 1)).astype(np.uint8)
    return np.stack([tile, tile[::-1], np.full_like(tile, 127)], axis=-1)


def _checkerboard(rng):
    block = int(rng.integers(8, 40))
    coords = (np.arange(SIDE) // block) % 2
    grid = (coords[:, None] ^ coords[None, :]) * 255
    return np.stack([grid, grid, grid], axis=-1).astype(np.uint8)


def _color_blocks(rng):
    image = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
    for row_block in range(2):
        for col_block in range(2):
            color = rng.integers(0, 256, size=3, dtype=np.uint8)
            image[row_block * SIDE // 2:(row_block + 1) * SIDE // 2,
                  col_block * SIDE // 2:(col_block + 1) * SIDE // 2] = color
    return image


def _radial(rng):
    center = rng.uniform(SIDE * 0.3, SIDE * 0.7, size=2)
    ys, xs = np.mgrid[0:SIDE, 0:SIDE]
    distance = np.sqrt((xs - center[0]) ** 2 + (ys - center[1]) ** 2)
    ring = ((np.sin(distance / 6.0) + 1.0) * 127.5).astype(np.uint8)
    return np.stack([ring, ring, ring], axis=-1)


GENERATORS = [
    _random_noise,
    _gaussian_noise,
    _linear_gradient,
    _stripes,
    _checkerboard,
    _color_blocks,
    _radial,
]


def build_sample_batch(count: int, images_dir: str | None = None):
    rng = np.random.default_rng(20240607)
    samples = []

    for index in range(count):
        generator = GENERATORS[index % len(GENERATORS)]
        samples.append((generator.__name__, generator(rng)))

    if images_dir:
        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")
        paths = []
        for pattern in patterns:
            paths.extend(glob.glob(os.path.join(images_dir, "**", pattern), recursive=True))
        paths = sorted(paths)[:count]
        if not paths:
            print(f"[warn] No images found under {images_dir}; using synthetic samples only.")
        from PIL import Image

        for path in paths:
            with Image.open(path) as image:
                resized = image.convert("RGB").resize((SIDE, SIDE))
                samples.append((os.path.basename(path), np.array(resized)))

    return samples


def preprocess(rgb_uint8: np.ndarray) -> np.ndarray:
    return np.expand_dims(rgb_uint8.astype(np.float32) / 255.0, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--samples", type=int, default=35)
    parser.add_argument("--images", default=None, help="Optional directory of real images.")
    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        print(f"[error] ONNX model not found: {args.onnx}")
        return 1

    print("[info] Loading TensorFlow model...")
    tf_model = load_keras_model(args.weights)

    import onnxruntime as ort

    print("[info] Loading ONNX Runtime session...")
    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    samples = build_sample_batch(args.samples, args.images)
    print(f"[info] Comparing {len(samples)} samples (tolerance {MAX_ABS_DIFF_TOLERANCE})")

    worst_diff = 0.0
    mismatches = 0
    for name, rgb_uint8 in samples:
        batch = preprocess(rgb_uint8)
        tf_probabilities = np.asarray(tf_model.predict(batch, verbose=0))[0]
        onnx_probabilities = np.asarray(session.run([output_name], {input_name: batch})[0])[0]

        abs_diff = float(np.max(np.abs(tf_probabilities - onnx_probabilities)))
        worst_diff = max(worst_diff, abs_diff)
        tf_index = int(np.argmax(tf_probabilities))
        onnx_index = int(np.argmax(onnx_probabilities))

        if tf_index != onnx_index:
            mismatches += 1
            print(f"[fail] {name}: argmax mismatch tf={CLASS_LABELS[tf_index]} onnx={CLASS_LABELS[onnx_index]}")
        if abs_diff >= MAX_ABS_DIFF_TOLERANCE:
            print(f"[fail] {name}: max abs diff {abs_diff:.3e}")

    print(f"[info] argmax mismatches: {mismatches}/{len(samples)}")
    print(f"[info] worst max abs diff: {worst_diff:.3e}")

    passed = mismatches == 0 and worst_diff < MAX_ABS_DIFF_TOLERANCE
    print("[result] PASS" if passed else "[result] FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
