# Model conversion tooling (development only)

These scripts convert the trained Keras weights into the ONNX model that the
service actually serves. They need TensorFlow + `tf2onnx`, which are **not**
runtime dependencies and are excluded from the Docker image.

| Script | Purpose |
|---|---|
| `convert_to_onnx.py` | One-time `.h5` -> `models/ceramic_vgg19.onnx` conversion (opset 13). |
| `validate_onnx_parity.py` | Parity gate: TF vs ONNX Runtime on 30+ samples (argmax must match, max abs diff < 1e-4). |
| `smoke_compare_service.py` | End-to-end check that `CeramicInferenceService.predict()` returns byte-identical payloads to the old TF pipeline for real JPEG/PNG bytes. |
| `keras_model.py` | Shared VGG19 architecture used by the scripts above. |

## Setup

The versions below are the combination that is known to work together. TF 2.18
needs `ml-dtypes<0.5`, while current `onnx` releases need `ml-dtypes>=0.5.4`, so
`onnx` and `tf2onnx` are pinned to versions from before that split.

```powershell
python -m venv .venv-convert
.\.venv-convert\Scripts\Activate.ps1
pip install "tensorflow==2.18.0" "onnx==1.16.2" "tf2onnx==1.16.1" onnxruntime "numpy<2.1" Pillow pytest
```

Use an isolated virtual environment: installing `onnx`/`tf2onnx` into a shared
Python installation can downgrade `protobuf`, which then breaks unrelated
packages in that interpreter.

## Run

```powershell
python scripts\convert_to_onnx.py
python scripts\validate_onnx_parity.py --samples 35
python scripts\smoke_compare_service.py
```

`validate_onnx_parity.py` and `smoke_compare_service.py` exit non-zero if any
sample breaks parity, so they can be used as gates before committing a
regenerated `.onnx` file.

Optional: pass `--images <dir>` to `validate_onnx_parity.py` to also compare
real tile photos instead of synthetic patterns only.

## Notes

* The `.h5` weights are not tracked in the repo. Restore them from git history
  before running `convert_to_onnx.py` or `validate_onnx_parity.py`:
  ```powershell
  git log --all --oneline -- models/ceramic_defect_vgg19.h5
  git show <commit>:models/ceramic_defect_vgg19.h5 > models/ceramic_defect_vgg19.h5
  ```
* `tf2onnx.convert.from_keras` fails on Keras 3 (`KeyError: 'keras_tensor_...'`),
  so the conversion wraps the model in a `tf.function` and uses
  `tf2onnx.convert.from_function`. `from_function` in tf2onnx 1.16.1 does not
  accept `input_names`/`output_names`; the input name comes from the
  `tf.TensorSpec` and the output name is discovered at runtime.
* Only `models/ceramic_vgg19.onnx` ships in the Docker image (`.dockerignore`
  excludes `**/*.h5` and this `scripts/` directory).
