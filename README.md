# CeraScan: Python Machine Learning Service

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.x-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

This service classifies ceramic tile defects using a fine-tuned VGG19 convolutional neural network, served through **ONNX Runtime** (no TensorFlow at runtime). It answers predictions to the Express backend over gRPC on port 50051 and also provides a standalone FastAPI endpoint for local HTTP testing.

---

## Defects Detected

The model sorts tile images into four surface conditions:

* Normal (defect-free surface)
* Crack
* Scratch
* Stain

---

## Setup and Installation

### Prerequisites

* Python 3.11 or higher
* Virtual environment (recommended)

### Steps

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # On Linux / macOS:
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure the ONNX model file is in place:
   ```
   models/ceramic_vgg19.onnx
   ```
   *(You can override this path by setting the `MODEL_PATH` environment variable).*

---

## Running the Service

### Option A: gRPC Server (Default for CeraScan)

Start the gRPC server to accept inference requests from the Express backend:

```bash
python grpc_server.py
```

The server listens on port `50051`.

### Option B: FastAPI HTTP Server (Testing / Standalone)

Run the FastAPI server to test predictions directly via HTTP:

```bash
uvicorn app:app --reload --port 8000
```

Swagger UI documentation becomes available at `http://localhost:8000/docs`.

---

## Model Conversion (offline, one-time)

The runtime loads `models/ceramic_vgg19.onnx`. It is produced from the original Keras
weights by a one-time offline script, so TensorFlow never has to ship inside the
container.

The `.h5` weights are **not tracked in this repo** (80 MB). They are still recoverable
from git history, so a re-conversion does not lose the source of truth:

```bash
git log --all --oneline -- models/ceramic_defect_vgg19.h5
git show <commit>:models/ceramic_defect_vgg19.h5 > models/ceramic_defect_vgg19.h5
```

```bash
# Toolchain: TensorFlow + tf2onnx (see scripts/README.md)
python scripts/convert_to_onnx.py            # .h5 -> .onnx
python scripts/validate_onnx_parity.py       # asserts argmax match + max abs diff < 1e-4
```

These scripts are development-only and are excluded from the Docker image.

---

## File Structure

* `grpc_server.py`: Main gRPC server listening for RPC classification requests.
* `inference_service.py`: Loads the ONNX model and preprocesses tile images.
* `app.py`: Standalone FastAPI server for direct HTTP testing (`POST /predict`).
* `ceramic.proto`: Protobuf contract defining the inference service and messages.
* `ceramic_pb2.py` / `ceramic_pb2_grpc.py`: Generated Protobuf and gRPC stubs.
* `models/`: Directory holding the runtime `.onnx` model. The original `.h5` weights are
  untracked (see Model Conversion for how to restore them from history).
* `scripts/`: Offline conversion and TensorFlow-vs-ONNX parity validation utilities.
* `tests/`: Pytest unit tests for preprocessing and the prediction contract.

---

## License

This project is licensed under the [MIT License](LICENSE).
