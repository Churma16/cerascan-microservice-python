import io
import os
import numpy as np
import onnxruntime as ort
from PIL import Image


class CeramicInferenceService:
    """Runs the VGG19 ceramic-defect classifier through ONNX Runtime.

    The Keras weights are converted offline (see `scripts/convert_to_onnx.py`)
    into `models/ceramic_vgg19.onnx`; only `onnxruntime` is needed at runtime,
    which keeps the container image small.
    """

    CLASS_LABELS = ["crack", "normal", "scratch", "stain"]
    INPUT_SIZE = (224, 224)
    DEFAULT_RELATIVE_PATH = os.path.join("models", "ceramic_vgg19.onnx")

    def __init__(self, model_file_path: str = None):
        self.class_labels = list(self.CLASS_LABELS)
        self.model_file_path = model_file_path or os.getenv("MODEL_PATH", self.DEFAULT_RELATIVE_PATH)
        self.input_name = None
        self.output_name = None
        self.model = self._load_model()

    def _load_model(self):
        resolved_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.model_file_path)
        if not os.path.exists(resolved_path):
            print(f"[warn] ONNX model file not found at: {resolved_path}")
            return None

        try:
            print(f"[info] Loading ONNX model from: {resolved_path}...")
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                resolved_path,
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = session.get_inputs()[0].name
            self.output_name = session.get_outputs()[0].name
            print(
                f"[info] Model loaded successfully! "
                f"(input='{self.input_name}', output='{self.output_name}', "
                f"providers={session.get_providers()})"
            )
            return session
        except Exception as load_exception:
            print(f"[error] Failed to load ONNX model: {load_exception}")
            return None

    def prepare_image(self, image_bytes: bytes) -> np.ndarray:
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        resized_image = image.resize(self.INPUT_SIZE)
        normalized_array = np.asarray(resized_image, dtype=np.float32) / 255.0
        return np.expand_dims(normalized_array, axis=0)

    def _run_inference(self, prepared_image_array: np.ndarray) -> np.ndarray:
        model_outputs = self.model.run(
            [self.output_name], {self.input_name: prepared_image_array}
        )
        return np.asarray(model_outputs[0])

    def predict(self, image_bytes: bytes) -> dict:
        if self.model is None:
            raise RuntimeError("Model is not initialized or failed to load weights.")

        prepared_image_array = self.prepare_image(image_bytes)
        prediction_probabilities = self._run_inference(prepared_image_array)[0]

        predicted_class_index = int(np.argmax(prediction_probabilities))
        raw_confidence = float(prediction_probabilities[predicted_class_index])
        confidence_score_percentage = round(raw_confidence * 100, 2)
        predicted_label = self.class_labels[predicted_class_index]

        return {
            "prediction": predicted_label,
            "confidence_score": confidence_score_percentage
        }


# Singleton instance shared across the application
inference_service = CeramicInferenceService()
