"""Standalone image loader; copied into exports as classifier.py."""

import importlib.util
import json
from pathlib import Path

import numpy as np


class Classifier:
    def __init__(self, directory=None):
        self.directory = Path(directory or Path(__file__).resolve().parent)
        self.config = json.loads((self.directory / "classifier.json").read_text())
        if self.config.get("schema_version") != 2 or self.config.get("input_type") != "image":
            raise ValueError("Unsupported image classifier bundle")
        self.labels = self.config["labels"]
        spec = importlib.util.spec_from_file_location("_bundle_image_processing", self.directory / "image_processing.py")
        self.processing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.processing)
        if self.config["preprocessing"] != self.processing.PREPROCESSING:
            raise ValueError("Unsupported image preprocessing configuration")
        if self.config["format"] == "onnx":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(str(self.directory / "classifier.onnx"), sess_options=options,
                                                providers=["CPUExecutionProvider"])
        elif self.config["format"] == "python":
            import torch
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(self.directory / "encoder", local_files_only=True,
                                                   trust_remote_code=False, attn_implementation="eager").eval()
            self.weights = torch.tensor(self.config["head"]["weights"], dtype=torch.float64)
            self.bias = torch.tensor(self.config["head"]["bias"], dtype=torch.float64)
        else:
            raise ValueError("Unsupported image bundle format")

    def predict(self, images, batch_size=8):
        if not isinstance(images, (list, tuple)) or not images or type(batch_size) is not int or batch_size < 1:
            raise ValueError("Provide a nonempty image list and a positive batch size")
        results = []
        for start in range(0, len(images), batch_size):
            pixels = np.stack([self.processing.preprocess_image(image, self.config["preprocessing"])
                               for image in images[start:start + batch_size]])
            if self.config["format"] == "onnx":
                scores = self.session.run(["probabilities"], {"pixel_values": pixels})[0]
            else:
                import torch
                from torch.nn import functional as F

                with torch.inference_mode():
                    hidden = self.model(pixel_values=torch.from_numpy(pixels)).last_hidden_state[:, 0]
                    features = F.normalize(hidden.float(), dim=1).double()
                    if len(self.labels) == 2:
                        positive = torch.sigmoid(features @ self.weights + self.bias)
                        scores = torch.stack([1 - positive, positive], dim=1).numpy()
                    else:
                        scores = torch.softmax(features @ self.weights.T + self.bias, dim=1).numpy()
            results.extend({"image_index": start + i, "label": self.labels[int(np.argmax(row))],
                            "probabilities": dict(zip(self.labels, map(float, row)))} for i, row in enumerate(scores))
        return results
