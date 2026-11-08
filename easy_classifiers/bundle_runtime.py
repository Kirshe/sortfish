"""Standalone export runtime. This file is also shipped as classifier.py."""

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


class Classifier:
    """Load an extracted Python or ONNX bundle without the training project."""

    def __init__(self, directory=None):
        self.directory = Path(directory or Path(__file__).resolve().parent)
        self.config = json.loads((self.directory / "classifier.json").read_text())
        if self.config.get("schema_version") != 1:
            raise ValueError("Unsupported classifier bundle")
        self.labels = self.config["labels"]
        self.tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer/tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        if self.config["format"] == "onnx":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(str(self.directory / "classifier.onnx"),
                                               sess_options=options, providers=["CPUExecutionProvider"])
        else:
            import torch
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(self.directory / "encoder", local_files_only=True,
                                                   trust_remote_code=False, attn_implementation="sdpa").eval()
            self.weights = torch.tensor(self.config["head"]["weights"], dtype=torch.float64)
            self.bias = torch.tensor(self.config["head"]["bias"], dtype=torch.float64)

    def predict(self, texts, batch_size=8):
        if (not isinstance(texts, (list, tuple)) or not texts or type(batch_size) is not int or batch_size < 1
                or any(not isinstance(text, str) or not text.strip() for text in texts)):
            raise ValueError("Provide nonempty texts and a positive batch size")
        results = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            encoded = self.tokenizer.encode_batch(batch)
            length = max(len(item.ids) for item in encoded)
            if length > self.config["max_tokens"]:
                raise ValueError(f"Text exceeds the {self.config['max_tokens']}-token limit")
            ids = np.full((len(batch), length), self.config["pad_token_id"], dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, item in enumerate(encoded):
                ids[i, :len(item.ids)] = item.ids
                mask[i, :len(item.ids)] = 1
            if self.config["format"] == "onnx":
                scores = self.session.run(["probabilities"], {"input_ids": ids, "attention_mask": mask})[0]
            else:
                import torch
                from torch.nn import functional as F

                with torch.inference_mode():
                    hidden = self.model(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask))
                    features = F.normalize(hidden.last_hidden_state[:, 0].float(), dim=1).double()
                    if len(self.labels) == 2:
                        positive = torch.sigmoid(features @ self.weights + self.bias)
                        scores = torch.stack([1 - positive, positive], dim=1).numpy()
                    else:
                        scores = torch.softmax(features @ self.weights.T + self.bias, dim=1).numpy()
            for text, row in zip(batch, scores):
                results.append({"text": text, "label": self.labels[int(np.argmax(row))],
                                "probabilities": dict(zip(self.labels, map(float, row)))})
        return results
