"""Reusable inference API for command-line and future web clients."""

import json
from pathlib import Path

from .features import DEFAULT_CACHE, FrozenEncoder, transform_tfidf
from .linear import probabilities


def artifact_labels(artifact):
    labels = artifact.get("labels")
    if (artifact.get("schema_version") not in {1, 2} or not isinstance(labels, list)
            or len(labels) < 2 or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Unsupported classifier artifact")
    if artifact["schema_version"] == 1:
        if labels != ["credit", "debit"]:
            raise ValueError("Unsupported legacy classifier artifact")
    elif (artifact.get("head", {}).get("labels") != labels
          or artifact["head"].get("kind") != (
              "binary_logistic" if len(labels) == 2 else "multinomial_logistic")):
        raise ValueError("Classifier label order or head kind differs from artifact metadata")
    return list(labels)


class Classifier:
    """Load the encoder once, then reuse it for multiple prediction batches."""

    def __init__(self, model, cache_dir=DEFAULT_CACHE, offline=False, device="cpu"):
        self.artifact = json.loads(Path(model).read_text(encoding="utf-8"))
        self.labels = artifact_labels(self.artifact)
        self.metadata = self.artifact["features"]
        self.encoder = None
        if self.metadata["kind"] == "modernbert":
            self.encoder = FrozenEncoder(
                self.metadata["model_id"], self.metadata["revision"], cache_dir,
                offline, device, expected=self.metadata,
            )
        elif self.metadata["kind"] != "tfidf":
            raise ValueError("Unsupported feature extractor")

    def predict(self, texts, batch_size=8):
        if (not isinstance(texts, (list, tuple)) or not texts or batch_size < 1
                or any(not isinstance(text, str) or not text.strip() for text in texts)):
            raise ValueError("Provide nonempty texts and a positive batch size")
        features = (self.encoder.encode(texts, batch_size) if self.encoder
                    else transform_tfidf(texts, self.metadata))
        scores = probabilities(features, self.artifact["head"])
        return [
            {"text": text, "label": self.labels[max(range(len(self.labels)), key=lambda i: row[i])],
             "probabilities": dict(zip(self.labels, row))}
            for text, row in zip(texts, scores)
        ]
