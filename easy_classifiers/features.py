"""Frozen CLS embeddings and a train-only TF-IDF comparison."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F


DEFAULT_MODEL = "Alibaba-NLP/gte-modernbert-base"
DEFAULT_CACHE = Path(".cache")


def terms(text):
    tokens = re.findall(r"\b\w\w+\b", text.lower())
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def fit_tfidf(texts):
    frequencies = Counter(term for text in texts for term in set(terms(text)))
    vocabulary = sorted(frequencies)
    if not vocabulary:
        raise ValueError("Training texts have no usable words")
    return {
        "kind": "tfidf",
        "vocabulary": vocabulary,
        "idf": [math.log((1 + len(texts)) / (1 + frequencies[term])) + 1 for term in vocabulary],
        "ngram_range": [1, 2],
        "normalize": "l2",
    }


def transform_tfidf(texts, metadata):
    vocabulary = {term: i for i, term in enumerate(metadata["vocabulary"])}
    features = torch.zeros((len(texts), len(vocabulary)), dtype=torch.float64)
    for i, text in enumerate(texts):
        for term, count in Counter(terms(text)).items():
            if term in vocabulary:
                j = vocabulary[term]
                features[i, j] = count * metadata["idf"][j]
    return F.normalize(features, dim=1)


def local_fingerprint(directory):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".bin", ".txt", ".model"}:
            digest.update(str(path.relative_to(directory)).encode())
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


class FrozenEncoder:
    def __init__(self, model_id=DEFAULT_MODEL, revision="main", cache_dir=DEFAULT_CACHE,
                 offline=False, device="cpu", expected=None):
        import tokenizers
        import transformers
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.cache_dir = Path(cache_dir)
        location = Path(model_id)
        is_local = location.is_dir()
        if is_local:
            model_id = str(location.resolve())
        kwargs = {"cache_dir": str(self.cache_dir / "huggingface"),
                  "local_files_only": offline, "trust_remote_code": False}
        config = AutoConfig.from_pretrained(model_id, revision=revision, **kwargs)
        if config.model_type != "modernbert":
            raise ValueError("This encoder supports ModernBERT checkpoints with CLS pooling")
        resolved = None if is_local else config._commit_hash
        if not is_local and not resolved:
            raise ValueError("Could not resolve the encoder to an immutable Hub revision")
        self.metadata = {
            "kind": "modernbert", "model_id": model_id, "revision": resolved,
            "local_fingerprint": local_fingerprint(model_id) if is_local else None,
            "pooling": "cls", "normalize": "l2", "input_prefix": "",
            "max_tokens": config.max_position_embeddings, "dimension": config.hidden_size,
            "dtype": "float32", "extraction_version": 1,
            "software": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "tokenizers": tokenizers.__version__},
        }
        if expected is not None and self.metadata != expected:
            raise ValueError("Encoder or preprocessing differs from the saved classifier")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=resolved, **kwargs)
        self.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            model_id, config=config, revision=resolved, attn_implementation="sdpa", **kwargs,
        ).to(device=device, dtype=torch.float32)
        self.model.requires_grad_(False)
        self.model.eval()
        self.device = device

    def encode(self, texts, batch_size=8):
        if batch_size < 1 or not texts or any(not text.strip() for text in texts):
            raise ValueError("Provide nonempty texts and a positive batch size")
        parts = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                tokens = self.tokenizer(texts[start:start + batch_size], padding=True,
                                        truncation=False, return_tensors="pt")
                lengths = tokens["attention_mask"].sum(dim=1)
                if (lengths > self.metadata["max_tokens"]).any():
                    raise ValueError(f"Text exceeds the encoder's {self.metadata['max_tokens']}-token limit; no truncation is applied")
                tokens = {key: value.to(self.device) for key, value in tokens.items()
                          if key in {"input_ids", "attention_mask"}}
                hidden = self.model(**tokens).last_hidden_state[:, 0]
                parts.append(F.normalize(hidden.float(), dim=1).cpu())
        # Clone outside inference_mode so downstream autograd can save these features.
        return torch.cat(parts).clone()

    def cached_encode(self, texts, batch_size=8):
        payload = {"encoder": self.metadata, "texts": texts}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / "embeddings" / f"{key}.pt"
        if path.exists():
            data = torch.load(path, map_location="cpu", weights_only=True)
            features = data["features"]
            if (data["key"] != key or tuple(features.shape) != (len(texts), self.metadata["dimension"])
                    or not torch.isfinite(features).all()):
                raise ValueError("Invalid embedding cache; remove it and rerun")
            return features
        features = self.encode(texts, batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"key": key, "features": features}, path)
        return features
