"""Frozen image features with immutable encoder and preprocessing identity."""

import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
import PIL
import torch
from torch.nn import functional as F

from .features import DEFAULT_CACHE, local_fingerprint
from .image_processing import image_digest, preprocess_image, resolve_preprocessing


DEFAULT_IMAGE_MODEL = "facebook/dinov2-small"


class FrozenImageEncoder:
    def __init__(self, model_id=DEFAULT_IMAGE_MODEL, revision="main", cache_dir=DEFAULT_CACHE,
                 offline=False, device="cpu", expected=None):
        import transformers
        from transformers import AutoConfig, AutoModel

        self.cache_dir = Path(cache_dir)
        local = Path(model_id).is_dir()
        model_id = str(Path(model_id).resolve()) if local else model_id
        kwargs = {"cache_dir": str(self.cache_dir / "huggingface"),
                  "local_files_only": offline, "trust_remote_code": False}
        config = AutoConfig.from_pretrained(model_id, revision=revision, **kwargs)
        if config.model_type != "dinov2":
            raise ValueError("Unsupported image encoder")
        resolved = None if local else config._commit_hash
        if not local and not resolved:
            raise ValueError("Could not resolve the image encoder to an immutable revision")
        self.metadata = {
            "kind": "dinov2", "model_id": model_id, "revision": resolved,
            "local_fingerprint": local_fingerprint(model_id) if local else None,
            "pooling": "cls", "normalize": "l2", "dimension": config.hidden_size,
            "dtype": "float32", "extraction_version": 1,
            "preprocessing": resolve_preprocessing(expected["preprocessing"] if expected is not None else None),
            "software": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "pillow": PIL.__version__, "numpy": np.__version__},
        }
        if expected is not None and self.metadata != expected:
            raise ValueError("Image encoder or preprocessing differs from the saved classifier")
        self.model = AutoModel.from_pretrained(model_id, config=config, revision=resolved,
                                               attn_implementation="eager", **kwargs).to(device=device, dtype=torch.float32)
        self.model.requires_grad_(False)
        self.model.eval()
        self.device = device

    def with_preprocessing(self, config):
        config = resolve_preprocessing(config)
        if self.metadata["preprocessing"] == config:
            return self
        variant = copy(self)
        variant.metadata = {**self.metadata, "preprocessing": config}
        return variant

    def encode(self, images, batch_size=8):
        if not isinstance(images, (list, tuple)) or not images or type(batch_size) is not int or batch_size < 1:
            raise ValueError("Provide images and a positive batch size")
        parts = []
        config = self.metadata["preprocessing"]
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                pixels = torch.from_numpy(np.stack([preprocess_image(image, config)
                                                   for image in images[start:start + batch_size]]))
                hidden = self.model(pixel_values=pixels.to(self.device)).last_hidden_state[:, 0]
                parts.append(F.normalize(hidden.float(), dim=1).cpu())
        return torch.cat(parts).clone()

    def cached_encode(self, images, batch_size=8):
        payload = {"encoder": self.metadata, "images": [image_digest(image) for image in images]}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / "embeddings" / f"{key}.pt"
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            features = saved["features"]
            if (saved["key"] != key or tuple(features.shape) != (len(images), self.metadata["dimension"])
                    or not torch.isfinite(features).all()):
                raise ValueError("Invalid image embedding cache; remove it and rerun")
            return features
        features = self.encode(images, batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"key": key, "features": features}, path)
        return features
