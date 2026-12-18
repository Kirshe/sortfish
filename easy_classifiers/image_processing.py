"""Versioned image preprocessing, also shipped unchanged in standalone bundles."""

import hashlib
import io
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_BATCH = 10
_COMMON = {
    "resample": "bicubic", "orientation": "exif", "color": "rgb",
    "alpha_background": [255, 255, 255], "rescale": 1 / 255,
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    "max_bytes": MAX_IMAGE_BYTES, "max_pixels": MAX_IMAGE_PIXELS,
    "max_resize_pixels": MAX_IMAGE_PIXELS,
}
CENTER_CROP_PREPROCESSING = {"version": 1, "shortest_edge": 256, "crop_size": 224, **_COMMON}
PREPROCESSING = {
    "version": 2, "size": 224, "padding_rgb": [124, 116, 104], **_COMMON,
}


def resolve_preprocessing(config=None):
    if config is None or config == PREPROCESSING:
        return PREPROCESSING
    if config == CENTER_CROP_PREPROCESSING:
        return CENTER_CROP_PREPROCESSING
    raise ValueError("Unsupported image preprocessing configuration")


def image_bytes(source):
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as handle:
            source = handle.read(MAX_IMAGE_BYTES + 1)
    if not isinstance(source, bytes) or not source or len(source) > MAX_IMAGE_BYTES:
        raise ValueError("Provide an image of 5 MiB or smaller")
    return source


def decode_image(source):
    content = image_bytes(source)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "is_animated", False):
                    raise ValueError("Choose a JPEG, PNG, or static WebP image")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Images must contain at most 16 megapixels")
                # Keep input limits consistent for both saved preprocessing versions.
                ratio = max(image.size) / min(image.size)
                shortest = CENTER_CROP_PREPROCESSING["shortest_edge"]
                if int(shortest * ratio) * shortest > CENTER_CROP_PREPROCESSING["max_resize_pixels"]:
                    raise ValueError("Image is too narrow or too wide; use a less extreme aspect ratio")
                image.load()
                image = ImageOps.exif_transpose(image)
                if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, tuple(PREPROCESSING["alpha_background"]) + (255,))
                    image = Image.alpha_composite(background, rgba)
                return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("The image is corrupt, unsupported, or too large") from exc


def image_digest(source):
    image = decode_image(source)
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def processed_image(source, config=None):
    config = resolve_preprocessing(config)
    image = decode_image(source)
    if config is PREPROCESSING:
        size = (config["size"], config["size"])
        if image.size == size:
            return image
        return ImageOps.pad(image, size, Image.Resampling.BICUBIC, color=tuple(config["padding_rgb"]))
    width, height = image.size
    shortest = config["shortest_edge"]
    size = (shortest, int(height * shortest / width)) if width <= height else (int(width * shortest / height), shortest)
    image = image.resize(size, Image.Resampling.BICUBIC)
    crop = config["crop_size"]
    left, top = (image.width - crop) // 2, (image.height - crop) // 2
    return image.crop((left, top, left + crop, top + crop))


def preprocess_image(source, config=None):
    config = PREPROCESSING if config is None else config
    pixels = np.asarray(processed_image(source, config), dtype=np.float32) * np.float32(config["rescale"])
    pixels = (pixels - np.asarray(config["mean"], dtype=np.float32)) / np.asarray(config["std"], dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))
