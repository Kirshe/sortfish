"""Image manifests with content-based grouping and portable fingerprints."""

import json
from pathlib import Path

from .data import group_labels, label_vocabulary
from .image_processing import image_digest


def load_image_examples(path):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Upload labeled images before training")
    seen, groups = set(), {}
    result = []
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                           for key in ("id", "image", "label", "group_id", "image_sha256")):
            raise ValueError("Every image needs an ID, label, group, and content hash")
        location = (path.parent / row["image"]).resolve()
        if not location.is_relative_to(path.parent.resolve()) or not location.is_file():
            raise ValueError("Image reference is outside this dataset or missing")
        if row["id"] in seen:
            raise ValueError("Duplicate image ID")
        seen.add(row["id"])
        digest = image_digest(location)
        if row["image_sha256"] != digest:
            raise ValueError("Image content differs from the training snapshot")
        if digest in groups and groups[digest] != row["group_id"]:
            raise ValueError("Duplicate images must share a group")
        groups[digest] = row["group_id"]
        result.append({**row, "image": str(location), "label": row["label"].strip()})
    if len(label_vocabulary(result)) < 2:
        raise ValueError("Dataset must contain at least two distinct labels")
    group_labels(result)
    return result
