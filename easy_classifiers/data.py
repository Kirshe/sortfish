"""Validated examples and deterministic splits of whole seed groups."""

import csv
import hashlib
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def label_vocabulary(rows):
    """A deterministic column order, learned from the training labels."""
    return sorted({row["label"] for row in rows})


def load_examples(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"text", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain {sorted(required)}")
        rows = list(reader)
        columns = set(reader.fieldnames or [])
    if not rows:
        raise ValueError("Dataset is empty")
    seen = set()
    text_groups = {}
    for index, row in enumerate(rows):
        supplied = required | ({"id", "group_id"} & columns)
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in supplied):
            raise ValueError("Dataset contains a missing or empty required field")
        row["label"] = row["label"].strip()
        if "id" not in columns:
            row["id"] = f"row-{index + 1}"
        if "group_id" not in columns:
            row["group_id"] = hashlib.sha256(row["text"].strip().encode("utf-8")).hexdigest()
        if row["id"] in seen:
            raise ValueError(f"Duplicate record ID: {row['id']}")
        seen.add(row["id"])
        text = row["text"].strip()
        if text in text_groups and text_groups[text] != row["group_id"]:
            raise ValueError("Identical texts must share a group_id")
        text_groups[text] = row["group_id"]
    if len(label_vocabulary(rows)) < 2:
        raise ValueError("Dataset must contain at least two distinct labels")
    group_labels(rows)
    return rows


def group_labels(rows):
    labels = {}
    for row in rows:
        group = row["group_id"]
        if group in labels and labels[group] != row["label"]:
            raise ValueError(f"Conflicting labels in seed group {group}")
        labels[group] = row["label"]
    return labels


def split_groups(rows, seed=42, test_fraction=0.2):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    grouped = defaultdict(list)
    for group, label in sorted(group_labels(rows).items()):
        grouped[label].append(group)
    rng = random.Random(seed)
    test_groups = set()
    for label in sorted(grouped):
        groups = grouped[label]
        rng.shuffle(groups)
        n_test = math.ceil(len(groups) * test_fraction)
        if n_test < 1 or len(groups) - n_test < 2:
            raise ValueError(f"Not enough {label} seed groups for holdout and validation")
        test_groups.update(groups[:n_test])
    train = [i for i, row in enumerate(rows) if row["group_id"] not in test_groups]
    test = [i for i, row in enumerate(rows) if row["group_id"] in test_groups]
    return train, test


def validation_folds(rows, seed=42):
    grouped = defaultdict(list)
    for group, label in sorted(group_labels(rows).items()):
        grouped[label].append(group)
    n_folds = min([3] + [len(groups) for groups in grouped.values()])
    if n_folds < 2:
        raise ValueError("Validation needs at least two seed groups per label")
    rng = random.Random(seed)
    buckets = [set() for _ in range(n_folds)]
    for label in sorted(grouped):
        groups = grouped[label]
        rng.shuffle(groups)
        for i, group in enumerate(groups):
            buckets[i % n_folds].add(group)
    return [
        (
            [i for i, row in enumerate(rows) if row["group_id"] not in bucket],
            [i for i, row in enumerate(rows) if row["group_id"] in bucket],
        )
        for bucket in buckets
    ]


def fingerprint(rows):
    import json

    portable = [{key: value for key, value in row.items() if key != "image"} if "image" in row else row for row in rows]
    body = json.dumps(portable, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def describe(rows):
    return {
        "messages": len(rows),
        "seed_groups": len(group_labels(rows)),
        "messages_by_label": dict(Counter(row["label"] for row in rows)),
        "seed_groups_by_label": dict(Counter(group_labels(rows).values())),
    }
