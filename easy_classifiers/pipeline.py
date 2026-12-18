"""Training, validation, held-out evaluation, and reloadable JSON artifacts."""

import csv
import json
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from math import log
from pathlib import Path

import torch

from .classifier import Classifier
from .data import describe, fingerprint, label_vocabulary, load_examples, split_groups, validation_folds
from .features import FrozenEncoder, fit_tfidf, transform_tfidf
from .linear import fit_head, metrics, probabilities


L2_VALUES = [1.0, 0.1, 0.01, 0.001, 0.0001]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _group_scores(rows, scores, classes):
    grouped = defaultdict(list)
    labels = {}
    for row, score in zip(rows, scores):
        grouped[row["group_id"]].append(score)
        labels[row["group_id"]] = row["label"]
    groups = sorted(grouped)
    means = [[sum(score[i] for score in grouped[group]) / len(grouped[group])
              for i in range(len(classes))] for group in groups]
    return [labels[group] for group in groups], means


def seed_metrics(rows, scores, classes=None):
    classes = label_vocabulary(rows) if classes is None else classes
    labels, means = _group_scores(rows, scores, classes)
    return metrics(labels, means, classes)


def split_manifest(rows, seed, test_fraction):
    train, test = split_groups(rows, seed, test_fraction)
    manifest = {"dataset_sha256": fingerprint(rows), "seed": seed, "test_fraction": test_fraction}
    for name, indices in [("train", train), ("test", test)]:
        subset = [rows[i] for i in indices]
        manifest[name] = {**describe(subset), "ids": [row["id"] for row in subset],
                          "group_ids": sorted({row["group_id"] for row in subset})}
    return manifest, train, test


def _validation_candidates(folds, classes, grouped_log_loss):
    label_indices = {label: i for i, label in enumerate(classes)} if grouped_log_loss else None
    for l2 in L2_VALUES:
        scores, losses = [], []
        for fit_labels, valid_rows, fit_x, valid_x in folds:
            head = fit_head(fit_x, fit_labels, l2)
            valid_labels, valid_scores = _group_scores(valid_rows, probabilities(valid_x, head), classes)
            scores.append(metrics(valid_labels, valid_scores, classes)["macro_f1"])
            if label_indices is not None:
                losses.append(-sum(log(max(row[label_indices[label]], 1e-15))
                                   for label, row in zip(valid_labels, valid_scores)) / len(valid_labels))
        candidate = {"l2": l2, "fold_seed_macro_f1": scores, "mean_seed_macro_f1": sum(scores) / len(scores)}
        if grouped_log_loss:
            candidate.update(fold_seed_log_loss=losses, mean_seed_log_loss=sum(losses) / len(losses))
        yield candidate


def train_one(kind, rows, train_indices, test_indices, encoder=None, batch_size=8, seed=42, progress=None):
    progress = progress or (lambda phase, value: None)
    train_rows = [rows[i] for i in train_indices]
    test_rows = [rows[i] for i in test_indices]
    image_input = kind == "dinov2"
    field = "image" if image_input else "text"
    train_inputs = [row[field] for row in train_rows]
    test_inputs = [row[field] for row in test_rows]
    labels = [row["label"] for row in train_rows]
    classes = label_vocabulary(train_rows)
    if len(classes) < 2 or any(row["label"] not in classes for row in test_rows):
        raise ValueError("Training must contain at least two labels and cover every test label")
    progress("encoding", 15)
    if image_input:
        from .image_processing import CENTER_CROP_PREPROCESSING, PREPROCESSING

        # Try both views on training groups only; do not use the holdout to pick a view.
        options = [encoder.with_preprocessing(config) for config in (CENTER_CROP_PREPROCESSING, PREPROCESSING)]
        encoded = [(option, option.cached_encode(train_inputs, batch_size)) for option in options]
    else:
        embeddings = encoder.cached_encode([row[field] for row in rows], batch_size) if encoder else None
        encoded = [(encoder, embeddings[train_indices] if embeddings is not None else None)]

    progress("validation", 50)
    partitions = validation_folds(train_rows, seed)
    candidates = []
    best = None
    for option, features in encoded:
        folds = []
        for fit_indices, valid_indices in partitions:
            fit_labels = [labels[i] for i in fit_indices]
            valid_rows = [train_rows[i] for i in valid_indices]
            if features is None:
                fit_inputs = [train_inputs[i] for i in fit_indices]
                vocabulary = fit_tfidf(fit_inputs)
                fit_x = transform_tfidf(fit_inputs, vocabulary)
                valid_x = transform_tfidf([train_inputs[i] for i in valid_indices], vocabulary)
            else:
                fit_x, valid_x = features[fit_indices], features[valid_indices]
            folds.append((fit_labels, valid_rows, fit_x, valid_x))
        option_candidates = []
        for candidate in _validation_candidates(folds, classes, grouped_log_loss=image_input):
            if image_input:
                candidate["preprocessing_version"] = option.metadata["preprocessing"]["version"]
            option_candidates.append(candidate)
            candidates.append(candidate)
            progress("validation", 50 + 30 * len(candidates) // (len(encoded) * len(L2_VALUES)))
        if image_input:
            # Macro F1 on a few validation groups is coarse; choose the candidate
            # with better validation probability quality, then higher macro F1.
            selected = min(option_candidates,
                           key=lambda item: (item["mean_seed_log_loss"], -item["mean_seed_macro_f1"]))
        else:
            selected = max(option_candidates, key=lambda item: item["mean_seed_macro_f1"])
        # Keep the original crop unless the whole frame improves training-fold macro F1.
        if best is None or selected["mean_seed_macro_f1"] > best["mean_seed_macro_f1"]:
            best, selected_encoder, train_x = selected, option, features

    if kind == "tfidf":
        feature_config = fit_tfidf(train_inputs)
        train_x = transform_tfidf(train_inputs, feature_config)
        test_x = transform_tfidf(test_inputs, feature_config)
    else:
        feature_config = selected_encoder.metadata
        test_x = selected_encoder.cached_encode(test_inputs, batch_size) if image_input else embeddings[test_indices]
    progress("fitting", 85)
    head = fit_head(train_x, labels, best["l2"])
    progress("evaluation", 92)
    scores = probabilities(test_x, head)
    predictions = []
    for row, score in zip(test_rows, scores):
        label = classes[max(range(len(classes)), key=lambda i: score[i])]
        public_row = {key: value for key, value in row.items() if key != "image"}
        predictions.append({**public_row, "prediction": label, "correct": label == row["label"],
                            **{f"p_{name}": value for name, value in zip(classes, score)}})
    versions = {}
    for package in ["torch", "transformers", "tokenizers", "Pillow", "numpy"]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    artifact = {
        "schema_version": 3 if image_input else 2, "task": "single_label_classification",
        "input_type": "image" if image_input else "text",
        "labels": classes, "features": feature_config, "head": head,
        "training": {"dataset_sha256": fingerprint(rows), "seed": seed,
                     "ids": [row["id"] for row in train_rows],
                     "group_ids": sorted({row["group_id"] for row in train_rows}),
                     "class_weight": "balanced", "trained_on": "training partition only"},
        "versions": versions,
    }
    majority = max(classes, key=labels.count)
    majority_scores = [[float(label == majority) for label in classes] for _ in test_rows]
    report = {
        "input_type": "image" if image_input else "text",
        "features": kind, "encoder": feature_config if encoder else None,
        "train": describe(train_rows), "test": describe(test_rows),
        "selected_l2": best["l2"], "validation": candidates,
        "labels": classes,
        "message_metrics": metrics([row["label"] for row in test_rows], scores, classes),
        "seed_metrics": seed_metrics(test_rows, scores, classes),
        "majority_baseline_seed_metrics": seed_metrics(test_rows, majority_scores, classes),
        "incorrect_predictions": [row for row in predictions if not row["correct"]],
        "limitations": ["Small holdouts can give uncertain estimates of performance.",
                        "Group related images together." if image_input else "Separate groups can still share similar wording; group related examples together.",
                        "Predictions always choose a training label; scores are not calibrated."],
    }
    return artifact, report, predictions


def save_result(folder, artifact, report, predictions):
    write_json(folder / "model.json", artifact)
    write_json(folder / "report.json", report)
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    results = report["seed_metrics"]
    unit = "images" if report.get("input_type") == "image" else "messages"
    lines = ["# Classifier evaluation", "",
             f"Train: {report['train']['messages']} {unit}, {report['train']['seed_groups']} seed groups.",
             f"Test: {report['test']['messages']} {unit}, {report['test']['seed_groups']} seed groups.", "",
             "Metrics below average predictions within each held-out seed group.", "",
             f"Accuracy: {results['accuracy']:.3f}. Macro-F1: {results['macro_f1']:.3f}.",
             f"Selected L2: {report['selected_l2']} (training-only group cross-validation).", "",
             "| Label | Precision | Recall | F1 | Test seeds |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for label, values in results["per_class"].items():
        lines.append(f"| {label} | {values['precision']:.3f} | {values['recall']:.3f} | {values['f1']:.3f} | {values['support']} |")
    order = json.dumps(results["confusion_matrix"]["labels"], ensure_ascii=False)
    lines += ["", f"Confusion matrix: rows are actual, columns predicted; label order: {order}.", "",
              "```text", *[str(row) for row in results["confusion_matrix"]["values"]], "```", "",
              "The saved head is trained on the training partition only.", "",
              "See predictions.csv for every test example and report.json for validation scores,",
              "message-level metrics, the majority baseline, and incorrect predictions.", "",
              *report["limitations"], ""]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")


def train(args):
    torch.set_num_threads(args.threads)
    rows = load_examples(args.csv)
    manifest, train_indices, test_indices = split_manifest(rows, args.seed, args.test_fraction)
    split_path = args.out / "split.json"
    if split_path.exists() and json.loads(split_path.read_text()) != manifest:
        raise ValueError("Output directory has a different dataset/split; choose a new --out directory")
    write_json(split_path, manifest)
    print(f"Split: {len(train_indices)} training / {len(test_indices)} test messages; seed groups stay together.", flush=True)
    print("Training your classifier...", flush=True)
    encoder = FrozenEncoder(args.model_id, args.revision, args.cache_dir, args.offline, args.device)
    artifact, report, predictions = train_one("modernbert", rows, train_indices, test_indices, encoder, args.batch_size, args.seed)
    save_result(args.out, artifact, report, predictions)
    print(f"Classifier: macro-F1={report['seed_metrics']['macro_f1']:.3f}; saved to {args.out}", flush=True)


def predict(args):
    torch.set_num_threads(args.threads)
    classifier = Classifier(args.model, args.cache_dir, args.offline, args.device)
    results = classifier.predict(args.text, args.batch_size)
    print(json.dumps(results, indent=2, ensure_ascii=False))
