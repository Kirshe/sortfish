"""Training, validation, held-out evaluation, and reloadable JSON artifacts."""

import csv
import json
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from .data import LABELS, describe, fingerprint, load_examples, split_groups, validation_folds
from .features import FrozenEncoder, fit_tfidf, transform_tfidf
from .linear import fit_head, metrics, probabilities


L2_VALUES = [1.0, 0.1, 0.01, 0.001, 0.0001]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def seed_metrics(rows, scores):
    grouped = defaultdict(list)
    labels = {}
    for row, score in zip(rows, scores):
        grouped[row["group_id"]].append(score)
        labels[row["group_id"]] = row["label"]
    groups = sorted(grouped)
    means = [[sum(score[i] for score in grouped[group]) / len(grouped[group])
              for i in range(2)] for group in groups]
    return metrics([labels[group] for group in groups], means)


def split_manifest(rows, seed, test_fraction):
    train, test = split_groups(rows, seed, test_fraction)
    manifest = {"dataset_sha256": fingerprint(rows), "seed": seed, "test_fraction": test_fraction}
    for name, indices in [("train", train), ("test", test)]:
        subset = [rows[i] for i in indices]
        manifest[name] = {**describe(subset), "ids": [row["id"] for row in subset],
                          "group_ids": sorted({row["group_id"] for row in subset})}
    return manifest, train, test


def train_one(kind, rows, train_indices, test_indices, encoder=None, batch_size=8, seed=42):
    train_rows = [rows[i] for i in train_indices]
    test_rows = [rows[i] for i in test_indices]
    texts = [row["text"] for row in rows]
    train_texts = [row["text"] for row in train_rows]
    labels = [row["label"] for row in train_rows]
    embeddings = encoder.cached_encode(texts, batch_size) if encoder else None
    train_x = embeddings[train_indices] if embeddings is not None else None
    folds = []
    for fit_indices, valid_indices in validation_folds(train_rows, seed):
        fit_rows = [train_rows[i] for i in fit_indices]
        valid_rows = [train_rows[i] for i in valid_indices]
        if kind == "tfidf":
            features = fit_tfidf([row["text"] for row in fit_rows])
            fit_x = transform_tfidf([row["text"] for row in fit_rows], features)
            valid_x = transform_tfidf([row["text"] for row in valid_rows], features)
        else:
            fit_x, valid_x = train_x[fit_indices], train_x[valid_indices]
        folds.append((fit_rows, valid_rows, fit_x, valid_x))

    candidates = []
    for l2 in L2_VALUES:
        scores = []
        for fit_rows, valid_rows, fit_x, valid_x in folds:
            head = fit_head(fit_x, [row["label"] for row in fit_rows], l2)
            scores.append(seed_metrics(valid_rows, probabilities(valid_x, head))["macro_f1"])
        candidates.append({"l2": l2, "fold_seed_macro_f1": scores,
                           "mean_seed_macro_f1": sum(scores) / len(scores)})
    # Candidates are strongest regularization first; exact ties favor that choice.
    best = max(candidates, key=lambda item: item["mean_seed_macro_f1"])
    if kind == "tfidf":
        feature_config = fit_tfidf(train_texts)
        train_x = transform_tfidf(train_texts, feature_config)
        test_x = transform_tfidf([row["text"] for row in test_rows], feature_config)
    else:
        feature_config = encoder.metadata
        test_x = embeddings[test_indices]
    head = fit_head(train_x, labels, best["l2"])
    scores = probabilities(test_x, head)
    predictions = []
    for row, score in zip(test_rows, scores):
        label = LABELS[max(range(2), key=lambda i: score[i])]
        predictions.append({**row, "prediction": label, "correct": label == row["label"],
                            "p_credit": score[0], "p_debit": score[1]})
    versions = {}
    for package in ["torch", "transformers", "tokenizers"]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    artifact = {
        "schema_version": 1, "labels": LABELS, "features": feature_config, "head": head,
        "training": {"dataset_sha256": fingerprint(rows), "seed": seed,
                     "ids": [row["id"] for row in train_rows],
                     "group_ids": sorted({row["group_id"] for row in train_rows}),
                     "class_weight": "balanced", "trained_on": "training partition only"},
        "versions": versions,
    }
    majority = max(LABELS, key=labels.count)
    majority_scores = [[float(label == majority) for label in LABELS] for _ in test_rows]
    report = {
        "features": kind, "encoder": feature_config if encoder else None,
        "train": describe(train_rows), "test": describe(test_rows),
        "selected_l2": best["l2"], "validation": candidates,
        "message_metrics": metrics([row["label"] for row in test_rows], scores),
        "seed_metrics": seed_metrics(test_rows, scores),
        "majority_baseline_seed_metrics": seed_metrics(test_rows, majority_scores),
        "incorrect_predictions": [row for row in predictions if not row["correct"]],
        "limitations": ["Small synthetic dataset; this is a preliminary template holdout.",
                        "Separate seeds can still share similar wording.",
                        "Only completed credit/debit inputs are in scope; scores are not calibrated."],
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
    lines = [f"# {report['features']} evaluation", "",
             f"Train: {report['train']['messages']} messages, {report['train']['seed_groups']} seed groups.",
             f"Test: {report['test']['messages']} messages, {report['test']['seed_groups']} seed groups.", "",
             "Metrics below average predictions within each held-out seed group.", "",
             f"Accuracy: {results['accuracy']:.3f}. Macro-F1: {results['macro_f1']:.3f}.",
             f"Selected L2: {report['selected_l2']} (training-only group cross-validation).", "",
             "| Label | Precision | Recall | F1 | Test seeds |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for label, values in results["per_class"].items():
        lines.append(f"| {label} | {values['precision']:.3f} | {values['recall']:.3f} | {values['f1']:.3f} | {values['support']} |")
    lines += ["", "Confusion matrix: rows are actual, columns predicted; order is credit, debit.", "",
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
    modes = ["tfidf", "modernbert"] if args.features == "both" else [args.features]
    for kind in modes:
        print(f"Training {kind}...", flush=True)
        encoder = FrozenEncoder(args.model_id, args.revision, args.cache_dir, args.offline, args.device) if kind == "modernbert" else None
        artifact, report, predictions = train_one(kind, rows, train_indices, test_indices, encoder, args.batch_size, args.seed)
        folder = args.out / kind
        save_result(folder, artifact, report, predictions)
        print(f"{kind}: seed macro-F1={report['seed_metrics']['macro_f1']:.3f}; saved to {folder}", flush=True)


def predict(args):
    torch.set_num_threads(args.threads)
    artifact = json.loads(args.model.read_text(encoding="utf-8"))
    if artifact.get("schema_version") != 1 or artifact.get("labels") != LABELS:
        raise ValueError("Unsupported classifier artifact")
    if any(not text.strip() for text in args.text):
        raise ValueError("Prediction text must not be empty")
    metadata = artifact["features"]
    if metadata["kind"] == "tfidf":
        features = transform_tfidf(args.text, metadata)
    elif metadata["kind"] == "modernbert":
        encoder = FrozenEncoder(metadata["model_id"], metadata["revision"], args.cache_dir,
                                args.offline, args.device, expected=metadata)
        features = encoder.encode(args.text, args.batch_size)
    else:
        raise ValueError("Unsupported feature extractor")
    results = []
    for text, scores in zip(args.text, probabilities(features, artifact["head"])):
        results.append({"text": text, "label": LABELS[max(range(2), key=lambda i: scores[i])],
                        "probabilities": dict(zip(LABELS, scores))})
    print(json.dumps(results, indent=2, ensure_ascii=False))
