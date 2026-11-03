"""Evaluate a saved classifier against FinEE without fitting or deduplicating."""

import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import torch

from .classifier import artifact_labels
from .features import FrozenEncoder, transform_tfidf
from .linear import metrics, probabilities
from .pipeline import write_json


DATASET = "Ranjit0034/finee-dataset"
LABELS = ["credit", "debit"]
DATASET_URL = f"https://huggingface.co/datasets/{DATASET}"
FINEE_PROMPTS = (
    "Extract financial entities from this message:",
    "Parse this banking SMS and extract entities:",
    "Analyze this transaction message and extract details:",
    "Extract structured data from this bank notification:",
    "Identify transaction details in this message:",
    "Parse the financial information from this banking message:",
    "Identify and extract all transaction details:",
    "Extract the financial entities from the following message:",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_test_file(filenames):
    for candidate in ["instruction/test.jsonl", "test.jsonl", "data/test.jsonl", "raw/test.jsonl"]:
        if candidate in filenames:
            return candidate
    candidates = [name for name in filenames if Path(name).name in {"test.jsonl", "test.json"}]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Could not identify one FinEE test JSON/JSONL file; available candidates: {candidates}. Download the test file and pass --input PATH.")


def download_test(cache_dir, revision="main", offline=False):
    from huggingface_hub import HfApi, hf_hub_download

    # The alias is pinned to a resolved commit on first download; reruns reuse it.
    alias = hashlib.sha256(revision.encode()).hexdigest()[:16]
    folder = Path(cache_dir) / "finee" / alias
    manifest_path = folder / "source.json"
    if manifest_path.exists():
        source = json.loads(manifest_path.read_text(encoding="utf-8"))
        path = folder / Path(source["filename"]).name
        if path.exists() and sha256(path) == source["sha256"]:
            return path, source
        raise ValueError(f"FinEE cache is incomplete or changed; remove {folder} and rerun")
    if offline:
        raise FileNotFoundError("FinEE test split is not cached. Run evaluate-finee without --offline from a connected terminal, or pass --input /path/to/test.jsonl.")
    try:
        info = HfApi(token=False).dataset_info(DATASET, revision=revision, timeout=10)
        filename = choose_test_file([item.rfilename for item in info.siblings])
        downloaded = hf_hub_download(
            DATASET, filename, repo_type="dataset", revision=info.sha,
            cache_dir=str(Path(cache_dir) / "huggingface"), token=False,
        )
    except Exception as exc:
        raise RuntimeError(f"FinEE download failed: {exc}\nRun this command from a terminal with Hugging Face access, or provide --input /path/to/test.jsonl.") from exc
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(filename).name
    shutil.copyfile(downloaded, path)
    source = {"dataset": DATASET, "url": DATASET_URL, "split": "test", "revision": info.sha,
              "filename": filename, "sha256": sha256(path), "license": "Apache-2.0"}
    write_json(manifest_path, source)
    return path, source


def parse_annotation(value):
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("```"):
            value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE)
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("annotation is not a JSON object")
    return value


def extract_example(row, index):
    if not isinstance(row, dict):
        raise ValueError("record is not an object")
    if isinstance(row.get("input"), str) and "output" in row:
        text = row["input"]
        annotation = parse_annotation(row["output"])
    elif isinstance(row.get("messages"), list):
        messages = row["messages"]
        users = [message.get("content") for message in messages if message.get("role") == "user"]
        assistants = [message.get("content") for message in messages if message.get("role") == "assistant"]
        if len(users) != 1 or len(assistants) != 1 or not isinstance(users[0], str):
            raise ValueError("expected exactly one user text and one assistant annotation")
        annotation = parse_annotation(assistants[0])
        text = users[0]
        # Strip only known extraction wrappers, never include the assistant's gold JSON.
        match = re.match(
            r"^\s*(?:" + "|".join(re.escape(prompt) for prompt in FINEE_PROMPTS)
            + r"|Extract financial entities from(?: this message| the following message| this SMS)?\s*:)\s*",
            text, flags=re.IGNORECASE,
        )
        if match:
            text = text[match.end():]
            text = re.sub(r"\n\s*JSON:\s*$", "", text, flags=re.IGNORECASE)
        elif re.match(r"^\s*(?:extract|analyze|analyse|parse|identify)\b", text, flags=re.IGNORECASE):
            raise ValueError("unrecognized extraction prompt; cannot safely isolate message text")
    else:
        raise ValueError("record has neither input/output nor messages")
    text = text.strip()
    label = annotation.get("type")
    if not isinstance(label, str) or label.lower().strip() not in LABELS:
        raise ValueError("annotation type is not credit or debit")
    if not text:
        raise ValueError("message text is empty")
    return {"id": str(row.get("id", index)), "source_index": index, "text": text,
            "label": label.lower().strip(), "bank": annotation.get("bank"),
            "language": annotation.get("language", row.get("language"))}


def read_examples(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("FinEE JSON file must contain a list of examples")
    else:
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    examples, skipped = [], []
    for index, row in enumerate(rows):
        try:
            examples.append(extract_example(row, index))
        except (ValueError, TypeError, AttributeError) as exc:
            skipped.append({"source_index": index, "reason": str(exc)})
    if not examples:
        reasons = dict(Counter(row["reason"] for row in skipped))
        raise ValueError(f"No usable credit/debit examples in {path}. Rejection reasons: {reasons}")
    return examples, skipped, len(rows)


def evaluate_finee(args):
    torch.set_num_threads(args.threads)
    model_bytes = args.model.read_bytes()
    artifact = json.loads(model_bytes)
    if artifact_labels(artifact) != LABELS:
        raise ValueError("FinEE evaluation requires a classifier with credit/debit labels")
    if args.input:
        path = args.input
        source = {"dataset": DATASET, "url": DATASET_URL, "split": "test", "input": str(path),
                  "revision": None, "sha256": sha256(path), "license": "Apache-2.0"}
    else:
        print("Loading FinEE test split...", flush=True)
        path, source = download_test(args.cache_dir, args.dataset_revision, args.offline)
    examples, skipped, total = read_examples(path)
    print(f"FinEE: {total} rows; evaluating {len(examples)} credit/debit rows; {len(skipped)} unscorable. Duplicates retained; all languages retained.", flush=True)
    metadata = artifact["features"]
    encoder = None
    if metadata["kind"] == "modernbert":
        encoder = FrozenEncoder(metadata["model_id"], metadata["revision"], args.cache_dir,
                                args.offline, args.device, expected=metadata)
    elif metadata["kind"] != "tfidf":
        raise ValueError("Unsupported feature extractor")
    all_scores = []
    for start in range(0, len(examples), 256):
        chunk = examples[start:start + 256]
        texts = [row["text"] for row in chunk]
        features = encoder.cached_encode(texts, args.batch_size) if encoder else transform_tfidf(texts, metadata)
        all_scores.extend(probabilities(features, artifact["head"]))
        print(f"Scored {len(all_scores)}/{len(examples)}", flush=True)
    predictions = []
    for row, score in zip(examples, all_scores):
        predicted = LABELS[max(range(2), key=lambda i: score[i])]
        predictions.append({**row, "prediction": predicted, "correct": predicted == row["label"],
                            "p_credit": score[0], "p_debit": score[1]})
    result = metrics([row["label"] for row in examples], all_scores, LABELS)
    report = {
        "source": source, "model": str(args.model),
        "input_preprocessing_version": 2,
        "classifier_sha256": hashlib.sha256(model_bytes).hexdigest(), "encoder": metadata,
        "total_rows": total, "evaluated_rows": len(examples), "skipped_rows": len(skipped),
        "skipped_reasons": dict(Counter(row["reason"] for row in skipped)),
        "label_counts": dict(Counter(row["label"] for row in examples)),
        "deduplication": False, "language_filter": None, "retrained": False,
        "metrics": result, "incorrect_predictions": sum(not row["correct"] for row in predictions),
    }
    if args.model.read_bytes() != model_bytes:
        raise RuntimeError("Saved classifier changed during evaluation")
    write_json(args.out / "report.json", report)
    write_json(args.out / "skipped.json", skipped)
    for name, subset in [("predictions.csv", predictions),
                         ("incorrect.csv", [row for row in predictions if not row["correct"]])]:
        with (args.out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(subset)
    lines = ["# FinEE external evaluation", "",
             f"Source: [{DATASET}]({DATASET_URL}), test split. License: Apache 2.0.", "",
             f"Evaluated **{len(examples):,}/{total:,} rows**; {len(skipped):,} unscorable rows (see skipped.json).", "",
             "Duplicates retained. All languages retained. No retraining or threshold tuning.", "",
             f"**Accuracy: {result['accuracy']:.2%}. Macro-F1: {result['macro_f1']:.4f}.**", "",
             "| Label | Precision | Recall | F1 | Support |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for label, values in result["per_class"].items():
        lines.append(f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} | {values['support']} |")
    lines += ["", "Confusion matrix (rows actual, columns predicted; order credit, debit):", "", "```text",
              *[str(row) for row in result["confusion_matrix"]["values"]], "```", "",
              "See predictions.csv for all predictions and incorrect.csv for mistakes.",
              "Scores are per message; duplicated templates are included and the source is mostly synthetic.", ""]
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Accuracy: {result['accuracy']:.2%}; macro-F1: {result['macro_f1']:.4f}; incorrect: {report['incorrect_predictions']}/{len(examples)}", flush=True)
    print(f"Reports saved to {args.out}", flush=True)
