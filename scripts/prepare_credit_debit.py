"""Prepare credit/debit examples while preserving the upstream seed groups."""

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/indian-payment-sms/indian-payment-sms-dataset.json"
DESTINATION = ROOT / "data/processed/credit-debit.csv"


def main():
    records = json.loads(SOURCE.read_text(encoding="utf-8"))["rows"]
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Source contains duplicate record IDs")

    examples = []
    for record in records:
        label = record["expected"]["direction"]
        if label not in {"credit", "debit"}:
            continue
        group_id = record.get("variant_of", record["id"])
        seed = by_id[group_id]
        if "variant_of" in seed or seed["expected"]["direction"] != label:
            raise ValueError(f"Invalid seed group for {record['id']}")
        if not record["raw_sms"].strip():
            raise ValueError(f"Empty SMS for {record['id']}")
        examples.append({
            "id": record["id"],
            "text": record["raw_sms"],
            "label": label,
            "group_id": group_id,
        })

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with DESTINATION.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", "group_id"])
        writer.writeheader()
        writer.writerows(examples)

    counts = Counter(example["label"] for example in examples)
    for label, count in sorted(counts.items()):
        groups = {example["group_id"] for example in examples if example["label"] == label}
        print(f"{label}: {count} messages, {len(groups)} seed groups")
    print(f"Saved {len(examples)} examples to {DESTINATION.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
