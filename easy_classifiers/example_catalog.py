"""Included datasets and trained examples; existing classifier IDs stay valid."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "fish-text": {"name": "Fish care messages", "path": ROOT / "examples/fish-text.csv",
                  "input_type": "text", "samples": 18, "label_count": 3},
    "fish-images": {"name": "Fish types", "path": ROOT / "examples/fish-images/labels.csv",
                    "input_type": "image", "samples": 16, "label_count": 2},
    "support-tickets": {"name": "Support ticket routing", "path": ROOT / "examples/support-tickets.csv",
                        "input_type": "text", "samples": 18, "label_count": 3},
    "credit-debit": {"name": "Credit & debit SMS", "path": ROOT / "data/processed/credit-debit.csv",
                     "input_type": "text", "samples": 99, "label_count": 2},
}
# Saved examples remain addressable for existing API keys. Studio teaches
# training with EXAMPLES rather than featuring these pre-trained classifiers.
INCLUDED_MODELS = {
    "fish-images": {"name": "Fish types", "folder": ROOT / "artifacts/fish-images",
                    "description": "Example: sort goldfish and clownfish photos. Chooses between these two types only."},
    "fish-text": {"name": "Fish care messages", "folder": ROOT / "artifacts/fish-text",
                  "description": "Example: route fish care messages to feeding, water quality, or tank setup."},
}
LEGACY_MODELS = {
    "example-classifier": {"name": "Credit & debit SMS", "folder": ROOT / "artifacts/credit-debit/modernbert",
                           "description": "Example credit and debit message classifier."},
}
