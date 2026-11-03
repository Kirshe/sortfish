import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

from easy_classifiers.classifier import Classifier, artifact_labels
from easy_classifiers.data import load_examples, split_groups, validation_folds
from easy_classifiers.features import transform_tfidf
from easy_classifiers.linear import fit_head, metrics, probabilities
from easy_classifiers.pipeline import save_result, train_one


ROOT = Path(__file__).resolve().parents[1]


class MulticlassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_minimal_csv_infers_groups_and_rejects_conflicting_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("text,label\nWhere is my parcel?,shipping\nInvoice please,billing\nWhere is my parcel?,shipping\n")
            rows = load_examples(path)
            self.assertEqual(len({row["id"] for row in rows}), 3)
            self.assertEqual(rows[0]["group_id"], rows[2]["group_id"])
            self.assertNotEqual(rows[0]["group_id"], rows[1]["group_id"])
            path.write_text("text,label\nSame text,billing\nSame text,shipping\n")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                load_examples(path)
            path.write_text("text,label\nOnly label,billing\n")
            with self.assertRaisesRegex(ValueError, "at least two"):
                load_examples(path)

    def test_arbitrary_binary_labels_have_stable_order(self):
        labels = ["spam", "spam", "ham", "ham"]
        x = torch.tensor([[2.0], [1.0], [-1.0], [-2.0]])
        head = fit_head(x, labels, 0.01)
        self.assertEqual(head["labels"], ["ham", "spam"])
        self.assertEqual(head["kind"], "binary_logistic")
        self.assertEqual(metrics(labels, probabilities(x, head), head["labels"])["accuracy"], 1)

    def test_multiclass_head_learns_imbalanced_data_and_survives_json_reload(self):
        classes = ["billing", "shipping", "技术支持"]
        labels = [label for label, count in zip(classes, [2, 5, 9]) for _ in range(count)]
        x = torch.stack([torch.eye(3)[classes.index(label)] for label in labels])
        head = fit_head(x, labels, 0.01)
        self.assertEqual(head["kind"], "multinomial_logistic")
        self.assertEqual(head["labels"], classes)
        scores = probabilities(x, head)
        self.assertEqual(metrics(labels, scores, classes)["accuracy"], 1)
        self.assertEqual(scores, probabilities(x, json.loads(json.dumps(head))))
        self.assertTrue(all(len(row) == 3 and abs(sum(row) - 1) < 1e-12 for row in scores))

    def test_metrics_preserve_model_order_and_include_absent_classes(self):
        classes = ["shipping", "billing", "technical"]
        result = metrics(["billing", "shipping"], [[0, 1, 0], [1, 0, 0]], classes)
        self.assertEqual(result["confusion_matrix"]["labels"], classes)
        self.assertEqual(result["confusion_matrix"]["values"], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        with self.assertRaisesRegex(ValueError, "align"):
            metrics(["unknown"], [[0, 1, 0]], classes)

    def test_five_labels_do_not_depend_on_three_class_dimensions(self):
        labels = ["business", "culture", "health", "science", "sports"]
        head = fit_head(torch.eye(5), labels, 0.01)
        scores = probabilities(torch.eye(5), head)
        self.assertEqual(len(head["weights"]), 5)
        self.assertEqual(metrics(labels, scores, labels)["accuracy"], 1)

    def test_multiclass_pipeline_group_splits_and_inference_roundtrip(self):
        classes = ["billing", "shipping", "technical"]
        rows = [
            {"id": f"{label}-{i}-{variant}", "group_id": f"{label}-{i}", "label": label,
             "text": f"{keyword} request example {i} variant {variant}"}
            for label, keyword in zip(classes, ["invoice", "parcel", "crash"])
            for i in range(6) for variant in range(2)
        ]
        training, test = split_groups(rows)
        train_rows = [rows[i] for i in training]
        for source, a, b in [(rows, training, test),
                             *[(train_rows, a, b) for a, b in validation_folds(train_rows)]]:
            self.assertFalse({source[i]["group_id"] for i in a} & {source[i]["group_id"] for i in b})
            for partition in (a, b):
                self.assertEqual({source[i]["label"] for i in partition}, set(classes))
        artifact, report, predictions = train_one("tfidf", rows, training, test)
        self.assertEqual(artifact["schema_version"], 2)
        self.assertEqual(artifact["labels"], classes)
        self.assertEqual(report["message_metrics"]["accuracy"], 1)
        self.assertEqual(set(report["message_metrics"]["per_class"]), set(classes))
        changed = [dict(row) for row in rows]
        for i in test:
            changed[i]["text"] += " holdoutsentinel"
        other, _, _ = train_one("tfidf", changed, training, test)
        self.assertEqual(artifact["head"], other["head"])
        self.assertEqual(artifact["features"], other["features"])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            save_result(folder, artifact, report, predictions)
            classifier = Classifier(folder / "model.json", offline=True)
            results = classifier.predict(["invoice request", "parcel request", "crash request"])
            self.assertEqual([row["label"] for row in results], classes)
            self.assertEqual(list(results[0]["probabilities"]), classes)
            with (folder / "predictions.csv").open(newline="") as handle:
                fields = csv.DictReader(handle).fieldnames
            self.assertTrue({f"p_{label}" for label in classes}.issubset(fields))
            self.assertIn(json.dumps(classes), (folder / "report.md").read_text())
            for invalid in [[], [""], [None], "invoice"]:
                with self.assertRaises(ValueError):
                    classifier.predict(invalid)
        artifact["head"]["labels"] = list(reversed(classes))
        with self.assertRaisesRegex(ValueError, "label order"):
            artifact_labels(artifact)

    def test_every_label_needs_enough_independent_groups(self):
        rows = [{"group_id": f"{label}-{i}", "label": label}
                for label, count in [("billing", 6), ("shipping", 6), ("technical", 2)]
                for i in range(count)]
        with self.assertRaisesRegex(ValueError, "Not enough technical"):
            split_groups(rows)

    def test_legacy_credit_debit_predictions_are_unchanged(self):
        classifier = Classifier(ROOT / "artifacts/credit-debit/tfidf/model.json", offline=True)
        texts = ["Account credited with Rs.500", "Account debited by Rs.100"]
        head = classifier.artifact["head"]
        features = transform_tfidf(texts, classifier.metadata)
        debit = torch.sigmoid(features @ torch.tensor(head["weights"], dtype=torch.float64) + head["bias"])
        for result, expected in zip(classifier.predict(texts), debit.tolist()):
            self.assertEqual(result["probabilities"], {"credit": 1 - expected, "debit": expected})

    def test_invalid_saved_head_dimensions_are_rejected(self):
        head = fit_head(torch.eye(3), ["a", "b", "c"], 0.01)
        head["bias"] = [0]
        with self.assertRaisesRegex(ValueError, "do not match"):
            probabilities(torch.eye(3), head)


if __name__ == "__main__":
    unittest.main()
