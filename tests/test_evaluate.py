import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from easy_classifiers.evaluate import FINEE_PROMPTS, choose_test_file, download_test, evaluate_finee, extract_example, read_examples


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_all_observed_finee_prompt_forms_are_removed(self):
        sms = "SBI: INR 100 credited to your account XX1234."
        for prefix in FINEE_PROMPTS:
            with self.subTest(prefix=prefix):
                row = {"messages": [
                    {"role": "user", "content": prefix + "\n\n" + sms},
                    {"role": "assistant", "content": '{"type":"credit"}'},
                ]}
                self.assertEqual(extract_example(row, 0)["text"], sms)

    def test_chatml_uses_only_message_text_without_gold_annotation(self):
        sms = "Rs.500 credited to A/c XX1234."
        row = {"messages": [
            {"role": "system", "content": "SYSTEM_SENTINEL"},
            {"role": "user", "content": f"Extract financial entities from this message:\n\n{sms}\n\nJSON:"},
            {"role": "assistant", "content": '{"type":"credit","merchant":"GOLD_SENTINEL"}'},
        ]}
        parsed = extract_example(row, 0)
        self.assertEqual(parsed["text"], sms)
        self.assertEqual(parsed["label"], "credit")
        self.assertNotIn("GOLD_SENTINEL", parsed["text"])
        self.assertNotIn("SYSTEM_SENTINEL", parsed["text"])

    def test_short_chatml_wrapper_and_fenced_json(self):
        row = {"messages": [
            {"role": "user", "content": "Extract financial entities from: Rs.50 debited."},
            {"role": "assistant", "content": '```json\n{"type":"DEBIT"}\n```'},
        ]}
        parsed = extract_example(row, 7)
        self.assertEqual(parsed["text"], "Rs.50 debited.")
        self.assertEqual(parsed["label"], "debit")
        self.assertEqual(parsed["source_index"], 7)

    def test_duplicates_and_non_english_text_are_retained(self):
        row = {"id": "same-id", "input": "आपके खाते में पैसे जमा हुए।", "output": {"type": "credit"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            path.write_text("\n".join(json.dumps(value) for value in [row, row, {"input": "OTP", "output": {}}]) + "\n")
            examples, skipped, total = read_examples(path)
        self.assertEqual(total, 3)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["text"], row["input"])
        self.assertEqual(examples[0]["text"], examples[1]["text"])
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["source_index"], 2)

    def test_unrecognized_prompt_is_reported_instead_of_silently_encoded(self):
        row = {"messages": [
            {"role": "user", "content": "Extract financial entities using a new format: SMS"},
            {"role": "assistant", "content": '{"type":"debit"}'},
        ]}
        with self.assertRaisesRegex(ValueError, "unrecognized extraction prompt"):
            extract_example(row, 0)

    def test_download_selects_only_test_and_offline_failure_is_clear(self):
        self.assertEqual(choose_test_file(["instruction/train.jsonl", "instruction/test.jsonl"]), "instruction/test.jsonl")
        with self.assertRaisesRegex(ValueError, "identify one"):
            choose_test_file(["instruction/train.jsonl"])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "not cached"):
                download_test(Path(directory), offline=True)

    def test_evaluation_keeps_duplicates_and_saved_head_unchanged_without_fitting(self):
        model = ROOT / "artifacts/credit-debit/tfidf/model.json"
        original = model.read_bytes()
        rows = [
            {"input": "Rs.50 debited from bank account.", "output": {"type": "debit"}},
            {"input": "Rs.50 debited from bank account.", "output": {"type": "debit"}},
            {"input": "Rs.100 credited to bank account.", "output": {"type": "credit"}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "test.json"
            path.write_text(json.dumps(rows))
            args = Namespace(threads=2, input=path, model=model, cache_dir=root / "cache", offline=True,
                             device="cpu", batch_size=8, dataset_revision="main", out=root / "results")
            with patch("easy_classifiers.pipeline.fit_head", side_effect=AssertionError("Must not fit")):
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluate_finee(args)
            report = json.loads((args.out / "report.json").read_text())
            self.assertEqual(report["total_rows"], 3)
            self.assertEqual(report["evaluated_rows"], 3)
            self.assertEqual(report["skipped_rows"], 0)
            self.assertEqual(report["label_counts"], {"credit": 1, "debit": 2})
            self.assertFalse(report["deduplication"])
            self.assertFalse(report["retrained"])
            self.assertTrue((args.out / "report.md").is_file())
            self.assertTrue((args.out / "incorrect.csv").is_file())
            updated = json.loads(original)
            updated["schema_version"] = 2
            updated["head"].update(kind="binary_logistic", labels=updated["labels"])
            args.model = root / "version2.json"
            args.model.write_text(json.dumps(updated))
            with patch("easy_classifiers.pipeline.fit_head", side_effect=AssertionError("Must not fit")):
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluate_finee(args)
            self.assertEqual(json.loads((args.out / "report.json").read_text())["metrics"], report["metrics"])
        self.assertEqual(model.read_bytes(), original)

    def test_multiclass_model_is_rejected_before_downloading_finee(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            labels = ["billing", "shipping", "technical"]
            path.write_text(json.dumps({"schema_version": 2, "labels": labels,
                                        "head": {"kind": "multinomial_logistic", "labels": labels}}))
            with patch("easy_classifiers.evaluate.download_test", side_effect=AssertionError("Must not download")):
                with self.assertRaisesRegex(ValueError, "requires a classifier with credit/debit"):
                    evaluate_finee(Namespace(threads=2, model=path))
