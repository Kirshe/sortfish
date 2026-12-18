"""Offline correctness checks; tiny random encoder weights are test fixtures only."""

import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from easy_classifiers.data import load_examples, split_groups, validation_folds
from easy_classifiers.features import FrozenEncoder, fit_tfidf, transform_tfidf
from easy_classifiers.linear import fit_head, metrics, probabilities
from easy_classifiers.pipeline import predict, save_result, split_manifest, train, train_one


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["credit", "debit"]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rows = load_examples(ROOT / "data/processed/credit-debit.csv")

    def test_holdout_and_validation_keep_variants_together(self):
        training, test = split_groups(self.rows)
        self.assertEqual((len(training), len(test)), (75, 24))
        self.assertEqual(split_groups(self.rows), (training, test))
        partitions = [(self.rows, training, test)]
        train_rows = [self.rows[i] for i in training]
        partitions.extend((train_rows, a, b) for a, b in validation_folds(train_rows))
        for rows, a, b in partitions:
            self.assertFalse({rows[i]["group_id"] for i in a} & {rows[i]["group_id"] for i in b})
            self.assertEqual(set(a) | set(b), set(range(len(rows))))
            for indices in (a, b):
                self.assertEqual({rows[i]["label"] for i in indices}, set(LABELS))

    def test_invalid_group_labels_and_insufficient_groups_fail(self):
        rows = [dict(row) for row in self.rows]
        rows[1]["group_id"] = rows[0]["group_id"]
        rows[1]["label"] = "credit" if rows[0]["label"] == "debit" else "debit"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            split_groups(rows)
        with self.assertRaisesRegex(ValueError, "Not enough"):
            split_groups([self.rows[0]])

    def test_missing_csv_values_are_reported_as_validation_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text("id,text,label,group_id\none,bank credited,credit\n")
            with self.assertRaisesRegex(ValueError, "missing or empty"):
                load_examples(path)

    def test_logistic_head_learns_and_json_reload_preserves_predictions(self):
        x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
        head = fit_head(x, ["credit", "credit", "debit", "debit"], 0.01)
        scores = probabilities(x, head)
        self.assertEqual(metrics(["credit", "credit", "debit", "debit"], scores)["accuracy"], 1.0)
        self.assertEqual(scores, probabilities(x, json.loads(json.dumps(head))))
        self.assertTrue(all(abs(sum(row) - 1) < 1e-12 for row in scores))

    def test_tfidf_does_not_learn_vocabulary_from_new_text(self):
        config = fit_tfidf(["account credited", "account debited"])
        self.assertNotIn("sentinel", config["vocabulary"])
        x = transform_tfidf(["sentinel"], config)
        self.assertEqual(x.abs().sum().item(), 0)

    def test_test_labels_and_words_cannot_influence_trained_head(self):
        training, test = split_groups(self.rows)
        a, _, _ = train_one("tfidf", self.rows, training, test)
        changed = [dict(row) for row in self.rows]
        for i in test:
            changed[i]["label"] = "credit" if changed[i]["label"] == "debit" else "debit"
            changed[i]["text"] = "sentinel " + changed[i]["text"]
        b, _, _ = train_one("tfidf", changed, training, test)
        self.assertEqual(a["head"], b["head"])
        self.assertEqual(a["features"], b["features"])
        self.assertNotIn("sentinel", a["features"]["vocabulary"])

    def test_text_validation_selects_lower_group_log_loss_over_higher_macro_f1(self):
        generator = torch.Generator().manual_seed(0)
        count, dimension = 10, 12
        labels = [index % 2 for index in range(count)]
        direction = torch.randn(dimension, generator=generator)
        features = torch.randn(count, dimension, generator=generator)
        features[torch.tensor(labels) == 0] -= 0.5 * direction
        features[torch.tensor(labels) == 1] += 0.5 * direction
        features = torch.cat([features, torch.randn(2, dimension, generator=generator)])
        classes = ["a" if label == 0 else "b" for label in labels] + ["a", "b"]
        rows = [{"id": str(i), "group_id": str(i), "label": classes[i], "text": str(i)}
                for i in range(count + 2)]
        fixed = {str(index): features[index] for index in range(count + 2)}

        class FixedTextEncoder:
            metadata = {"kind": "fixed-test-encoder"}

            def cached_encode(self, texts, batch_size=8):
                return torch.stack([fixed[text] for text in texts])

        artifact, report, _ = train_one("modernbert", rows, list(range(count)),
                                        [count, count + 1], FixedTextEncoder())
        selected = next(row for row in report["validation"] if row["l2"] == report["selected_l2"])
        self.assertEqual(report["selected_l2"], 0.01)
        self.assertEqual(selected["mean_seed_log_loss"],
                         min(row["mean_seed_log_loss"] for row in report["validation"]))
        self.assertGreater(max(row["mean_seed_macro_f1"] for row in report["validation"]),
                           selected["mean_seed_macro_f1"])
        self.assertTrue(all("fold_seed_log_loss" in row for row in report["validation"]))
        self.assertEqual(artifact["head"]["l2"], 0.01)

    def test_existing_different_split_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            manifest, _, _ = split_manifest(self.rows, 42, 0.2)
            (folder / "split.json").write_text(json.dumps(manifest))
            args = Namespace(threads=2, csv=ROOT / "data/processed/credit-debit.csv",
                             seed=43, test_fraction=0.2, out=folder)
            with self.assertRaisesRegex(ValueError, "different dataset/split"):
                train(args)
            self.assertEqual(json.loads((folder / "split.json").read_text()), manifest)


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        cls.model_dir = cls.folder / "tiny-random-test-encoder"
        vocabulary = {word: i for i, word in enumerate([
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "bank", "credited", "debited", "account",
        ])}
        tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
        )
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]",
                                      unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")
        fast.save_pretrained(cls.model_dir)
        torch.manual_seed(123)
        model = ModernBertModel(ModernBertConfig(
            vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=64,
            local_attention=8, pad_token_id=0, cls_token_id=2, sep_token_id=3,
            bos_token_id=2, eos_token_id=3,
        ))
        model.save_pretrained(cls.model_dir)
        cls.encoder = FrozenEncoder(str(cls.model_dir), cache_dir=cls.folder / "cache", offline=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_encoder_is_frozen_and_padding_does_not_change_embedding(self):
        encoder = self.encoder
        before = {name: value.clone() for name, value in encoder.model.state_dict().items()}
        texts = ["bank credited", "account debited bank account"]
        together = encoder.encode(texts)
        separately = torch.cat([encoder.encode([text]) for text in texts])
        self.assertTrue(torch.allclose(together, separately, atol=1e-5))
        self.assertTrue(torch.allclose(together.norm(dim=1), torch.ones(2), atol=1e-6))
        fit_head(together, ["credit", "debit"], 0.01)
        self.assertFalse(any(parameter.requires_grad for parameter in encoder.model.parameters()))
        self.assertFalse(encoder.model.training)
        for name, value in encoder.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_overlong_input_fails_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "token limit"):
            self.encoder.encode(["bank " * 65])

    def test_embedding_cache_is_sensitive_to_text_and_order(self):
        original = ["bank credited", "bank debited"]
        x = self.encoder.cached_encode(original)
        self.assertTrue(torch.equal(x, self.encoder.cached_encode(original)))
        y = self.encoder.cached_encode(list(reversed(original)))
        self.assertTrue(torch.allclose(y, x.flip(0)))
        self.assertGreaterEqual(len(list((self.folder / "cache/embeddings").glob("*.pt"))), 2)

    def test_changed_encoder_metadata_is_rejected(self):
        changed = {**self.encoder.metadata, "pooling": "mean"}
        with self.assertRaisesRegex(ValueError, "differs"):
            FrozenEncoder(str(self.model_dir), cache_dir=self.folder / "cache", offline=True, expected=changed)

    def test_local_encoder_training_report_and_prediction_roundtrip(self):
        rows = [{"id": f"{label}-{i}", "group_id": f"{label}-{i}", "label": label,
                 "text": "bank credited" if label == "credit" else "bank debited"}
                for label in LABELS for i in range(6)]
        training, test = split_groups(rows)
        artifact, report, predictions = train_one("modernbert", rows, training, test, self.encoder)
        folder = self.folder / "output"
        save_result(folder, artifact, report, predictions)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            predict(Namespace(threads=2, model=folder / "model.json", text=["bank credited"],
                              cache_dir=self.folder / "cache", offline=True, device="cpu", batch_size=8))
        result = json.loads(output.getvalue())[0]
        self.assertEqual(result["label"], "credit")
        self.assertEqual(set(result["probabilities"]), set(LABELS))
        self.assertTrue((folder / "report.md").is_file())
        self.assertTrue((folder / "predictions.csv").is_file())
        self.assertEqual(report["test"]["seed_groups"], 4)

    def test_multiclass_frozen_encoder_training_and_reload(self):
        from easy_classifiers.classifier import Classifier

        texts = {"billing": "bank credited", "shipping": "account debited", "technical": "bank account bank"}
        rows = [{"id": f"{label}-{i}", "group_id": f"{label}-{i}", "label": label, "text": text}
                for label, text in texts.items() for i in range(6)]
        training, test = split_groups(rows)
        artifact, report, predictions = train_one("modernbert", rows, training, test, self.encoder)
        folder = self.folder / "multiclass-output"
        save_result(folder, artifact, report, predictions)
        classifier = Classifier(folder / "model.json", cache_dir=self.folder / "cache", offline=True)
        result = classifier.predict(list(texts.values()))
        self.assertEqual([row["label"] for row in result], list(texts))
        self.assertEqual(report["message_metrics"]["accuracy"], 1)
        self.assertFalse(any(parameter.requires_grad for parameter in classifier.encoder.model.parameters()))


if __name__ == "__main__":
    unittest.main()
