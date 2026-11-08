"""Exported bundles run without importing the training application."""

import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from easy_classifiers.classifier import Classifier
from easy_classifiers.exports import build_bundle
from easy_classifiers.linear import fit_head
import test_pipeline as pipeline_fixtures


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pipeline_fixtures.EncoderTests.setUpClass()
        cls.encoder = pipeline_fixtures.EncoderTests.encoder

    @classmethod
    def tearDownClass(cls):
        pipeline_fixtures.EncoderTests.tearDownClass()

    def roundtrip(self, labels):
        texts = ["bank credited", "account debited", "bank account", "credited credited"][:len(labels)]
        head = fit_head(self.encoder.encode(texts), labels, .01)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            artifact = {"schema_version": 2, "labels": sorted(labels), "features": self.encoder.metadata, "head": head}
            (folder / "model.json").write_text(json.dumps(artifact))
            source = Classifier(folder / "model.json", offline=True)
            varied = ["bank", "account debited bank account", "credited"]
            expected = source.predict(varied)
            for format in ["python", "onnx"]:
                with self.subTest(format=format, labels=labels):
                    archive_path = build_bundle(folder, folder / "cache", format)
                    self.assertEqual(archive_path, build_bundle(folder, folder / "cache", format))
                    extracted = folder / format
                    with zipfile.ZipFile(archive_path) as archive:
                        archive.extractall(extracted)
                    spec = importlib.util.spec_from_file_location("standalone_classifier", extracted / "classifier.py")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    exported = module.Classifier(extracted)
                    for batch_size in [1, 3]:
                        actual = exported.predict(varied, batch_size=batch_size)
                        self.assertEqual([row["label"] for row in actual], [row["label"] for row in expected])
                        np.testing.assert_allclose([list(row["probabilities"].values()) for row in actual],
                                                   [list(row["probabilities"].values()) for row in expected], atol=1e-5, rtol=1e-4)
                    with self.assertRaisesRegex(ValueError, "token limit"):
                        exported.predict(["bank " * 80])
                    for invalid in [[], [None], [" "], "bank"]:
                        with self.assertRaises(ValueError):
                            exported.predict(invalid)
                    self.assertTrue((extracted / "predict.py").is_file())
                    if format == "onnx":
                        self.assertNotIn("torch", (extracted / "requirements.txt").read_text().lower())
                        self.assertTrue((extracted / "classifier.onnx").is_file())
                        self.assertFalse((extracted / "encoder").exists())

    def test_binary_bundle_predictions_match_original(self):
        self.roundtrip(["credit", "debit"])

    def test_multiclass_bundle_predictions_match_original(self):
        self.roundtrip(["billing", "shipping", "technical"])
