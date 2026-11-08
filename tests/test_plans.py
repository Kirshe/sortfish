"""Dataset quotas are enforced at the workspace boundary, not just in the UI."""

import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from easy_classifiers.plans import DatasetLimitError, get_plan
from easy_classifiers.workspace import Workspace


def csv_samples(count):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["text", "label"])
    for index in range(count):
        writer.writerow([f"Example {index}\nwith a second line", "billing" if index % 2 else "shipping"])
    return buffer.getvalue()


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_free_accepts_twenty_records_with_multiline_text_and_blank_lines(self):
        workspace = Workspace(self.directory, plan="free")
        dataset = workspace.upload("Twenty examples", "input.csv", csv_samples(20) + "\n\n")
        validated = workspace.validate(dataset["id"], {"text": "text", "label": "label"})
        self.assertEqual(validated["summary"]["messages"], 20)
        self.assertEqual(workspace.create_run(dataset["id"], {})["status"], "queued")
        # The limit applies to each dataset, rather than all samples in the workspace.
        self.assertNotEqual(workspace.upload("Another dataset", "input.csv", csv_samples(20))["id"], dataset["id"])

    def test_twenty_one_records_are_rejected_without_saving_a_dataset(self):
        workspace = Workspace(self.directory, plan="free")
        with self.assertRaises(DatasetLimitError) as failure:
            workspace.upload("Too many", "input.csv", csv_samples(21))
        self.assertEqual(failure.exception.limit, 20)
        self.assertEqual(failure.exception.samples, 21)
        self.assertFalse((self.directory / "datasets").exists())
        with workspace.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM datasets").fetchone()[0], 0)

    def test_saved_larger_datasets_cannot_bypass_validation_or_training_limits(self):
        higher_plan = Workspace(self.directory, plan="pro")
        dataset = higher_plan.upload("Existing dataset", "input.csv", csv_samples(21))
        validated = higher_plan.validate(dataset["id"], {"text": "text", "label": "label"})
        free = Workspace(self.directory, plan="free")
        with self.assertRaises(DatasetLimitError):
            free.validate(dataset["id"], {"text": "text", "label": "label"})
        # Training checks the actual normalized data, even if old metadata understates its size.
        summary = validated["summary"]
        summary["messages"] = 20
        with free.connect() as db:
            db.execute("UPDATE datasets SET summary_json=? WHERE id=?", (json.dumps(summary), dataset["id"]))
        with self.assertRaises(DatasetLimitError):
            free.create_run(dataset["id"], {"plan": "business"})
        self.assertFalse((self.directory / "runs").exists())

    def test_operator_plan_configuration_and_pro_boundary(self):
        with patch.dict(os.environ, {"EASY_CLASSIFIERS_PLAN": "pro"}):
            workspace = Workspace(self.directory)
        self.assertEqual(workspace.plan["sample_limit"], 2000)
        self.assertTrue(workspace.upload("Pro dataset", "input.csv", csv_samples(2000)))
        with self.assertRaises(DatasetLimitError):
            workspace.upload("Too many for Pro", "input.csv", csv_samples(2001))
        self.assertEqual(get_plan("business")["sample_limit"], 20000)
        with self.assertRaisesRegex(ValueError, "EASY_CLASSIFIERS_PLAN"):
            get_plan("not-a-plan")
