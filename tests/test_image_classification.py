"""Folder-labeled ZIPs feed the same image validation and run snapshots as other uploads."""

import tempfile
import unittest
from pathlib import Path

from easy_classifiers.image_data import load_image_examples
from easy_classifiers.image_processing import image_digest
from easy_classifiers.workspace import Workspace
from test_dataset_entry import custom_zip
from test_images import picture


def label_folders():
    return {f"{label}/photo-{index}.PNG": picture(index, category)
            for category, label in enumerate(("plain", "striped")) for index in range(5)}


class ImageClassificationTests(unittest.TestCase):
    def test_folder_names_become_labels_in_the_training_snapshot(self):
        for prefix in ("", "photos/"):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as directory:
                workspace = Workspace(directory)
                photos = label_folders()
                entries = [(prefix + name, data) for name, data in reversed(photos.items())]
                content = custom_zip(entries + [(prefix + "plain/", b""), ("__MACOSX/._photos", b"metadata"),
                                                (prefix + "striped/.DS_Store", b"metadata")])
                dataset = workspace.upload_image_archive("Folder labels", content)
                self.assertEqual(dataset["summary"]["messages_by_label"], {"plain": 5, "striped": 5})
                self.assertEqual(dataset["summary"]["test_messages"], 2)
                run = workspace.create_run(dataset["id"], {})
                rows = load_image_examples(workspace.run_folder(run["id"]) / "data.json")
                self.assertEqual({row["image_sha256"]: row["label"] for row in rows},
                                 {image_digest(data): name.split("/")[0] for name, data in photos.items()})
                self.assertEqual(len({row["group_id"] for row in rows}), 10)

    def test_malformed_folder_datasets_are_rejected_without_partial_upload(self):
        photos = list(label_folders().items())
        cases = [
            ([("loose.png", picture()), *photos], "one folder per label"),
            ([(f"set-{i}/{name}", data) for i, (name, data) in enumerate(photos)], "common folder"),
            ([("plain/readme.txt", "not an image"), *photos], "Use JPEG, PNG, or static WebP"),
            ([("plain/bad.png", "not an image"), *photos], "image is corrupt"),
            ([("plain /extra.png", picture(6)), *photos], "distinct, non-blank names"),
            (photos[:5], "at least two distinct labels"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            for entries, message in cases:
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    workspace.upload_image_archive("Invalid folders", custom_zip(entries))
                self.assertEqual(list((Path(directory) / "datasets").glob("*")), [])

    def test_folder_member_count_enforces_the_free_plan_before_decoding(self):
        entries = [(f"label-{i % 2}/photo-{i}.png", b"not an image") for i in range(21)]
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(directory, plan="free")
            with self.assertRaisesRegex(ValueError, "20 samples"):
                workspace.upload_image_archive("Over plan limit", custom_zip(entries))
            self.assertEqual(list((Path(directory) / "datasets").glob("*")), [])
