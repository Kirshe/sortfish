"""Manual text and ZIP image imports share normal validation and plan enforcement."""

import asyncio
import csv
import io
import json
import stat
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import httpx

from easy_classifiers.data import load_examples
from easy_classifiers.image_data import load_image_examples
from easy_classifiers.web import create_app
from easy_classifiers.workspace import Workspace
from test_images import picture


def text_samples():
    return [{"text": f'{label} example {i}, with "quotes"\nand a second line', "label": label}
            for label in ("billing", "shipping") for i in range(4)]


def image_zip(count=8, nested=False, label_column="label"):
    buffer = io.BytesIO()
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest)
    writer.writerow(["filename", label_column, "group_id"])
    prefix = "dataset/" if nested else ""
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index in range(count):
            label = "cat" if index < count // 2 else "dog"
            name = f"images/{index}.png"
            writer.writerow([name, label, f"subject-{index}"])
            archive.writestr(prefix + name, picture(index, index % 2))
        archive.writestr(prefix + "labels.csv", "\ufeff" + manifest.getvalue())
    return buffer.getvalue()


def custom_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return buffer.getvalue()


class DatasetEntryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def assert_no_datasets(self):
        with self.workspace.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM datasets").fetchone()[0], 0)
        folder = self.root / "datasets"
        self.assertFalse(folder.exists() and list(folder.iterdir()))

    def test_manual_text_preserves_csv_characters_groups_and_training_snapshots(self):
        examples = text_samples()
        examples.append(dict(examples[0]))
        examples[1]["group_id"] = "related-example"
        dataset = self.workspace.upload_text_examples("Manual routing", examples)
        self.assertEqual(dataset["summary"]["messages"], 9)
        self.assertEqual(dataset["summary"]["seed_groups"], 8)
        folder = self.workspace.dataset_folder(dataset["id"])
        rows = load_examples(folder / "data.csv")
        self.assertEqual([row["text"] for row in rows], [row["text"] for row in examples])
        self.assertEqual(rows[0]["group_id"], rows[-1]["group_id"])
        self.assertEqual(rows[1]["group_id"], "related-example")
        run = self.workspace.create_run(dataset["id"], {})
        self.assertEqual(load_examples(self.workspace.run_folder(run["id"]) / "data.csv"), rows)

    def test_invalid_manual_text_rolls_back_and_cannot_exceed_plan(self):
        for examples in ([], [None], [{"text": "", "label": "cat"}], text_samples()[:4], text_samples()[:2] + text_samples()[4:6]):
            with self.subTest(examples=examples), self.assertRaises(ValueError):
                self.workspace.upload_text_examples("Invalid", examples)
            self.assert_no_datasets()
        with self.assertRaisesRegex(ValueError, "20 samples"):
            self.workspace.upload_text_examples("Over limit", text_samples() * 3)
        self.assert_no_datasets()

    def test_zip_root_and_nested_csv_accept_label_or_class_columns(self):
        for nested, label_column in ((False, "label"), (True, "class")):
            with self.subTest(nested=nested, label_column=label_column):
                dataset = self.workspace.upload_image_archive("ZIP photos", image_zip(nested=nested, label_column=label_column))
                self.assertEqual(dataset["input_type"], "image")
                self.assertEqual(dataset["summary"]["labels"], ["cat", "dog"])
                self.assertEqual(dataset["summary"]["messages"], 8)
                run = self.workspace.create_run(dataset["id"], {})
                rows = load_image_examples(self.workspace.run_folder(run["id"]) / "data.json")
                self.assertEqual(len(rows), 8)
                self.assertEqual(len({row["group_id"] for row in rows}), 8)

    def test_zip_bad_manifests_and_missing_images_are_atomic(self):
        cases = [b"not a ZIP", custom_zip([]),
                 custom_zip([("one.csv", "filename,label\na.png,cat"), ("two.csv", "filename,label")]),
                 custom_zip([("labels.csv", "image,label\na.png,cat")]),
                 custom_zip([("labels.csv", "filename,label\nmissing.png,cat")]),
                 custom_zip([("labels.csv", "filename,label\na.png,cat\na.png,cat"), ("a.png", picture())]),
                 custom_zip([("labels.csv", "filename,label\na.png,cat"), ("a.png", b"corrupt")]),
                 custom_zip([("labels.csv", b"\xff\xfe\x00")])]
        for content in cases:
            with self.subTest(size=len(content)), self.assertRaises(ValueError):
                self.workspace.upload_image_archive("Invalid ZIP", content)
            self.assert_no_datasets()

    def test_zip_paths_links_duplicates_and_expansion_limits_are_rejected(self):
        for path in ("../escape.png", "/absolute.png", "C:/drive.png", "images\\escape.png", "images/../escape.png"):
            content = custom_zip([("labels.csv", "filename,label\na.png,cat"), (path, picture())])
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "relative paths"):
                self.workspace.upload_image_archive("Unsafe", content)
        link = zipfile.ZipInfo("image.png")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaisesRegex(ValueError, "links"):
            self.workspace.upload_image_archive("Links", custom_zip([("labels.csv", "filename,label\nimage.png,cat"), (link, "../target")]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            duplicate = custom_zip([("labels.csv", "filename,label"), ("labels.csv", "filename,label")])
        with self.assertRaisesRegex(ValueError, "duplicate filename"):
            self.workspace.upload_image_archive("Duplicate", duplicate)
        compressed = custom_zip([("labels.csv", "filename,label"), ("unlisted.bin", b"x" * 5000)])
        with patch("easy_classifiers.image_archives.MAX_REQUEST_BYTES", 1000), self.assertRaisesRegex(ValueError, "expand"):
            self.workspace.upload_image_archive("Expansion", compressed)
        with patch("easy_classifiers.image_archives.MAX_IMAGE_BYTES", 100), self.assertRaisesRegex(ValueError, "5 MiB"):
            self.workspace.upload_image_archive("Large file", image_zip())
        with self.assertRaisesRegex(ValueError, "20 samples"):
            self.workspace.upload_image_archive("Too many", image_zip(count=21))
        self.assert_no_datasets()


class DatasetEntryWebTests(unittest.IsolatedAsyncioTestCase):
    async def test_manual_and_zip_routes_validate_and_require_workspace_auth(self):
        async def heartbeat():
            while True:
                await asyncio.sleep(.01)
        timer = asyncio.create_task(heartbeat())
        try:
            with tempfile.TemporaryDirectory() as directory:
                token = "placeholder-workspace-token-for-dataset-entry"
                app = create_app(directory, start_worker=False, admin_token=token)
                headers = {"Authorization": "Bearer " + token}
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test") as client:
                    for route in ("/api/datasets/text", "/api/datasets/images/zip"):
                        self.assertEqual((await client.post(route, json={})).status_code, 401)
                    manual = await client.post("/api/datasets/text", headers=headers, json={"name": "By hand", "examples": text_samples()})
                    self.assertEqual(manual.status_code, 201, manual.text)
                    self.assertEqual(manual.json()["summary"]["messages"], 8)
                    imported = await client.post("/api/datasets/images/zip", headers=headers, data={"name": "ZIP"}, files={"archive": ("../dataset.zip", image_zip(), "application/zip")})
                    self.assertEqual(imported.status_code, 201, imported.text)
                    self.assertEqual(imported.json()["summary"]["messages"], 8)
                    self.assertEqual((await client.get(imported.json()["preview"][0]["url"], headers=headers)).status_code, 200)
                    quota = await client.post("/api/datasets/text", headers=headers, json={"name": "Over", "examples": text_samples() * 3, "plan": "business"})
                    self.assertEqual(quota.status_code, 422)
                    self.assertEqual(quota.json()["code"], "dataset_limit_exceeded")
                    bad = await client.post("/api/datasets/images/zip", headers=headers, data={"name": "Bad"}, files={"archive": ("bad.zip", b"bad")})
                    self.assertEqual(bad.status_code, 422)
                    many = await client.post("/api/datasets/images/zip", headers=headers, data={"name": "Many"}, files=[("archive", ("a.zip", image_zip())), ("archive", ("b.zip", image_zip()))])
                    self.assertEqual(many.status_code, 422)
        finally:
            timer.cancel()
