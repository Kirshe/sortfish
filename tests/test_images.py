"""Image workflow and portable inference checks with a tiny local vision fixture."""

import asyncio
import importlib.util
import io
import json
import os
import subprocess
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Dinov2Config, Dinov2Model

from easy_classifiers.classifier import Classifier
from easy_classifiers.data import fingerprint, split_groups
from easy_classifiers.exports import build_bundle
from easy_classifiers.image_data import load_image_examples
from easy_classifiers.image_features import FrozenImageEncoder
from easy_classifiers.image_processing import (
    CENTER_CROP_PREPROCESSING, PREPROCESSING, decode_image, image_digest, preprocess_image, processed_image,
)
from easy_classifiers.linear import probabilities
from easy_classifiers.pipeline import save_result, train_one
from easy_classifiers.web import create_app
from easy_classifiers.web_worker import execute_run
from easy_classifiers.workspace import Workspace


def picture(index=0, label=0, mode="RGB", size=(300, 240)):
    image = Image.new("RGB", size, (180 + index, 30, 20) if label == 0 else (20, 30, 180 + index))
    ImageDraw.Draw(image).rectangle((30 + index, 40, 80 + index, 100), fill=(10, 200, 40 + index))
    image = image.convert(mode)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def edge_picture(index, label):
    image = Image.new("RGB", (448, 224), (118, 118, 118))
    color = (180 + index, 30, 20) if label == 0 else (20, 30, 180 + index)
    ImageDraw.Draw(image).rectangle((0, 0, 119, 223), fill=color)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class ImageFixtures:
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.model_dir = cls.root / "tiny-vision"
        torch.manual_seed(25)
        Dinov2Model(Dinov2Config(hidden_size=24, num_hidden_layers=1, num_attention_heads=3,
                                 intermediate_size=48, image_size=224, patch_size=14)).save_pretrained(cls.model_dir)
        cls.encoder = FrozenImageEncoder(str(cls.model_dir), cache_dir=cls.root / "cache", offline=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()


class ImageTests(ImageFixtures, unittest.TestCase):
    def test_two_classes_are_accepted_and_one_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            images = [picture(i, j) for j in range(2) for i in range(3)]
            manifest = [{"label": label} for label in ("cat", "dog") for _ in range(3)]
            dataset = workspace.upload_images("Two classes", images, manifest)
            self.assertEqual(dataset["summary"]["labels"], ["cat", "dog"])
            self.assertEqual(dataset["summary"]["messages_by_label"], {"cat": 3, "dog": 3})
            with self.assertRaisesRegex(ValueError, "at least two distinct labels"):
                workspace.upload_images("One class", images[:3], [{"label": "cat"}] * 3)

    def test_preprocessing_color_orientation_duplicates_and_bad_inputs(self):
        self.assertEqual(preprocess_image(picture()).shape, (3, 224, 224))
        self.assertEqual(preprocess_image(picture(mode="L")).dtype, np.float32)
        self.assertTrue(np.isfinite(preprocess_image(picture(mode="RGBA"))).all())
        transparent = Image.new("RGBA", (10, 20), (0, 0, 0, 0))
        content = io.BytesIO()
        transparent.save(content, format="PNG")
        self.assertEqual(decode_image(content.getvalue()).getpixel((0, 0)), (255, 255, 255))
        source = Image.new("RGB", (20, 30), "red")
        exif = source.getexif()
        exif[274] = 6
        oriented = io.BytesIO()
        source.save(oriented, format="JPEG", exif=exif)
        self.assertEqual(decode_image(oriented.getvalue()).size, (30, 20))
        again = io.BytesIO()
        decode_image(picture()).save(again, format="PNG", compress_level=0)
        self.assertEqual(image_digest(picture()), image_digest(again.getvalue()))
        for invalid in (b"not an image", b"", b"a" * (5 * 1024 * 1024 + 1)):
            with self.assertRaises(ValueError):
                preprocess_image(invalid)
        too_large = io.BytesIO()
        Image.new("1", (4001, 4000)).save(too_large, format="PNG")
        with self.assertRaisesRegex(ValueError, "megapixels"):
            decode_image(too_large.getvalue())
        animated = io.BytesIO()
        Image.new("RGB", (10, 10), "red").save(animated, format="PNG", save_all=True,
                                                       append_images=[Image.new("RGB", (10, 10), "blue")])
        with self.assertRaisesRegex(ValueError, "static"):
            decode_image(animated.getvalue())
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            decode_image(picture(size=(1, 1000)))

    def test_full_frame_keeps_off_center_subjects_without_stretching(self):
        landscape = Image.new("RGB", (448, 224), "blue")
        ImageDraw.Draw(landscape).rectangle((0, 64, 63, 159), fill="red")
        for image, subject, background, padding in (
            (landscape, (12, 112), (40, 112), (12, 40)),
            (landscape.transpose(Image.Transpose.TRANSPOSE), (112, 12), (112, 40), (40, 12)),
            (landscape.crop((0, 0, 224, 224)), (12, 112), (80, 112), None),
        ):
            with self.subTest(size=image.size):
                content = io.BytesIO()
                image.save(content, format="PNG")
                preview = processed_image(content.getvalue())
                self.assertEqual(preview.size, (224, 224))
                self.assertEqual(preview.getpixel(subject), (255, 0, 0))
                self.assertEqual(preview.getpixel(background), (0, 0, 255))
                if padding is not None:
                    self.assertEqual(preview.getpixel(padding), tuple(PREPROCESSING["padding_rgb"]))
                    x, y = padding
                    np.testing.assert_allclose(preprocess_image(content.getvalue())[:, y, x], 0, atol=0.01)

    def test_legacy_crop_matches_reference_processor(self):
        from transformers import BitImageProcessor
        config = CENTER_CROP_PREPROCESSING
        processor = BitImageProcessor(size={"shortest_edge": 256}, crop_size={"height": 224, "width": 224},
                                      image_mean=config["mean"], image_std=config["std"])
        for size in ((300, 240), (251, 333), (224, 224)):
            content = picture(size=size)
            expected = processor(images=decode_image(content), return_tensors="np")["pixel_values"][0]
            np.testing.assert_allclose(preprocess_image(content, config), expected, atol=1e-6)

    def test_image_validation_selects_candidate_with_lowest_group_log_loss(self):
        rows = [{"id": f"{label}-{i}", "group_id": f"{label}-{i}", "label": label, "image": picture(i, j)}
                for j, label in enumerate(("red", "blue")) for i in range(5)]
        train, test = split_groups(rows)
        artifact, report, _ = train_one("dinov2", rows, train, test, self.encoder)
        version = artifact["features"]["preprocessing"]["version"]
        self.assertEqual(version, 1)
        candidates = [row for row in report["validation"] if row["preprocessing_version"] == version]
        selected = next(row for row in candidates if row["l2"] == report["selected_l2"])
        expected = min(candidates, key=lambda row: (row["mean_seed_log_loss"], -row["mean_seed_macro_f1"]))
        self.assertEqual(selected["l2"], expected["l2"])
        self.assertLess(selected["mean_seed_log_loss"], candidates[0]["mean_seed_log_loss"])

    def test_image_log_loss_selection_can_override_higher_validation_macro_f1(self):
        generator = torch.Generator().manual_seed(0)
        count, dimension = 10, 12
        labels = [index % 2 for index in range(count)]
        direction = torch.randn(dimension, generator=generator)
        features = torch.randn(count, dimension, generator=generator)
        features[torch.tensor(labels) == 0] -= 0.5 * direction
        features[torch.tensor(labels) == 1] += 0.5 * direction
        features = torch.cat([features, torch.randn(2, dimension, generator=generator)])
        classes = ["a" if label == 0 else "b" for label in labels] + ["a", "b"]
        rows = [{"id": str(i), "group_id": str(i), "label": classes[i], "image": i} for i in range(count + 2)]
        fixed = {index: features[index] for index in range(count + 2)}

        class FixedEncoder:
            def __init__(self, config=CENTER_CROP_PREPROCESSING):
                self.metadata = {"kind": "dinov2", "preprocessing": config}

            def with_preprocessing(self, config):
                return FixedEncoder(config)

            def cached_encode(self, images, batch_size=8):
                return torch.stack([fixed[image] for image in images])

        artifact, report, _ = train_one("dinov2", rows, list(range(count)), [count, count + 1], FixedEncoder())
        candidates = [row for row in report["validation"] if row["preprocessing_version"] == 1]
        self.assertGreater(max(row["mean_seed_macro_f1"] for row in candidates),
                           next(row["mean_seed_macro_f1"] for row in candidates
                                if row["l2"] == report["selected_l2"]))
        self.assertEqual(report["selected_l2"], 0.01)
        self.assertEqual(artifact["features"]["preprocessing"]["version"], 1)

    def test_frozen_embeddings_and_cache_identity(self):
        before = {name: value.clone() for name, value in self.encoder.model.state_dict().items()}
        images = [picture(), picture(1, 1)]
        together = self.encoder.cached_encode(images)
        self.assertTrue(torch.equal(together, self.encoder.cached_encode(images)))
        self.assertTrue(torch.allclose(together.flip(0), self.encoder.cached_encode(images[::-1]), atol=1e-6))
        legacy = self.encoder.with_preprocessing(CENTER_CROP_PREPROCESSING)
        legacy_features = legacy.cached_encode(images)
        self.assertTrue(torch.allclose(legacy_features, legacy.encode(images), atol=1e-6))
        self.assertFalse(torch.allclose(together, legacy_features))
        np.testing.assert_allclose(together.norm(dim=1), np.ones(2), atol=1e-6)
        self.assertFalse(any(value.requires_grad for value in self.encoder.model.parameters()))
        for name, value in self.encoder.model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))

    def test_binary_and_multiclass_training_holdout_and_complete_exports(self):
        for labels, make_picture in ((("left", "right"), picture), (("a", "b", "c"), picture),
                                     (("left", "right"), edge_picture)):
            with self.subTest(labels=labels, subject=make_picture.__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                workspace = Workspace(root / "workspace")
                images = [make_picture(i + j * 6, j % 2) for j in range(len(labels)) for i in range(5)]
                manifest = [{"label": label} for label in labels for _ in range(5)]
                dataset = workspace.upload_images("Image fixture", images, manifest)
                run = workspace.create_run(dataset["id"], {"offline": True})
                folder = workspace.run_folder(run["id"])
                rows = load_image_examples(folder / "data.json")
                train, test = split_groups(rows)
                before = {name: value.clone() for name, value in self.encoder.model.state_dict().items()}
                artifact, report, predictions = train_one("dinov2", rows, train, test, self.encoder)
                config = artifact["features"]["preprocessing"]
                if make_picture is edge_picture:
                    self.assertEqual(config, PREPROCESSING)
                    self.assertEqual(report["seed_metrics"]["accuracy"], 1.0)
                elif len(labels) == 2:
                    self.assertEqual(config, CENTER_CROP_PREPROCESSING)
                changed = [dict(row) for row in rows]
                for index in test:
                    changed[index]["label"] = labels[(labels.index(changed[index]["label"]) + 1) % len(labels)]
                other, other_report, _ = train_one("dinov2", changed, train, test, self.encoder)
                self.assertEqual(artifact["features"], other["features"])
                self.assertEqual(artifact["head"], other["head"])
                self.assertEqual(report["validation"], other_report["validation"])
                for name, value in self.encoder.model.state_dict().items():
                    self.assertTrue(torch.equal(before[name], value))
                save_result(folder, artifact, report, predictions)
                self.assertNotIn(str(folder), (folder / "report.json").read_text())
                self.assertEqual(fingerprint(rows), fingerprint([{**row, "image": "/other/path"} for row in rows]))
                source = Classifier(folder / "model.json", offline=True)
                varied = [picture(mode="RGBA"), picture(2, 1, mode="L"), picture(3, size=(240, 310))]
                expected = source.predict(varied)
                selected_encoder = self.encoder.with_preprocessing(config)
                self.assertEqual([list(row["probabilities"].values()) for row in expected],
                                 probabilities(selected_encoder.encode(varied), artifact["head"]))
                for format in ("python", "onnx"):
                    extracted = root / format
                    with zipfile.ZipFile(build_bundle(folder, root / "cache", format)) as archive:
                        self.assertFalse(any(name.startswith("images/") for name in archive.namelist()))
                        archive.extractall(extracted)
                    spec = importlib.util.spec_from_file_location("standalone_image", extracted / "classifier.py")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    exported = module.Classifier(extracted)
                    for count in (1, 3):
                        actual = exported.predict(varied, batch_size=count)
                        self.assertEqual([row["label"] for row in expected], [row["label"] for row in actual])
                        np.testing.assert_allclose([list(row["probabilities"].values()) for row in expected],
                                                   [list(row["probabilities"].values()) for row in actual], atol=1e-5, rtol=1e-4)
                    if format == "onnx":
                        self.assertNotIn("torch", (extracted / "requirements.txt").read_text())
                    code = (f"import sys, runpy, importlib.util; sys.path.insert(0, {str(extracted)!r}); "
                            "assert importlib.util.find_spec('easy_classifiers') is None; "
                            f"runpy.run_path({str(extracted / 'predict.py')!r}, run_name='__main__')")
                    result = subprocess.run([sys.executable, "-I", "-c", code], cwd=extracted,
                                            env={**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"},
                                            capture_output=True, text=True, timeout=90)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(json.loads(result.stdout)[0]["label"], labels)

    def test_invalid_datasets_are_atomic_and_quotas_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            cases = [([picture(), picture()], [{"label": "a"}, {"label": "b"}]),
                     ([picture(), b"bad"], [{"label": "a"}, {"label": "b"}]),
                     ([picture(), picture(1)], [{"label": "a"}, {"label": "b"}])]
            for images, manifest in cases:
                with self.assertRaises(ValueError):
                    workspace.upload_images("Invalid", images, manifest)
                self.assertEqual(list((Path(directory) / "datasets").iterdir()), [])
            with self.assertRaisesRegex(ValueError, "20 samples"):
                workspace.upload_images("Too many", [picture()] * 21, [{"label": "a"}] * 21)

    def test_existing_workspace_migration_and_image_snapshot_plan_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with sqlite3.connect(root / "workspace.sqlite3") as db:
                db.execute("CREATE TABLE datasets (id TEXT PRIMARY KEY,name TEXT NOT NULL,filename TEXT NOT NULL,created_at TEXT NOT NULL,columns_json TEXT NOT NULL,summary_json TEXT)")
                db.execute("INSERT INTO datasets VALUES ('old','Old dataset','old.csv','2026-01-01','[\"text\",\"label\"]',NULL)")
            folder = root / "datasets" / "old"
            folder.mkdir(parents=True)
            (folder / "raw.csv").write_text("text,label\nExisting text,original\n")
            workspace = Workspace(root)
            self.assertEqual(workspace.dataset("old")["input_type"], "text")
            self.assertEqual(workspace.dataset("old")["preview"][0]["text"], "Existing text")
            images = [picture(i, j) for j in range(2) for i in range(10)]
            manifest = [{"label": str(j)} for j in range(2) for _ in range(10)]
            dataset = workspace.upload_images("Twenty images", images, manifest)
            self.assertEqual(dataset["summary"]["messages"], 20)
            # Apply a lower operator quota to a readable saved dataset.
            workspace.plan = {**workspace.plan, "sample_limit": 10}
            self.assertEqual(workspace.dataset(dataset["id"])["summary"]["messages"], 20)
            with self.assertRaisesRegex(ValueError, "10 samples"):
                workspace.validate(dataset["id"], {})
            with self.assertRaisesRegex(ValueError, "10 samples"):
                workspace.create_run(dataset["id"], {})


class ImageWebTests(ImageFixtures, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def heartbeat():
            while True:
                await asyncio.sleep(0.01)
        self.heartbeat = asyncio.create_task(heartbeat())

    async def asyncTearDown(self):
        self.heartbeat.cancel()

    async def test_image_authentication_streaming_limits_and_rejected_upload_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            token = "test-workspace-image-access-token-placeholder"
            app = create_app(directory, start_worker=False, admin_token=token)
            headers = {"Authorization": "Bearer " + token}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test") as client:
                response = await client.post("/api/datasets/images", content=b"malformed")
                self.assertEqual(response.status_code, 401)
                self.assertEqual((await client.get("/api/datasets/unknown/images/image-1")).status_code, 401)
                manifest = [{"label": str(j)} for j in range(2) for _ in range(5)]
                files = [("images", ("photo.png", picture(i, j))) for j in range(2) for i in range(5)]
                fields = {"name": "Limits", "manifest": json.dumps(manifest)}
                with patch("easy_classifiers.image_uploads.MAX_IMAGE_BYTES", 100):
                    self.assertEqual((await client.post("/api/datasets/images", headers=headers, data=fields, files=files)).status_code, 413)
                with patch("easy_classifiers.image_uploads.MAX_REQUEST_BYTES", 100):
                    self.assertEqual((await client.post("/api/datasets/images", headers=headers, data=fields, files=files)).status_code, 413)
                malformed = await client.post("/api/datasets/images", headers={**headers, "Content-Type": "multipart/form-data"}, content=b"bad")
                self.assertEqual(malformed.status_code, 422)
                corrupt = await client.post("/api/datasets/images", headers=headers, data={"name": "Bad", "manifest": '[{"label":"a"}]'}, files={"images": ("bad.png", b"bad")})
                self.assertEqual(corrupt.status_code, 422)
                quota = await client.post("/api/datasets/images", headers=headers,
                                           data={"name": "Quota", "manifest": json.dumps([{"label": "a"}] * 21)},
                                           files=[("images", ("x.png", picture()))] * 21)
                self.assertEqual(quota.status_code, 422)
                self.assertEqual(quota.json()["code"], "dataset_limit_exceeded")
                root = Path(directory) / "datasets"
                self.assertFalse(root.exists() and list(root.iterdir()))

    async def test_upload_worker_api_keys_snapshots_exports_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = create_app(root, start_worker=False)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                signed_up = await client.post("/api/auth/signup", json={
                    "email": "images@example.com", "password": "placeholder-image-password"})
                self.assertEqual(signed_up.status_code, 201)
                images = [picture(i, j) for j in range(2) for i in range(5)]
                manifest = [{"label": label} for label in ("red", "blue") for _ in range(5)]
                response = await client.post("/api/datasets/images", data={"name": "Colors", "manifest": json.dumps(manifest)},
                                             files=[("images", ("../../same.png", image, "image/png")) for image in images])
                self.assertEqual(response.status_code, 201, response.text)
                dataset = response.json()
                self.assertEqual(dataset["input_type"], "image")
                preview = await client.get(dataset["preview"][0]["url"])
                self.assertEqual(preview.headers["content-type"], "image/png")
                np.testing.assert_array_equal(decode_image(preview.content), processed_image(images[0]))
                response = await client.post("/api/runs", json={"dataset_id": dataset["id"], "offline": True})
                self.assertEqual(response.status_code, 202, response.text)
                run = response.json()
                app.state.workspace.claim_run()
                with patch("easy_classifiers.web_worker.FrozenImageEncoder", return_value=self.encoder):
                    execute_run(app.state.workspace, run, root / "cache")
                self.assertEqual(app.state.workspace.run(run["id"])["status"], "succeeded")
                app.state.workspace.image_path(dataset["id"], "image-1").write_bytes(b"changed dataset")
                model_preview = await client.get(f"/api/models/{run['id']}/images/image-1")
                self.assertEqual(model_preview.status_code, 200)
                model_artifact = json.loads((app.state.workspace.run_folder(run["id"]) / "model.json").read_text())
                np.testing.assert_array_equal(decode_image(model_preview.content),
                                              processed_image(images[0], model_artifact["features"]["preprocessing"]))
                key = (await client.post(f"/api/models/{run['id']}/keys", json={"name": "Images"})).json()
                headers = {"Authorization": "Bearer " + key["key"]}
                url = f"/v1/models/{run['id']}/predict"
                self.assertEqual((await client.post(url, json={"texts": ["wrong"]})).status_code, 401)
                self.assertEqual((await client.post(url, headers=headers, json={"texts": ["wrong"]})).status_code, 415)
                response = await client.post(url, headers=headers, files=[("images", ("x.png", images[0]))])
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["predictions"][0]["image_index"], 0)
                self.assertNotIn("text", response.json()["predictions"][0])
                too_many = await client.post(url, headers=headers, files=[("images", ("x.png", images[0]))] * 11)
                self.assertEqual(too_many.status_code, 422)
                compressed = await client.post(url, headers={**headers, "Content-Encoding": "gzip"}, files=[("images", ("x.png", images[0]))])
                self.assertEqual(compressed.status_code, 415)
                corrupt = await client.post(url, headers=headers, files=[("images", ("bad.png", b"bad"))])
                self.assertEqual(corrupt.status_code, 422)
                self.assertEqual((await client.get("/v1/models/example-classifier", headers=headers)).status_code, 403)
                details = (await client.get(f"/v1/models/{run['id']}", headers=headers)).json()
                self.assertEqual(details["input_type"], "image")
                self.assertNotIn("max_tokens", details)
                schema = (await client.get("/v1/openapi.json")).json()
                multipart = schema["paths"]["/v1/models/{model_id}/predict"]["post"]["requestBody"]["content"]["multipart/form-data"]
                self.assertEqual(multipart["schema"]["properties"]["images"]["maxItems"], details["max_batch_size"])
                self.assertEqual((await client.post("/v1/systemone", headers=headers, json={})).status_code, 422)
                for format in ("python", "onnx"):
                    response = await client.get(f"/api/models/{run['id']}/download?format={format}")
                    self.assertEqual(response.status_code, 200, response.text[:200] if response.status_code != 200 else "")
                    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                        self.assertIn("image_processing.py", archive.namelist())
                self.assertEqual(Workspace(root).run(run["id"])["status"], "succeeded")
                await client.delete(f"/api/models/{run['id']}/keys/{key['id']}")
                self.assertEqual((await client.post(url, headers=headers, files=[("images", ("x.png", images[0]))])).status_code, 401)
