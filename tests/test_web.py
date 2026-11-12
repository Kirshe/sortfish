import io
import asyncio
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch

try:
    import httpx
    from easy_classifiers.web import create_app
except ImportError:
    create_app = None

from easy_classifiers.web_worker import execute_run
from easy_classifiers.workspace import Workspace
import test_pipeline as pipeline_fixtures


@unittest.skipIf(create_app is None, "Install requirements-web.txt to test the web API")
class WebTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        pipeline_fixtures.EncoderTests.setUpClass()
        cls.encoder = pipeline_fixtures.EncoderTests.encoder

    @classmethod
    def tearDownClass(cls):
        pipeline_fixtures.EncoderTests.tearDownClass()

    async def asyncSetUp(self):
        async def heartbeat():
            while True:
                await asyncio.sleep(0.01)
        self.heartbeat = asyncio.create_task(heartbeat())
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.app = create_app(self.directory, cache_dir=self.directory / "cache", start_worker=False)
        self.encoder_patch = patch("easy_classifiers.web_worker.FrozenEncoder", return_value=self.encoder)
        self.encoder_patch.start()
        self.workspace = self.app.state.workspace
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        response = await self.client.post("/api/auth/signup", json={
            "email": "workflow@example.com", "password": "placeholder-workflow-password"})
        self.assertEqual(response.status_code, 201)

    async def asyncTearDown(self):
        self.heartbeat.cancel()
        self.encoder_patch.stop()
        await self.client.aclose()
        self.temp.cleanup()

    async def test_upload_map_train_evaluate_predict_and_export(self):
        example = await self.client.post("/api/examples/support-tickets")
        self.assertEqual(example.status_code, 201)
        dataset = example.json()
        self.assertEqual(dataset["summary"]["messages"], 18)
        response = await self.client.post("/api/runs", json={"dataset_id": dataset["id"], "name": "My routing model",
                                                             "features": "modernbert", "offline": True})
        self.assertEqual(response.status_code, 202)
        run = response.json()
        self.assertEqual(run["name"], "My routing model")
        self.assertEqual(self.workspace.claim_run()["id"], run["id"])
        execute_run(self.workspace, run, self.directory / "cache")
        response = await self.client.get(f"/api/runs/{run['id']}")
        self.assertEqual(response.json()["status"], "succeeded")
        self.assertEqual(response.json()["progress"], 100)
        report = await self.client.get(f"/api/models/{run['id']}/report")
        self.assertEqual(set(report.json()["seed_metrics"]["per_class"]), {"billing", "shipping", "technical"})
        self.assertEqual(report.json()["test"]["messages"], 6)

        # Run inference inline in this in-process test. The HTTP server uses a
        # thread pool; this avoids depending on thread wakeups in restricted CI.
        async def inline(function, *args):
            return function(*args)

        with patch("easy_classifiers.web.run_in_threadpool", inline):
            response = await self.client.post(f"/api/models/{run['id']}/predict", json={"texts": ["Please send an invoice", "Where is my parcel?"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["predictions"]), 2)
        self.assertEqual(set(response.json()["predictions"][0]["probabilities"]), {"billing", "shipping", "technical"})
        job = (await self.client.post(f"/api/models/{run['id']}/exports", json={"format": "python"})).json()
        for _ in range(1000):
            status = (await self.client.get(f"/api/exports/{job['id']}")).json()
            if status["status"] != "preparing":
                break
            await asyncio.sleep(0.01)
        self.assertEqual(status["status"], "ready", status)
        duplicate = (await self.client.post(f"/api/models/{run['id']}/exports", json={"format": "python"})).json()
        self.assertEqual(duplicate["id"], job["id"])
        download = await self.client.get(status["download_url"])
        self.assertEqual(download.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            artifact = json.loads(archive.read("model.json"))
            self.assertEqual(artifact["labels"], ["billing", "shipping", "technical"])
            self.assertIn("predictions.csv", archive.namelist())
            self.assertIn("classifier.py", archive.namelist())
            self.assertIn("encoder/model.safetensors", archive.namelist())
            self.assertIn("predict.py", archive.namelist())
        persisted = Workspace(self.directory).run(run["id"])
        self.assertEqual(persisted["status"], "succeeded")

    async def test_custom_columns_normalize_and_training_data_is_snapshotted(self):
        lines = ["message,category"] + [f"{label} example {i},{label}" for label in ["spam", "ham"] for i in range(4)]
        response = await self.client.post("/api/datasets", json={"name": "Spam filter", "filename": "../input.csv", "csv": "\n".join(lines)})
        dataset = response.json()
        self.assertEqual(dataset["filename"], "input.csv")
        mapping = {"text": "message", "label": "category"}
        response = await self.client.post(f"/api/datasets/{dataset['id']}/validate", json=mapping)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["summary"]["labels"], ["ham", "spam"])
        run = self.workspace.create_run(dataset["id"], {"features": "modernbert", "offline": True})
        snapshot = self.workspace.run_folder(run["id"]) / "data.csv"
        original = snapshot.read_bytes()
        (self.workspace.dataset_folder(dataset["id"]) / "data.csv").write_text("changed")
        self.assertEqual(snapshot.read_bytes(), original)

    async def test_invalid_csv_and_column_mappings_return_actionable_errors(self):
        for content in ["", "text,label\nhello", "text,text\nhello,spam"]:
            response = await self.client.post("/api/datasets", json={"name": "Bad", "filename": "x.csv", "csv": content})
            self.assertEqual(response.status_code, 422)
        response = await self.client.post("/api/datasets", json={"name": "Tiny", "filename": "x.csv", "csv": "text,label\nhello,spam\nworld,ham"})
        dataset = response.json()
        path = f"/api/datasets/{dataset['id']}/validate"
        response = await self.client.post(path, json={"text": "text", "label": "label"})
        self.assertEqual(response.status_code, 422)
        self.assertIn("Not enough", response.json()["detail"])
        response = await self.client.post(path, json={"text": ["text"], "label": "label"})
        self.assertEqual(response.status_code, 422)

    async def test_invalid_training_and_prediction_requests_are_rejected(self):
        dataset = (await self.client.post("/api/examples/support-tickets")).json()
        for settings in [{"features": "unknown", "offline": True}, {"features": "modernbert", "offline": "yes"},
                         {"features": "modernbert", "offline": True, "seed": -1},
                         {"features": "modernbert", "offline": True, "seed": 1.5}]:
            response = await self.client.post("/api/runs", json={"dataset_id": dataset["id"], **settings})
            self.assertEqual(response.status_code, 422)
        for texts in [[], [""], "text", [None], ["x"] * 101]:
            response = await self.client.post("/api/models/example-classifier/predict", json={"texts": texts})
            self.assertEqual(response.status_code, 422)
        response = await self.client.post("/api/datasets", content="[]")
        self.assertEqual(response.status_code, 422)

    async def test_unknown_models_and_download_paths_are_rejected(self):
        response = await self.client.get("/api/models/not-a-model/report")
        self.assertEqual(response.status_code, 404)
        response = await self.client.get("/api/models/example-classifier/download", params={"file": "../../requirements.txt"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual((await self.client.get("/api/workspace")).json()["runs"], [])
        self.assertEqual((await self.client.get("/api/health")).status_code, 200)

    async def test_failed_training_and_interrupted_runs_are_persisted(self):
        dataset = (await self.client.post("/api/examples/support-tickets")).json()
        run = self.workspace.create_run(dataset["id"], {"features": "modernbert", "offline": True})
        self.workspace.claim_run()
        with patch("easy_classifiers.web_worker.FrozenEncoder", side_effect=OSError("Encoder is not cached")):
            execute_run(self.workspace, run, self.directory / "cache")
        self.assertEqual(self.workspace.run(run["id"])["status"], "failed")
        self.assertIn("not cached", self.workspace.run(run["id"])["error"])
        pending = self.workspace.create_run(dataset["id"], {"features": "modernbert", "offline": True})
        self.assertEqual(self.workspace.claim_run()["id"], pending["id"])
        self.assertIsNone(self.workspace.claim_run())
        self.workspace.recover_interrupted()
        self.assertEqual(self.workspace.run(pending["id"])["phase"], "interrupted")
        response = await self.client.get(f"/api/models/{pending['id']}/report")
        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()


class PlanApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def heartbeat():
            while True:
                await asyncio.sleep(0.01)
        self.heartbeat = asyncio.create_task(heartbeat())
        from test_plans import csv_samples
        self.csv_samples = csv_samples
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(self.temp.name, start_worker=False, admin_token="test-" + "x" * 40)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="https://service.test")
        self.admin = {"Authorization": "Bearer test-" + "x" * 40}

    async def asyncTearDown(self):
        self.heartbeat.cancel()
        await self.client.aclose()
        self.temp.cleanup()

    async def test_pricing_is_public_and_uploads_cannot_self_upgrade(self):
        catalog = await self.client.get("/api/plans")
        self.assertEqual(catalog.status_code, 200)
        self.assertEqual([plan["sample_limit"] for plan in catalog.json()["plans"]], [20, 2000, 20000])
        self.assertFalse(catalog.json()["billing_available"])
        denied = await self.client.post("/api/datasets", headers=self.admin,
            json={"name": "Over limit", "filename": "input.csv", "csv": self.csv_samples(21), "plan": "business"})
        self.assertEqual(denied.status_code, 422)
        self.assertEqual(denied.json()["code"], "dataset_limit_exceeded")
        self.assertEqual(denied.json()["sample_limit"], 20)
        self.assertEqual(denied.json()["samples"], 21)
        accepted = await self.client.post("/api/datasets", headers=self.admin,
            json={"name": "At the limit", "filename": "input.csv", "csv": self.csv_samples(20)})
        self.assertEqual(accepted.status_code, 201)
        workspace = (await self.client.get("/api/workspace", headers=self.admin)).json()
        self.assertEqual(workspace["plan"]["id"], "free")

    async def test_example_datasets_obey_the_same_limit(self):
        response = await self.client.post("/api/examples/credit-debit", headers=self.admin)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "dataset_limit_exceeded")
        self.assertEqual((await self.client.post("/api/examples/support-tickets", headers=self.admin)).status_code, 201)
