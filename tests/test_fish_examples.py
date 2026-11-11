import asyncio
import hashlib
import json
import tempfile
import unittest

import httpx

from easy_classifiers.data import fingerprint, load_examples
from easy_classifiers.example_catalog import INCLUDED_MODELS, ROOT
from easy_classifiers.image_data import load_image_examples
from easy_classifiers.web import create_app
from easy_classifiers.workspace import Workspace


class FishExampleTests(unittest.TestCase):
    def test_shipped_sources_and_grouped_artifacts_match_the_datasets(self):
        sources = json.loads((ROOT / "examples/fish-images/sources.json").read_text())
        self.assertEqual(len(sources), 16)
        for source in sources:
            content = (ROOT / "examples/fish-images" / source["filename"]).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), source["sha256"])
            self.assertTrue(source["author"])
            self.assertIn(source["license"], {"CC0", "Public domain", "CC BY 2.0", "CC BY 3.0",
                                              "CC BY-SA 3.0", "CC BY-SA 4.0"})
            self.assertTrue(source["source"].startswith("https://commons.wikimedia.org/"))
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            for example_id, included in INCLUDED_MODELS.items():
                dataset = workspace.load_example(example_id)
                self.assertLessEqual(dataset["summary"]["messages"], 20)
                folder = workspace.dataset_folder(dataset["id"])
                rows = (load_image_examples(folder / "data.json") if dataset["input_type"] == "image"
                        else load_examples(folder / "data.csv"))
                artifact = json.loads((included["folder"] / "model.json").read_text())
                split = json.loads((included["folder"] / "split.json").read_text())
                self.assertEqual(fingerprint(rows), artifact["training"]["dataset_sha256"])
                self.assertEqual(fingerprint(rows), split["dataset_sha256"])
                self.assertFalse(set(split["train"]["group_ids"]) & set(split["test"]["group_ids"]))
                self.assertEqual(set(artifact["training"]["ids"]), set(split["train"]["ids"]))
                self.assertEqual(artifact["input_type"], dataset["input_type"])


class FishExampleWebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def heartbeat():
            while True:
                await asyncio.sleep(.01)
        self.heartbeat = asyncio.create_task(heartbeat())
        self.temporary = tempfile.TemporaryDirectory()
        self.token = "test-only-workspace-token-" + "x" * 32
        self.admin = {"Authorization": "Bearer " + self.token}
        self.app = create_app(self.temporary.name, start_worker=False, admin_token=self.token)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self):
        self.heartbeat.cancel()
        await self.client.aclose()
        self.temporary.cleanup()

    async def test_ready_examples_keys_and_legacy_classifier_access(self):
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 401)
        workspace = (await self.client.get("/api/workspace", headers=self.admin)).json()
        self.assertEqual([item["id"] for item in workspace["models"]], ["example-classifier"])
        self.assertFalse(any(item["id"].startswith("fish-") for item in workspace["models"]))
        tutorial_datasets = [item for item in workspace["examples"] if item["id"].startswith("fish-")]
        self.assertEqual({item["input_type"] for item in tutorial_datasets}, {"image", "text"})
        self.assertTrue(all(item["samples"] <= 20 for item in tutorial_datasets))
        self.assertTrue(all(item["example"] and item["status"] == "ready" for item in workspace["models"]))
        for model_id in ["fish-images", "fish-text", "example-classifier"]:
            response = await self.client.get(f"/api/models/{model_id}/report", headers=self.admin)
            self.assertEqual(response.status_code, 200)
            response = await self.client.post(f"/api/models/{model_id}/keys", json={"name": "Test"}, headers=self.admin)
            self.assertEqual(response.status_code, 201)
            key = response.json()
            headers = {"Authorization": "Bearer " + key["key"]}
            scoped = (await self.client.get("/v1/models", headers=headers)).json()["models"]
            self.assertEqual([item["id"] for item in scoped], [model_id])
            other = "fish-images" if model_id != "fish-images" else "fish-text"
            self.assertEqual((await self.client.get(f"/v1/models/{other}", headers=headers)).status_code, 403)
            await self.client.delete(f"/api/models/{model_id}/keys/{key['id']}", headers=self.admin)
            self.assertEqual((await self.client.get("/v1/models", headers=headers)).status_code, 401)

    async def test_public_photo_allowlist_and_private_example_loading(self):
        for filename in ["goldfish-1.jpg", "clownfish-1.jpg"]:
            response = await self.client.get(f"/example-images/{filename}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual((await self.client.get("/example-images/goldfish-2.jpg")).status_code, 404)
        for example_id, count in [("fish-images", 16), ("fish-text", 18)]:
            self.assertEqual((await self.client.post(f"/api/examples/{example_id}")).status_code, 401)
            response = await self.client.post(f"/api/examples/{example_id}", headers=self.admin)
            self.assertEqual(response.status_code, 201, response.text)
            dataset = response.json()
            self.assertEqual(dataset["summary"]["messages"], count)
            if dataset["input_type"] == "image":
                preview = dataset["preview"][0]["url"]
                self.assertEqual((await self.client.get(preview)).status_code, 401)
                self.assertEqual((await self.client.get(preview, headers=self.admin)).status_code, 200)


if __name__ == "__main__":
    unittest.main()
