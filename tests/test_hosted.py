"""Security and contract checks for the hosted classifier API."""

import json
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from easy_classifiers.web import create_app
from easy_classifiers.web_worker import execute_run
import test_pipeline as pipeline_fixtures


class HostedTests(unittest.IsolatedAsyncioTestCase):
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
        self.temp = tempfile.TemporaryDirectory()
        self.token = "test-workspace-" + "x" * 40
        self.app = create_app(self.temp.name, start_worker=False, admin_token=self.token)
        self.workspace = self.app.state.workspace
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="https://service.test")
        self.admin = {"Authorization": "Bearer " + self.token}

    async def asyncTearDown(self):
        self.heartbeat.cancel()
        await self.client.aclose()
        self.temp.cleanup()

    async def trained_classifier(self):
        dataset = (await self.client.post("/api/examples/support-tickets", headers=self.admin)).json()
        response = await self.client.post("/api/runs", headers=self.admin, json={"dataset_id": dataset["id"], "offline": True})
        self.assertEqual(response.status_code, 202)
        run = response.json()
        with patch("easy_classifiers.web_worker.FrozenEncoder", return_value=self.encoder):
            execute_run(self.workspace, run, Path(self.temp.name) / "cache")
        self.assertEqual(self.workspace.run(run["id"])["status"], "succeeded")
        return run["id"]

    async def test_workspace_auth_session_logout_and_cross_origin_protection(self):
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 401)
        self.assertEqual((await self.client.get("/v1/openapi.json")).status_code, 200)
        bad = await self.client.post("/api/session", json={"token": "wrong🔒"})
        self.assertEqual(bad.status_code, 401)
        cross_origin = await self.client.post("/api/session", headers={"Origin": "https://evil.test"}, json={"token": self.token})
        self.assertEqual(cross_origin.status_code, 403)
        response = await self.client.post("/api/session", json={"token": self.token})
        self.assertEqual(response.status_code, 200)
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        self.assertIn("Secure", response.headers["set-cookie"])
        self.assertIn("SameSite=strict", response.headers["set-cookie"])
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 200)
        session = self.client.cookies.get("ec_session")
        await self.client.delete("/api/session")
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 401)
        self.assertFalse(self.workspace.valid_session(session))

    async def test_keys_are_hashed_scoped_persistent_revocable_and_predict(self):
        model_id = await self.trained_classifier()
        created = await self.client.post(f"/api/models/{model_id}/keys", headers=self.admin, json={"name": "Backend"})
        self.assertEqual(created.status_code, 201)
        key = created.json()
        authorization = {"Authorization": "Bearer " + key["key"]}
        keys = await self.client.get(f"/api/models/{model_id}/keys", headers=self.admin)
        self.assertNotIn(key["key"], keys.text)
        self.assertNotIn("key_hash", keys.text)
        with self.workspace.connect() as db:
            stored = dict(db.execute("SELECT * FROM api_keys").fetchone())
        self.assertEqual(len(stored["key_hash"]), 64)
        self.assertNotEqual(stored["key_hash"], key["key"])
        self.assertEqual((await self.client.get("/api/workspace", headers=authorization)).status_code, 401)
        denied = await self.client.post("/v1/models/another-model/predict", headers=authorization, json={"texts": ["Invoice"]})
        self.assertEqual(denied.status_code, 403)
        unauthorized = await self.client.post(f"/v1/models/{model_id}/predict", json={"texts": ["Invoice"]})
        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(unauthorized.json()["error"]["code"], "invalid_api_key")
        response = await self.client.post(f"/v1/models/{model_id}/predict", headers=authorization, json={"texts": ["bank credited", "account debited"]})
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["model_id"], model_id)
        self.assertEqual(payload["request_id"], response.headers["X-Request-ID"])
        self.assertEqual([item["text"] for item in payload["predictions"]], ["bank credited", "account debited"])
        self.assertTrue(all(abs(sum(item["probabilities"].values()) - 1) < 1e-8 for item in payload["predictions"]))
        other_app = create_app(self.temp.name, start_worker=False, admin_token=self.token)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=other_app), base_url="https://service.test") as restarted:
            accessible = await restarted.get("/v1/models", headers=authorization)
            self.assertEqual(accessible.json()["models"][0]["id"], model_id)
        self.assertEqual((await self.client.delete(f"/api/models/{model_id}/keys/{key['id']}", headers=self.admin)).status_code, 204)
        self.assertEqual((await self.client.get("/v1/models", headers=authorization)).status_code, 401)

    async def test_rate_limits_input_limits_and_openapi(self):
        key = self.workspace.create_key("example-classifier", "Limit test")
        headers = {"Authorization": "Bearer " + key["key"]}
        with patch.dict(os.environ, {"EASY_CLASSIFIERS_RATE_LIMIT": "2"}):
            app = create_app(self.temp.name, start_worker=False, admin_token=self.token)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://service.test") as client:
            for texts in [[], [" "]]:
                response = await client.post("/v1/models/example-classifier/predict", headers=headers, json={"texts": texts})
                self.assertEqual(response.status_code, 422)
            response = await client.get("/v1/models", headers=headers)
            self.assertEqual(response.status_code, 429)
            self.assertTrue(1 <= int(response.headers["Retry-After"]) <= 60)
        large_key = self.workspace.create_key("example-classifier", "Large request")
        response = await self.client.post("/v1/models/example-classifier/predict", headers={"Authorization": "Bearer " + large_key["key"]}, json={"texts": ["x" * 270000]})
        self.assertEqual(response.status_code, 413)
        spec = (await self.client.get("/v1/openapi.json")).json()
        self.assertIn("/v1/models/{model_id}/predict", spec["paths"])
        self.assertEqual(spec["components"]["securitySchemes"]["ApiKey"]["scheme"], "bearer")

    async def test_keys_require_completed_classifier_and_retired_training_rejected(self):
        model_id = await self.trained_classifier()
        self.workspace.update_run(model_id, status="queued")
        response = await self.client.post(f"/api/models/{model_id}/keys", headers=self.admin, json={"name": "No"})
        self.assertEqual(response.status_code, 409)
        dataset = self.workspace.run(model_id)["dataset_id"]
        response = await self.client.post("/api/runs", headers=self.admin, json={"dataset_id": dataset, "features": "tfidf"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("TF-IDF", response.text)


    async def test_workspace_token_rotation_invalidates_existing_sessions(self):
        await self.client.post("/api/session", json={"token": self.token})
        session = self.client.cookies.get("ec_session")
        self.assertTrue(self.workspace.valid_session(session))
        create_app(self.temp.name, start_worker=False, admin_token="rotated-" + "y" * 40)
        self.assertFalse(self.workspace.valid_session(session))
