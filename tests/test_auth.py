"""Account sessions, migrations, and resource authorization through FastAPI."""

import asyncio
import tempfile
import time
import unittest
from pathlib import Path

import httpx
import jwt
from fastapi import FastAPI

from easy_classifiers.auth import AUDIENCE, ISSUER
from easy_classifiers.web import create_app
from easy_classifiers.workspace import Workspace


class AccountTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def tick():
            while True:
                await asyncio.sleep(0.01)
        self.heartbeat = asyncio.create_task(tick())
        self.temp = tempfile.TemporaryDirectory()
        self.admin_token = "placeholder-operator-" + "x" * 40
        self.app = create_app(self.temp.name, start_worker=False, admin_token=self.admin_token)
        self.client = self.new_client()
        self.other = self.new_client()
        self.password = "placeholder-test-password"

    def new_client(self, app=None):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app or self.app), base_url="https://service.test")

    async def signup(self, client=None, email="alice@example.com"):
        response = await (client or self.client).post("/api/auth/signup", json={"email": email, "password": self.password})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["user"]

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.other.aclose()
        self.temp.cleanup()
        self.heartbeat.cancel()

    async def test_signup_login_and_immediate_logout_revocation(self):
        self.assertIsInstance(self.app, FastAPI)
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 401)
        user = await self.signup(email="Alice@EXAMPLE.com")
        self.assertEqual(user["email"], "alice@example.com")
        self.assertNotIn("password", str(user))
        token = self.client.cookies.get("ec_session")
        claims = jwt.decode(token, self.app.state.accounts.signing_key, algorithms=["HS256"], audience=AUDIENCE, issuer=ISSUER)
        self.assertEqual(claims["sub"], user["id"])
        self.assertEqual(claims["exp"] - claims["iat"], 43200)
        with self.app.state.workspace.connect() as db:
            stored = dict(db.execute("SELECT * FROM users").fetchone())
            session = dict(db.execute("SELECT * FROM user_sessions").fetchone())
        self.assertTrue(stored["password_hash"].startswith("$argon2id$"))
        self.assertNotEqual(stored["password_hash"], self.password)
        self.assertNotIn(claims["jti"], str(session))
        self.assertEqual((await self.client.get("/api/auth/me")).json()["user"], user)
        self.assertFalse((await self.client.get("/api/session")).json()["admin"])
        await self.client.post("/api/auth/logout")
        self.assertEqual((await self.other.get("/api/workspace", headers={"Authorization": "Bearer " + token})).status_code, 401)
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 401)
        response = await self.client.post("/api/auth/login", json={"email": "ALICE@example.com", "password": self.password})
        self.assertEqual(response.status_code, 200)
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        self.assertIn("Secure", response.headers["set-cookie"])
        self.assertIn("SameSite=strict", response.headers["set-cookie"])
        self.assertIn("Max-Age=43200", response.headers["set-cookie"])
        await self.client.delete("/api/session")
        self.assertEqual((await self.client.get("/api/auth/me")).status_code, 401)

    async def test_invalid_credentials_validation_and_duplicate_signup(self):
        await self.signup()
        duplicate = await self.client.post("/api/auth/signup", json={"email": "ALICE@example.com", "password": self.password})
        self.assertEqual(duplicate.status_code, 409)
        for email, password in [("alice@example.com", "incorrect-password"), ("unknown@example.com", self.password)]:
            response = await self.other.post("/api/auth/login", json={"email": email, "password": password})
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["detail"], "Invalid email or password")
        for payload in [{}, {"email": "invalid", "password": self.password},
                        {"email": "new@example.com", "password": "short"},
                        {"email": "new@example.com", "password": "x" * 129},
                        {"email": ["new@example.com"], "password": self.password}]:
            response = await self.other.post("/api/auth/signup", json=payload)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn(self.password, response.text)
        self.assertEqual((await self.other.post("/api/auth/signup", content=b"{}" * 3000)).status_code, 413)
        self.assertEqual((await self.other.post("/api/auth/login", content=b"not-json")).status_code, 422)

    async def test_jwt_expiry_signature_algorithm_claims_and_server_revocation(self):
        user = await self.signup()
        account = self.app.state.accounts
        issued = int(time.time())
        claims = {"sub": user["id"], "jti": "placeholder-session", "iat": issued,
                  "exp": issued + 100, "aud": AUDIENCE, "iss": ISSUER}
        tokens = ["invalid", jwt.encode(claims, "placeholder-wrong-key-" + "x" * 40, algorithm="HS256"),
                  jwt.encode({**claims, "exp": issued - 1}, account.signing_key, algorithm="HS256"),
                  jwt.encode({**claims, "aud": "other-service"}, account.signing_key, algorithm="HS256"),
                  jwt.encode({**claims, "iss": "other-issuer"}, account.signing_key, algorithm="HS256"),
                  jwt.encode({key: value for key, value in claims.items() if key != "exp"}, account.signing_key, algorithm="HS256"),
                  jwt.encode(claims, account.signing_key, algorithm="HS384"),
                  jwt.encode(claims, account.signing_key, algorithm="HS256")]
        for token in tokens:
            response = await self.other.get("/api/workspace", headers={"Authorization": "Bearer " + token})
            self.assertEqual(response.status_code, 401)
        token = self.client.cookies.get("ec_session")
        with self.app.state.workspace.connect() as db:
            db.execute("UPDATE user_sessions SET expires_at=0")
        self.assertEqual((await self.other.get("/api/workspace", headers={"Authorization": "Bearer " + token})).status_code, 401)

    async def test_accounts_survive_restart_and_existing_data_stays_operator_owned(self):
        user = await self.signup()
        token = self.client.cookies.get("ec_session")
        legacy = self.app.state.workspace.load_example("support-tickets")
        restarted_app = create_app(self.temp.name, start_worker=False, admin_token=self.admin_token)
        async with self.new_client(restarted_app) as restarted:
            headers = {"Authorization": "Bearer " + token}
            self.assertEqual((await restarted.get("/api/auth/me", headers=headers)).json()["user"], user)
            self.assertEqual((await restarted.get(f"/api/datasets/{legacy['id']}", headers=headers)).status_code, 404)
            admin = {"Authorization": "Bearer " + self.admin_token}
            self.assertEqual((await restarted.get(f"/api/datasets/{legacy['id']}", headers=admin)).status_code, 200)
        self.assertTrue((Path(self.temp.name) / "workspace.sqlite3").is_file())

    async def test_resource_access_is_scoped_to_account(self):
        await self.signup()
        await self.signup(self.other, "bob@example.com")
        dataset = (await self.client.post("/api/examples/support-tickets")).json()
        run = (await self.client.post("/api/runs", json={"dataset_id": dataset["id"]})).json()
        self.assertEqual(len((await self.client.get("/api/workspace")).json()["runs"]), 1)
        self.assertEqual((await self.other.get("/api/workspace")).json()["runs"], [])
        for method, path, payload in [
            ("GET", f"/api/datasets/{dataset['id']}", None),
            ("POST", f"/api/datasets/{dataset['id']}/validate", {}),
            ("GET", f"/api/datasets/{dataset['id']}/images/image-1", None),
            ("GET", f"/api/runs/{run['id']}", None),
            ("POST", "/api/runs", {"dataset_id": dataset["id"]}),
            ("GET", f"/api/models/{run['id']}/report", None),
            ("GET", f"/api/models/{run['id']}/download?format=python", None),
            ("POST", f"/api/models/{run['id']}/exports", {"format": "python"}),
            ("POST", f"/api/models/{run['id']}/predict", {"texts": ["Invoice"]}),
            ("GET", f"/api/models/{run['id']}/images/image-1", None),
            ("POST", f"/api/models/{run['id']}/keys", {}),
            ("GET", f"/api/models/{run['id']}/keys", None),
            ("DELETE", f"/api/models/{run['id']}/keys/unknown", None),
        ]:
            with self.subTest(path=path):
                self.assertEqual((await self.other.request(method, path, json=payload)).status_code, 404)

    async def test_example_keys_are_private_and_account_jwts_do_not_authorize_predictions(self):
        await self.signup()
        await self.signup(self.other, "bob@example.com")
        for client in (self.client, self.other):
            library = (await client.get("/api/workspace")).json()
            self.assertEqual(library["runs"], [])
            self.assertEqual(library["models"], [])
            self.assertIn("support-tickets", [item["id"] for item in library["examples"]])
        created = await self.client.post("/api/models/example-classifier/keys", json={"name": "App"})
        self.assertEqual(created.status_code, 201, created.text)
        key = created.json()
        self.assertEqual((await self.other.get("/api/models/example-classifier/keys")).json()["keys"], [])
        self.assertEqual((await self.other.delete(f"/api/models/example-classifier/keys/{key['id']}")).status_code, 404)
        token = self.client.cookies.get("ec_session")
        self.assertEqual((await self.client.get("/v1/models", headers={"Authorization": "Bearer " + token})).status_code, 401)
        self.assertEqual((await self.client.get("/v1/models")).status_code, 401)
        authorization = {"Authorization": "Bearer " + key["key"]}
        self.assertEqual((await self.other.get("/api/workspace", headers=authorization)).status_code, 401)
        self.assertEqual((await self.other.get("/v1/models", headers=authorization)).status_code, 200)
        await self.client.delete(f"/api/models/example-classifier/keys/{key['id']}")
        self.assertEqual((await self.other.get("/v1/models", headers=authorization)).status_code, 401)

    async def test_cross_origin_login_signup_logout_are_rejected(self):
        await self.signup()
        for path in ("/api/auth/login", "/api/auth/signup", "/api/auth/logout", "/api/session"):
            for origin in ("https://evil.test", "http://service.test", "null"):
                response = await self.client.post(path, headers={"Origin": origin},
                                                  json={"email": "alice@example.com", "password": self.password})
                self.assertEqual(response.status_code, 403)
        self.assertEqual((await self.client.get("/api/workspace")).status_code, 200)

    async def test_authentication_rate_limits_persist_across_restarts(self):
        for _ in range(30):
            response = await self.client.post("/api/auth/login", json={})
            self.assertEqual(response.status_code, 422)
        response = await self.client.post("/api/auth/signup", json={})
        self.assertEqual(response.status_code, 429)
        self.assertIn("Retry-After", response.headers)
        app = create_app(self.temp.name, start_worker=False, admin_token=self.admin_token)
        async with self.new_client(app) as client:
            self.assertEqual((await client.post("/api/session", json={})).status_code, 429)

    async def test_local_development_requires_login_and_openapi_matches_public_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(directory, start_worker=False, admin_token="")
            async with self.new_client(app) as client:
                status = (await client.get("/api/session")).json()
                self.assertTrue(status["required"])
                self.assertFalse(status["authenticated"])
                self.assertFalse(status["admin_login_available"])
                self.assertEqual((await client.get("/api/workspace")).status_code, 401)
                response = await client.post("/api/auth/signup", json={"email": "new@example.com", "password": self.password})
                self.assertEqual(response.status_code, 201)
                schema = (await client.get("/api/openapi.json")).json()
                public = (await client.get("/v1/openapi.json")).json()
                self.assertIn("/api/auth/signup", schema["paths"])
                self.assertIn("/api/auth/login", schema["paths"])
                for path, operations in public["paths"].items():
                    for method, operation in operations.items():
                        self.assertEqual(schema["paths"][path][method], {**operation, "security": public["security"]})

    async def test_legacy_schema_can_be_upgraded_without_losing_data(self):
        # A pre-account workspace remains readable; account creation grants no
        # implicit claim over its historical datasets or classifier keys.
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            old = workspace.load_example("support-tickets")
            key = workspace.create_key("example-classifier", "Historical")
            app = create_app(directory, start_worker=False)
            async with self.new_client(app) as client:
                await self.signup(client, "new@example.com")
                self.assertEqual((await client.get(f"/api/datasets/{old['id']}")).status_code, 404)
                self.assertEqual((await client.get("/api/models/example-classifier/keys")).json()["keys"], [])
                self.assertEqual((await client.get("/v1/models", headers={"Authorization": "Bearer " + key["key"]})).status_code, 200)


if __name__ == "__main__":
    unittest.main()
