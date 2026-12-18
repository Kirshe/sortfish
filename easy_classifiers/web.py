"""Classifier workspace and authenticated hosted prediction service."""

import hmac
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import torch
from fastapi import Depends, FastAPI, Request
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.staticfiles import StaticFiles

from .auth import Accounts, SESSION_SECONDS
from .classifier import Classifier
from .decisions import decision_answers, prepare_decision
from .exports import build_bundle
from .reference import openapi_document
from .plans import DatasetLimitError, PLANS
from .image_processing import (MAX_IMAGE_BYTES, MAX_REQUEST_BYTES, MAX_IMAGE_PIXELS,
                               MAX_IMAGE_BATCH, processed_image)
from .image_uploads import read_image_upload
from .workspace import EXAMPLES, ROOT, Workspace
from .example_catalog import INCLUDED_MODELS, LEGACY_MODELS


def create_app(workspace_dir=ROOT / ".web", cache_dir=ROOT / ".cache", start_worker=True, admin_token=None):
    workspace = Workspace(workspace_dir)
    cache_dir = Path(cache_dir).resolve()
    admin_token = os.environ.get("EASY_CLASSIFIERS_ADMIN_TOKEN", "") if admin_token is None else admin_token
    if admin_token and len(admin_token) < 32:
        raise ValueError("EASY_CLASSIFIERS_ADMIN_TOKEN must contain at least 32 characters")
    workspace.configure_auth(admin_token)
    accounts = Accounts(workspace)
    rate_limit = int(os.environ.get("EASY_CLASSIFIERS_RATE_LIMIT", "60"))
    if rate_limit < 1:
        raise ValueError("EASY_CLASSIFIERS_RATE_LIMIT must be positive")
    loaded = {}
    inference_lock = threading.Lock()
    export_jobs = {}
    export_jobs_lock = threading.Lock()
    worker = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal worker
        torch.set_num_threads(2)
        if start_worker:
            worker = subprocess.Popen(
                [sys.executable, "-B", "-m", "easy_classifiers.web_worker",
                 "--workspace", str(workspace.directory), "--cache-dir", str(cache_dir)],
                cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        try:
            yield
        finally:
            if worker is not None:
                worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
            loaded.clear()

    async def body(request: Request):
        if request.url.path.startswith("/v1/") and request.headers.get("content-encoding", "identity") != "identity":
            raise HTTPException(415, "Send an uncompressed JSON request body")
        size, parts = 0, []
        limit = 256 * 1024 if request.url.path.startswith("/v1/") else 8 * 1024 * 1024
        if request.url.path.startswith("/api/auth/") or request.url.path == "/api/session":
            limit = 4096
        async for part in request.stream():
            size += len(part)
            if size > limit:
                raise HTTPException(413, f"Request body must be smaller than {limit // 1024} KB")
            parts.append(part)
        try:
            def invalid_constant(value):
                raise ValueError("JSON numbers must be finite")
            def finite_float(value):
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError("JSON numbers must be finite")
                return number
            data = json.loads(b"".join(parts), parse_constant=invalid_constant, parse_float=finite_float)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Request body must be valid JSON")
        if not isinstance(data, dict):
            raise ValueError("Request body must be an object")
        return data

    def model_folder(model_id):
        included = INCLUDED_MODELS.get(model_id) or LEGACY_MODELS.get(model_id)
        if included:
            if not (included["folder"] / "model.json").is_file():
                raise KeyError("Example classifier not found")
            return included["folder"]
        run = workspace.run(model_id)
        if run["settings"].get("features") not in {"modernbert", "dinov2"}:
            raise HTTPException(410, "This older classifier has been retired. Train a new classifier.")
        if run["status"] != "succeeded":
            raise HTTPException(409, "This classifier has not finished training")
        return workspace.run_folder(model_id)

    def metadata(model_id):
        folder = model_folder(model_id)
        artifact = json.loads((folder / "model.json").read_text())
        included = INCLUDED_MODELS.get(model_id) or LEGACY_MODELS.get(model_id)
        release_date = (datetime.fromtimestamp((folder / "model.json").stat().st_mtime, timezone.utc).date().isoformat()
                        if included else workspace.run(model_id)["created_at"][:10])
        image_input = artifact.get("input_type", "text") == "image"
        result = {"id": model_id, "name": included["name"] if included else workspace.run(model_id)["name"],
                  "description": included["description"] if included else f"Custom {'image' if image_input else 'text'} classifier trained on labeled examples.", "release_date": release_date,
                  "input_type": "image" if image_input else "text", "labels": artifact["labels"], "status": "ready",
                  "max_batch_size": MAX_IMAGE_BATCH if image_input else 100, "endpoint": f"/v1/models/{model_id}/predict"}
        if image_input:
            result.update(max_image_bytes=MAX_IMAGE_BYTES, max_request_bytes=MAX_REQUEST_BYTES,
                          max_image_pixels=MAX_IMAGE_PIXELS, image_formats=["jpeg", "png", "webp"])
        else:
            result.update(max_tokens=artifact["features"]["max_tokens"], decision_endpoint="/v1/systemone")
        return result

    async def health(request: Request):
        return JSONResponse({"status": "ok", "worker": worker is not None and worker.poll() is None})

    async def plans(request: Request):
        return JSONResponse({"plans": list(PLANS.values()), "billing_available": False})

    async def example_photo(request: Request):
        # Only shipped, attributed tutorial photos are public. Workspace
        # datasets and their image previews keep their existing authentication.
        filename = request.path_params["filename"]
        if filename not in {"goldfish-1.jpg", "clownfish-1.jpg"}:
            raise KeyError("Example image not found")
        return FileResponse(ROOT / "examples/fish-images/images" / filename, media_type="image/jpeg")

    def request_token(request):
        authorization = request.headers.get("authorization", "")
        if authorization:
            return authorization[7:] if authorization.startswith("Bearer ") else ""
        return request.cookies.get("ec_session", "")

    def is_admin(request):
        if not admin_token:
            return False
        authorization = request.headers.get("authorization", "")
        if authorization:
            return hmac.compare_digest(authorization.encode(), ("Bearer " + admin_token).encode())
        return workspace.valid_session(request.cookies.get("ec_session", ""))

    def owner_id(request):
        return request.state.user["id"] if request.state.user and not request.state.admin else None

    def own_dataset(request, dataset_id):
        user_id = owner_id(request)
        if user_id and not accounts.owns("dataset", dataset_id, user_id):
            raise HTTPException(404, "Dataset not found")

    def own_model(request, model_id):
        if owner_id(request) and model_id not in INCLUDED_MODELS and model_id not in LEGACY_MODELS:
            own_dataset(request, workspace.run(model_id)["dataset_id"])

    async def require_workspace(request: Request):
        if not request.state.admin and request.state.user is None:
            raise HTTPException(401, "Sign in to your workspace")
        params = request.path_params
        if "dataset_id" in params:
            own_dataset(request, params["dataset_id"])
        if "run_id" in params:
            own_model(request, params["run_id"])
        if "model_id" in params:
            own_model(request, params["model_id"])

    def owned_upload(request, result):
        accounts.set_owner("dataset", result["id"], owner_id(request))
        return result

    def session_response(request, user, status_code=200):
        response = JSONResponse({"authenticated": True, "user": user, "admin": False}, status_code=status_code)
        response.set_cookie("ec_session", accounts.create_session(user["id"]), max_age=SESSION_SECONDS,
                            httponly=True, secure=request.url.scheme == "https", samesite="strict")
        return response

    def limit_auth(request):
        address = request.client.host if request.client else "unknown"
        if not accounts.allow_attempt(address):
            raise HTTPException(429, "Too many sign-in attempts. Try again in a few minutes.",
                                headers={"Retry-After": str(300 - int(time.time()) % 300)})

    async def signup(request: Request):
        limit_auth(request)
        email, password = accounts.credentials(await body(request), signup=True)
        user = await run_in_threadpool(accounts.signup, email, password)
        if user is None:
            raise HTTPException(409, "Unable to create this account. Try signing in instead.")
        return session_response(request, user, 201)

    async def login(request: Request):
        limit_auth(request)
        email, password = accounts.credentials(await body(request))
        user = await run_in_threadpool(accounts.login, email, password)
        if user is None:
            raise HTTPException(401, "Invalid email or password")
        return session_response(request, user)

    async def session(request: Request):
        if request.method in {"GET", "HEAD"}:
            return JSONResponse({"required": True, "authenticated": request.state.admin or request.state.user is not None,
                                 "user": request.state.user, "admin": request.state.admin,
                                 "admin_login_available": bool(admin_token)})
        if request.method == "DELETE" or request.url.path == "/api/auth/logout":
            accounts.revoke(request_token(request))
            workspace.revoke_session(request.cookies.get("ec_session", ""))
            response = JSONResponse({"ok": True})
            response.delete_cookie("ec_session", httponly=True, secure=request.url.scheme == "https", samesite="strict")
            return response
        limit_auth(request)
        data = await body(request)
        token = data.get("token")
        if not admin_token or not isinstance(token, str) or not hmac.compare_digest(token.encode(), admin_token.encode()):
            raise HTTPException(401, "Invalid workspace access token")
        response = JSONResponse({"authenticated": True, "user": None, "admin": True})
        response.set_cookie("ec_session", workspace.create_session(), max_age=SESSION_SECONDS,
                            httponly=True, secure=request.url.scheme == "https", samesite="strict")
        return response

    async def me(request: Request):
        return JSONResponse({"user": request.state.user, "admin": request.state.admin})

    async def index(request: Request):
        # Keep the response field for older clients. Shipped example artifacts
        # remain addressable by ID, but are not part of an account's library.
        return JSONResponse({"runs": workspace.runs(owner_id(request)), "models": [],
                             "user": request.state.user, "admin": request.state.admin,
                             "encoder_cached": (cache_dir / "huggingface/models--Alibaba-NLP--gte-modernbert-base/snapshots").is_dir(),
                             "image_encoder_cached": (cache_dir / "huggingface/models--facebook--dinov2-small/snapshots").is_dir(),
                             "hosted": True, "rate_limit": rate_limit,
                             "plan": workspace.plan,
                             "examples": [{"id": key, **{field: value[field] for field in ("name", "input_type", "samples", "label_count")}}
                                          for key, value in EXAMPLES.items()]})

    async def upload(request: Request):
        data = await body(request)
        if any(not isinstance(data.get(key), str) for key in ["name", "filename", "csv"]):
            raise ValueError("Provide a classifier name, filename, and CSV text")
        result = workspace.upload(data["name"][:120], data["filename"], data["csv"])
        return JSONResponse(owned_upload(request, result), status_code=201)

    async def upload_images(request: Request):
        images, fields = await read_image_upload(request, workspace.plan["sample_limit"])
        workspace.check_sample_limit(len(images))
        try:
            manifest = json.loads(fields.get("manifest", "null"))
        except json.JSONDecodeError as exc:
            raise ValueError("The image manifest must be valid JSON") from exc
        result = await run_in_threadpool(workspace.upload_images, fields.get("name", ""), images, manifest)
        return JSONResponse(owned_upload(request, result), status_code=201)

    async def upload_text_examples(request: Request):
        data = await body(request)
        result = await run_in_threadpool(workspace.upload_text_examples, data.get("name"), data.get("examples"))
        return JSONResponse(owned_upload(request, result), status_code=201)

    async def upload_image_archive(request: Request):
        files, fields = await read_image_upload(request, 1, archive=True)
        result = await run_in_threadpool(workspace.upload_image_archive, fields.get("name", ""), files[0])
        return JSONResponse(owned_upload(request, result), status_code=201)

    async def image_preview(request: Request):
        params = request.path_params
        run = "model_id" in params
        folder = model_folder(params["model_id"]) if run else None
        location = workspace.image_path(params["model_id"] if run else params["dataset_id"], params["image_id"], run=run)

        def render():
            config = json.loads((folder / "model.json").read_text())["features"]["preprocessing"] if run else None
            output = io.BytesIO()
            processed_image(location, config).save(output, format="PNG")
            return output.getvalue()

        return Response(await run_in_threadpool(render), media_type="image/png")

    async def example(request: Request):
        dataset = await run_in_threadpool(workspace.load_example, request.path_params["example_id"])
        return JSONResponse(owned_upload(request, dataset), status_code=201)

    async def dataset(request: Request):
        return JSONResponse(workspace.dataset(request.path_params["dataset_id"]))

    async def validate(request: Request):
        data = await body(request)
        return JSONResponse(await run_in_threadpool(workspace.validate, request.path_params["dataset_id"], data))

    async def create_run(request: Request):
        data = await body(request)
        if not isinstance(data.get("dataset_id"), str):
            raise ValueError("Choose a dataset before training")
        own_dataset(request, data["dataset_id"])
        if start_worker and (worker is None or worker.poll() is not None):
            raise HTTPException(503, "The training worker stopped. Restart the server to train.")
        return JSONResponse(await run_in_threadpool(workspace.create_run, data["dataset_id"], data), status_code=202)

    async def get_run(request: Request):
        return JSONResponse(workspace.run(request.path_params["run_id"]))

    async def report(request: Request):
        folder = model_folder(request.path_params["model_id"])
        return JSONResponse(json.loads((folder / "report.json").read_text(encoding="utf-8")))

    def infer(model_id, texts, with_usage=False):
        with inference_lock:
            folder = model_folder(model_id)
            if model_id not in loaded:
                loaded.clear()
                loaded[model_id] = Classifier(folder / "model.json", cache_dir=cache_dir)
            classifier = loaded[model_id]
            predictions = classifier.predict(texts)
            if with_usage:
                tokens = classifier.encoder.tokenizer(texts, truncation=False)["input_ids"]
                return predictions, sum(len(row) for row in tokens)
            return predictions

    def authenticate_key(request, model_id=None):
        authorization = request.headers.get("authorization", "")
        secret = authorization[7:] if authorization.startswith("Bearer ") else ""
        status, scoped_model = workspace.consume_key(secret, model_id, rate_limit)
        if status == "unauthorized":
            raise HTTPException(401, "Provide a valid API key in Authorization: Bearer YOUR_API_KEY",
                                headers={"WWW-Authenticate": "Bearer"})
        if status == "forbidden":
            raise HTTPException(403, "This API key does not have access to this classifier")
        if status == "rate_limited":
            raise HTTPException(429, "API key rate limit exceeded", headers={"Retry-After": str(60 - int(time.time()) % 60)})
        return scoped_model

    async def predict(request: Request):
        model_id = request.path_params["model_id"]
        public = request.url.path.startswith("/v1/")
        if public:
            authenticate_key(request, model_id)
        image_input = metadata(model_id)["input_type"] == "image"
        if image_input:
            texts, fields = await read_image_upload(request, MAX_IMAGE_BATCH)
            if len(texts) > MAX_IMAGE_BATCH or fields:
                raise ValueError("Provide between 1 and 10 images using only the images field")
        else:
            if request.headers.get("content-type", "").startswith("multipart/"):
                raise HTTPException(415, "This classifier accepts JSON texts, not image uploads")
            data = await body(request)
            texts = data.get("texts")
            if (not isinstance(texts, list) or not 1 <= len(texts) <= 100
                    or any(not isinstance(text, str) or not text.strip() for text in texts)):
                raise ValueError("Provide between 1 and 100 nonempty texts")
        try:
            results = await run_in_threadpool(infer, model_id, texts)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(503, "Prediction is temporarily unavailable. Contact the workspace owner.") from exc
        result = {"predictions": results}
        if public:
            result.update({"model_id": model_id, "request_id": request.state.request_id})
        return JSONResponse(result)

    async def public_models(request: Request):
        requested = request.path_params.get("model_id")
        scoped = authenticate_key(request, requested)
        result = metadata(scoped)
        return JSONResponse(result if requested else {"models": [result]})

    async def systemone(request: Request):
        scoped = authenticate_key(request)
        data = await body(request)
        model = data.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Provide a model ID or name returned by GET /v1/models")
        details = metadata(scoped)
        if details["input_type"] == "image":
            raise ValueError("For an image classifier, use its multipart prediction endpoint")
        if model not in {scoped, details["name"]}:
            raise HTTPException(403, "This API key does not have access to this classifier")
        text, mappings = prepare_decision(data, details["labels"])
        try:
            predictions, input_tokens = await run_in_threadpool(infer, scoped, [text], True)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(503, "Prediction is temporarily unavailable. Contact the workspace owner.") from exc
        return JSONResponse({"model": scoped, "answers": decision_answers(predictions[0], mappings),
                             "usage": {"input_tokens": input_tokens, "output_tokens": 0}})

    async def keys(request: Request):
        model_id = request.path_params["model_id"]
        model_folder(model_id)
        if request.method == "POST":
            data = await body(request)
            key = workspace.create_key(model_id, data.get("name", "Application key"))
            accounts.set_owner("key", key["id"], owner_id(request))
            return JSONResponse(key, status_code=201)
        if request.method == "DELETE":
            if owner_id(request) and not accounts.owns("key", request.path_params["key_id"], owner_id(request)):
                raise KeyError("API key not found")
            workspace.revoke_key(model_id, request.path_params["key_id"])
            return Response(status_code=204)
        return JSONResponse({"keys": [key for key in workspace.keys(model_id)
                                      if not owner_id(request) or accounts.owns("key", key["id"], owner_id(request))]})

    async def download(request: Request):
        model_id = request.path_params["model_id"]
        folder = model_folder(model_id)
        filename = request.query_params.get("file")
        if filename:
            if filename not in {"model.json", "report.json", "report.md", "predictions.csv", "split.json"} or not (folder / filename).is_file():
                raise KeyError("Download not found")
            return FileResponse(folder / filename, filename=f"{model_id}-{filename}")
        format = request.query_params.get("format", "python")
        try:
            path = await run_in_threadpool(build_bundle, folder, cache_dir, format)
        except (RuntimeError, ImportError, OSError) as exc:
            raise HTTPException(503, "Export could not be prepared. Check the server's export dependencies and cached prediction files.") from exc
        return FileResponse(path, media_type="application/zip", filename=f"{model_id}-{format}.zip")

    async def prepare_export(request: Request):
        model_id = request.path_params["model_id"]
        folder = model_folder(model_id)
        data = await body(request)
        format = data.get("format", "python")
        if format not in {"python", "onnx"}:
            raise ValueError("Export format must be python or onnx")
        with export_jobs_lock:
            for job in export_jobs.values():
                if job["model_id"] == model_id and job["format"] == format and job["status"] != "failed":
                    return JSONResponse(dict(job), status_code=202)
            job_id = uuid.uuid4().hex
            job = {"id": job_id, "model_id": model_id, "format": format, "status": "preparing"}
            export_jobs[job_id] = job

        def prepare():
            try:
                build_bundle(folder, cache_dir, format)
                with export_jobs_lock:
                    job.update(status="ready", download_url=f"/api/models/{model_id}/download?format={format}")
            except Exception:
                logging.getLogger(__name__).exception("Could not prepare classifier export")
                with export_jobs_lock:
                    job.update(status="failed", error="Export could not be prepared. Check the server's export dependencies and cached prediction files.")

        threading.Thread(target=prepare, daemon=True, name=f"export-{job_id}").start()
        return JSONResponse(dict(job), status_code=202)

    async def export_status(request: Request):
        with export_jobs_lock:
            job = export_jobs.get(request.path_params["export_id"])
            if job is None:
                raise KeyError("Export not found. If the server restarted, prepare the export again.")
            own_model(request, job["model_id"])
            return JSONResponse(dict(job))

    async def specification(request: Request):
        return JSONResponse(openapi_document(rate_limit))

    async def errors(request, exc):
        status = exc.status_code if isinstance(exc, HTTPException) else (404 if isinstance(exc, KeyError) else 422)
        message = exc.detail if isinstance(exc, HTTPException) else str(exc).strip("'")
        if request.url.path.startswith("/v1/"):
            codes = {401: "invalid_api_key", 403: "model_access_denied", 404: "not_found", 405: "method_not_allowed",
                     409: "model_not_ready", 410: "model_retired", 413: "request_too_large", 415: "unsupported_media_type", 422: "invalid_request",
                     429: "rate_limit_exceeded", 503: "service_unavailable"}
            value = {"detail": message, "error": {"code": codes.get(status, "request_failed"), "message": message},
                     "request_id": getattr(request.state, "request_id", None)}
        else:
            value = {"detail": message}
            if isinstance(exc, DatasetLimitError):
                value.update(code="dataset_limit_exceeded", plan=exc.plan, sample_limit=exc.limit,
                             samples=exc.samples, pricing_url="/#pricing")
        return JSONResponse(value, status_code=status, headers=exc.headers if isinstance(exc, HTTPException) else None)

    app = FastAPI(title="sortfish Workspace API", version="1.3.0", lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None,
                  exception_handlers={ValueError: errors, KeyError: errors, HTTPException: errors})
    public_workspace_paths = {"/api/session", "/api/health", "/api/plans", "/api/auth/signup",
                              "/api/auth/login", "/api/auth/logout"}
    routes = [
        ("/example-images/{filename}", example_photo, ["GET"]),
        ("/api/health", health, ["GET"]),
        ("/api/plans", plans, ["GET"]),
        ("/api/session", session, ["GET", "POST", "DELETE"]),
        ("/api/workspace", index, ["GET"]),
        ("/api/datasets", upload, ["POST"]),
        ("/api/datasets/images", upload_images, ["POST"]),
        ("/api/datasets/text", upload_text_examples, ["POST"]),
        ("/api/datasets/images/zip", upload_image_archive, ["POST"]),
        ("/api/datasets/{dataset_id}/images/{image_id}", image_preview, ["GET"]),
        ("/api/models/{model_id}/images/{image_id}", image_preview, ["GET"]),
        ("/api/examples/{example_id}", example, ["POST"]),
        ("/api/datasets/{dataset_id}", dataset, ["GET"]),
        ("/api/datasets/{dataset_id}/validate", validate, ["POST"]),
        ("/api/runs", create_run, ["POST"]),
        ("/api/runs/{run_id}", get_run, ["GET"]),
        ("/api/models/{model_id}/report", report, ["GET"]),
        ("/api/models/{model_id}/predict", predict, ["POST"]),
        ("/api/models/{model_id}/download", download, ["GET"]),
        ("/api/models/{model_id}/exports", prepare_export, ["POST"]),
        ("/api/exports/{export_id}", export_status, ["GET"]),
        ("/api/models/{model_id}/keys", keys, ["GET", "POST"]),
        ("/api/models/{model_id}/keys/{key_id}", keys, ["DELETE"]),
        ("/v1/models", public_models, ["GET"]),
        ("/v1/models/{model_id}", public_models, ["GET"]),
        ("/v1/systemone", systemone, ["POST"]),
        ("/v1/models/{model_id}/predict", predict, ["POST"]),
        ("/v1/openapi.json", specification, ["GET"]),
        ("/api/auth/signup", signup, ["POST"]),
        ("/api/auth/login", login, ["POST"]),
        ("/api/auth/logout", session, ["POST"]),
        ("/api/auth/me", me, ["GET"]),
    ]
    for path, endpoint, methods in routes:
        private = path.startswith("/api/") and path not in public_workspace_paths
        parameters = [{"name": name, "in": "path", "required": True, "schema": {"type": "string"}}
                      for name in re.findall(r"\{(\w+)\}", path)]
        extra = {"parameters": parameters} if parameters else {}
        if endpoint in {signup, login}:
            extra["requestBody"] = {"required": True, "content": {"application/json": {"schema": {
                "type": "object", "required": ["email", "password"], "properties": {
                    "email": {"type": "string", "format": "email", "maxLength": 254},
                    "password": {"type": "string", "minLength": 12 if endpoint == signup else 1,
                                 "maxLength": 128, "writeOnly": True}}}}}}
        if private:
            extra["security"] = [{"WorkspaceSession": []}, {"WorkspaceBearer": []}]
        for method in methods:
            success_status = 200
            if endpoint in {signup, upload, upload_images, upload_text_examples, upload_image_archive, example}:
                success_status = 201
            elif endpoint in {create_run, prepare_export}:
                success_status = 202
            elif endpoint == keys:
                success_status = {"POST": 201, "DELETE": 204}.get(method, 200)
            app.add_api_route(path, endpoint, methods=[method], response_class=JSONResponse,
                              dependencies=[Depends(require_workspace)] if private else [],
                              include_in_schema=not path.startswith("/v1/"), openapi_extra=extra,
                              status_code=success_status)
        if "GET" in methods:
            app.add_api_route(path, endpoint, methods=["HEAD"], include_in_schema=False,
                              dependencies=[Depends(require_workspace)] if private else [])

    generated_openapi = app.openapi

    def combined_openapi():
        document = generated_openapi()
        public = openapi_document(rate_limit)
        for path, operations in public["paths"].items():
            document["paths"][path] = {method: {**operation, "security": public["security"]}
                                       for method, operation in operations.items()}
        document.setdefault("components", {}).setdefault("schemas", {}).update(public["components"]["schemas"])
        document["components"].setdefault("securitySchemes", {}).update(public["components"]["securitySchemes"])
        document["components"]["securitySchemes"].update({
            "WorkspaceSession": {"type": "apiKey", "in": "cookie", "name": "ec_session"},
            "WorkspaceBearer": {"type": "http", "scheme": "bearer",
                                "description": "Account JWT or operator workspace token; not a classifier API key."},
        })
        return document

    app.openapi = combined_openapi
    frontend = ROOT / "frontend/dist"
    if frontend.is_dir():
        async def reference_page(request: Request):
            return FileResponse(frontend / "index.html")
        for path in ("/api-reference", "/studio", "/pricing"):
            app.add_api_route(path, reference_page, methods=["GET", "HEAD"], include_in_schema=False)
        app.mount("/", StaticFiles(directory=frontend, html=True))
    else:
        async def setup(request: Request):
            return Response("Build the frontend first: npm --prefix frontend ci && npm --prefix frontend run build", status_code=503)
        app.add_api_route("/", setup, include_in_schema=False)

    async def access(request, call_next):
        request.state.request_id = uuid.uuid4().hex
        path = request.url.path
        request.state.admin = is_admin(request)
        request.state.user = accounts.user(request_token(request)) if not request.state.admin else None
        if path.startswith("/api/"):
            if request.method not in {"GET", "HEAD", "OPTIONS"}:
                origin = request.headers.get("origin")
                if origin and (urlsplit(origin).netloc != request.headers.get("host")
                               or urlsplit(origin).scheme != request.url.scheme):
                    return JSONResponse({"detail": "Cross-origin workspace requests are not allowed"}, status_code=403)
            if path not in public_workspace_paths and not request.state.admin and request.state.user is None:
                return JSONResponse({"detail": "Sign in to your workspace"}, status_code=401)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        if path.startswith(("/api/", "/v1/")):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=access)
    app.state.workspace = workspace
    app.state.accounts = accounts
    return app
