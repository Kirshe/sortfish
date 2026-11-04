"""Local ASGI API and frontend hosting for Easy Classifiers."""

import io
import json
import os
import subprocess
import sys
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .classifier import Classifier
from .workspace import EXAMPLES, ROOT, Workspace


def create_app(workspace_dir=ROOT / ".web", cache_dir=ROOT / ".cache", start_worker=True):
    workspace = Workspace(workspace_dir)
    cache_dir = Path(cache_dir).resolve()
    loaded = {}
    inference_lock = threading.Lock()
    worker = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal worker
        torch.set_num_threads(2)
        if start_worker:
            environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            worker = subprocess.Popen(
                [sys.executable, "-B", "-m", "easy_classifiers.web_worker",
                 "--workspace", str(workspace.directory), "--cache-dir", str(cache_dir)],
                cwd=ROOT, env=environment,
            )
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

    async def body(request):
        size = 0
        parts = []
        async for part in request.stream():
            size += len(part)
            if size > 8 * 1024 * 1024:
                raise HTTPException(413, "Upload must be smaller than 8 MB")
            parts.append(part)
        try:
            data = json.loads(b"".join(parts))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Request body must be valid JSON")
        if not isinstance(data, dict):
            raise ValueError("Request body must be an object")
        return data

    def model_folder(model_id):
        if model_id in {"example-modernbert", "example-tfidf"}:
            return ROOT / "artifacts/credit-debit" / model_id.removeprefix("example-")
        run = workspace.run(model_id)
        if run["status"] != "succeeded":
            raise HTTPException(409, "This classifier has not finished training")
        return workspace.run_folder(model_id)

    def model_list():
        results = []
        for kind in ["modernbert", "tfidf"]:
            folder = ROOT / "artifacts/credit-debit" / kind
            if (folder / "model.json").exists():
                artifact = json.loads((folder / "model.json").read_text())
                results.append({"id": f"example-{kind}", "name": "Credit & debit SMS",
                                "features": kind, "labels": artifact["labels"], "example": True})
        return results

    async def health(request):
        return JSONResponse({"status": "ok", "worker": worker is not None and worker.poll() is None})

    async def index(request):
        return JSONResponse({"runs": workspace.runs(), "models": model_list(),
                             "encoder_cached": (cache_dir / "huggingface/models--Alibaba-NLP--gte-modernbert-base/snapshots").is_dir(),
                             "examples": [{"id": key, "name": value[0]} for key, value in EXAMPLES.items()]})

    async def upload(request):
        data = await body(request)
        if any(not isinstance(data.get(key), str) for key in ["name", "filename", "csv"]):
            raise ValueError("Provide a project name, filename, and CSV text")
        return JSONResponse(workspace.upload(data["name"][:120], data["filename"], data["csv"]), status_code=201)

    async def example(request):
        example_id = request.path_params["example_id"]
        if example_id not in EXAMPLES:
            raise KeyError("Example not found")
        name, path = EXAMPLES[example_id]
        dataset = workspace.upload(name, path.name, path.read_text(encoding="utf-8"))
        mapping = {key: key for key in ["text", "label", "id", "group_id"] if key in dataset["columns"]}
        return JSONResponse(workspace.validate(dataset["id"], mapping), status_code=201)

    async def dataset(request):
        return JSONResponse(workspace.dataset(request.path_params["dataset_id"]))

    async def validate(request):
        return JSONResponse(workspace.validate(request.path_params["dataset_id"], await body(request)))

    async def create_run(request):
        data = await body(request)
        if not isinstance(data.get("dataset_id"), str):
            raise ValueError("Choose a dataset before training")
        if start_worker and (worker is None or worker.poll() is not None):
            raise HTTPException(503, "The training worker stopped. Restart the server to train.")
        return JSONResponse(workspace.create_run(data["dataset_id"], data), status_code=202)

    async def get_run(request):
        return JSONResponse(workspace.run(request.path_params["run_id"]))

    async def report(request):
        folder = model_folder(request.path_params["model_id"])
        return JSONResponse(json.loads((folder / "report.json").read_text(encoding="utf-8")))

    def infer(model_id, texts):
        with inference_lock:
            folder = model_folder(model_id)
            if model_id not in loaded:
                loaded.clear()  # Keep at most one encoder in the API process.
                loaded[model_id] = Classifier(folder / "model.json", cache_dir=cache_dir)
            return loaded[model_id].predict(texts)

    async def predict(request):
        data = await body(request)
        texts = data.get("texts")
        if (not isinstance(texts, list) or not 1 <= len(texts) <= 100
                or any(not isinstance(text, str) or not text.strip() for text in texts)):
            raise ValueError("Provide between 1 and 100 nonempty texts")
        try:
            results = await run_in_threadpool(infer, request.path_params["model_id"], texts)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return JSONResponse({"predictions": results})

    async def download(request):
        model_id = request.path_params["model_id"]
        folder = model_folder(model_id)
        names = ["model.json", "report.json", "report.md", "predictions.csv", "split.json"]
        filename = request.query_params.get("file")
        if filename:
            if filename not in names or not (folder / filename).is_file():
                raise KeyError("Download not found")
            return FileResponse(folder / filename, filename=f"{model_id}-{filename}")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                if (folder / name).exists():
                    archive.write(folder / name, name)
            archive.writestr("README.txt", "Load model.json using easy_classifiers.classifier.Classifier.\n"
                             "ModernBERT classifiers also require the pinned encoder weights and Python dependencies.\n"
                             "Encoder metadata is recorded in model.json; the encoder weights are not included.\n")
        return Response(buffer.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{model_id}-classifier.zip"'})

    async def errors(request, exc):
        status = exc.status_code if isinstance(exc, HTTPException) else (404 if isinstance(exc, KeyError) else 422)
        message = exc.detail if isinstance(exc, HTTPException) else str(exc).strip("'")
        return JSONResponse({"detail": message}, status_code=status)

    routes = [
        Route("/api/health", health), Route("/api/workspace", index),
        Route("/api/datasets", upload, methods=["POST"]),
        Route("/api/examples/{example_id}", example, methods=["POST"]),
        Route("/api/datasets/{dataset_id}", dataset),
        Route("/api/datasets/{dataset_id}/validate", validate, methods=["POST"]),
        Route("/api/runs", create_run, methods=["POST"]), Route("/api/runs/{run_id}", get_run),
        Route("/api/models/{model_id}/report", report),
        Route("/api/models/{model_id}/predict", predict, methods=["POST"]),
        Route("/api/models/{model_id}/download", download),
    ]
    frontend = ROOT / "frontend/dist"
    if frontend.is_dir():
        routes.append(Mount("/", app=StaticFiles(directory=frontend, html=True)))
    else:
        async def setup(request):
            return Response("Build the frontend first: cd frontend && npm install && npm run build", status_code=503)
        routes.append(Route("/", setup))
    app = Starlette(routes=routes, lifespan=lifespan,
                    exception_handlers={ValueError: errors, KeyError: errors, HTTPException: errors})
    app.state.workspace = workspace
    return app
