"""Test transport: real ASGI app and worker over stdin/stdout, without a TCP port."""

import argparse
import asyncio
import base64
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

# This helper is executed as a script rather than as an installed package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from easy_classifiers.web import create_app


def respond(value):
    print("@@EC@@" + json.dumps(value), flush=True)


async def download_to_disk(app, request, destination):
    """Stream large test downloads without buffering an entire bundle in RAM."""
    complete = asyncio.Event()
    received = False
    status, headers, error_parts = 0, [], []

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await complete.wait()
        return {"type": "http.disconnect"}

    with Path(destination).open("wb") as handle:
        async def send(message):
            nonlocal status, headers
            if message["type"] == "http.response.start":
                status, headers = message["status"], message["headers"]
            elif message["type"] == "http.response.body":
                if status == 200:
                    handle.write(message.get("body", b""))
                else:
                    error_parts.append(message.get("body", b""))
                if not message.get("more_body", False):
                    complete.set()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "method": request.method, "scheme": request.url.scheme,
                 "path": request.url.path, "raw_path": request.url.raw_path.split(b"?", 1)[0],
                 "query_string": request.url.query, "root_path": "",
                 "headers": [(name.lower(), value) for name, value in request.headers.raw],
                 "server": (request.url.host, request.url.port or 80), "client": ("127.0.0.1", 12345)}
        await app(scope, receive, send)
    return {"status": status, "saved": status == 200,
            "headers": {key.decode(): value.decode() for key, value in headers},
            "body": base64.b64encode(b"".join(error_parts)).decode()}


async def main(workspace, cache_dir):
    # Some restricted hosts cannot wake an event loop from worker threads.
    # A regular timer keeps the test transport responsive without patching the
    # app's thread pool, filesystem responses, lifespan, or training worker.
    async def tick():
        while True:
            await asyncio.sleep(0.001)

    timer = asyncio.create_task(tick())
    stack = AsyncExitStack()
    app = None

    async def open_app(cookies=None):
        nonlocal app
        app = create_app(workspace, cache_dir)
        await stack.enter_async_context(app.router.lifespan_context(app))
        return await stack.enter_async_context(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://classifier.test", cookies=cookies,
        ))

    try:
        client = await open_app()
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        pipe, _ = await asyncio.get_running_loop().connect_read_pipe(lambda: protocol, sys.stdin)
        respond({"ready": True})
        try:
            while line := await reader.readline():
                request = json.loads(line)
                request_id = request["id"]
                try:
                    if request.get("operation") == "close":
                        respond({"id": request_id, "closed": True})
                        break
                    if request.get("operation") == "restart":
                        cookies = client.cookies
                        await stack.aclose()
                        stack = AsyncExitStack()
                        client = await open_app(cookies)
                        respond({"id": request_id, "restarted": True})
                        continue
                    if request.get("download_to"):
                        download_request = client.build_request(request.get("method", "GET"), request["path"],
                                                                headers=request.get("headers", {}))
                        result = await asyncio.wait_for(download_to_disk(app, download_request, request["download_to"]),
                                                        timeout=120)
                        respond({"id": request_id, **result})
                        continue
                    response = await asyncio.wait_for(client.request(
                        request.get("method", "GET"), request["path"],
                        content=base64.b64decode(request["body_base64"]) if "body_base64" in request else request.get("body"),
                        headers=request.get("headers", {}),
                    ), timeout=120)
                    respond({"id": request_id, "status": response.status_code,
                             "headers": dict(response.headers),
                             "body": base64.b64encode(response.content).decode()})
                except Exception as exc:
                    respond({"id": request_id, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            pipe.close()
    finally:
        await stack.aclose()
        timer.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache"))
    args = parser.parse_args()
    asyncio.run(main(args.workspace, args.cache_dir))
