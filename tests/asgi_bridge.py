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


async def main(workspace, cache_dir):
    # Some restricted hosts cannot wake an event loop from worker threads.
    # A regular timer keeps the test transport responsive without patching the
    # app's thread pool, filesystem responses, lifespan, or training worker.
    async def tick():
        while True:
            await asyncio.sleep(0.02)

    timer = asyncio.create_task(tick())
    stack = AsyncExitStack()

    async def open_app():
        app = create_app(workspace, cache_dir)
        await stack.enter_async_context(app.router.lifespan_context(app))
        return await stack.enter_async_context(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://classifier.test",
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
                        await stack.aclose()
                        stack = AsyncExitStack()
                        client = await open_app()
                        respond({"id": request_id, "restarted": True})
                        continue
                    response = await asyncio.wait_for(client.request(
                        request.get("method", "GET"), request["path"],
                        content=request.get("body"), headers=request.get("headers", {}),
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
