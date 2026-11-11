# Hosting sortfish

The included deployment serves one workspace and a versioned prediction API. Workspace access tokens protect uploads, training, exports, and API-key management. Each classifier has separately revocable prediction keys stored as SHA-256 hashes.

## Docker with HTTPS

Use a Linux server with Docker Compose, persistent disk, and enough CPU memory for training, inference, and export. Start with at least 8 GB RAM and 10 GB free disk; measure resource use for your workload. Complete exports are cached on disk and include all prediction weights. Export preparation is serialized within the server process.

1. Copy `.env.example` to `.env`.
2. Generate a workspace access token with `python -c 'import secrets; print(secrets.token_urlsafe(48))'` and put it in `EASY_CLASSIFIERS_ADMIN_TOKEN`. Tokens must contain at least 32 characters.
3. Replace `DOMAIN=your-domain.example` in `.env` with your chosen domain and point its DNS at your server.
4. Allow incoming TCP 80 and 443.
5. Run `docker compose --profile public up -d --build`.
6. Open your configured HTTPS domain and sign in using the workspace access token. Train a classifier, create a prediction key, and copy its API example.

Caddy obtains and renews TLS certificates. The application port is bound only to the server's loopback interface. The proxy preserves the public host and scheme so secure session cookies work. The proxy is the only network peer of the application container; Uvicorn's forwarded headers are enabled for that peer by the container's proxy configuration.

The repository prepares the domain configuration; it does not register the domain, update DNS, or publish the service. The public URL becomes available after those deployment steps are complete.

The named `classifier_data` volume stores datasets, SQLite metadata, prediction files, and exports. Back up the entire volume consistently, including SQLite WAL files, or stop the service while copying it. `docker compose down` preserves volumes; `docker compose down -v` deletes them.

Without public HTTPS, `docker compose up -d --build` exposes the workspace at http://127.0.0.1:8000 on the server for local development or an SSH tunnel.

## Run Python directly

Build the frontend and install `requirements-export.txt`, then:

```sh
export EASY_CLASSIFIERS_ADMIN_TOKEN='YOUR_RANDOM_WORKSPACE_SECRET'
.venv/bin/python -m easy_classifiers serve \
  --host 0.0.0.0 --port 8000 \
  --workspace /path/to/persistent/workspace \
  --cache-dir /path/to/persistent/cache
```

Place this behind an HTTPS reverse proxy. Run one application process per workspace; it owns one serial training worker. Do not configure multiple Uvicorn workers against the same workspace. Separate deployments are required for independent customer workspaces.

The image and text fish classifiers ship as small saved heads and appear in every workspace. They share the normal authentication, API-key, and export behavior; no example API key is pre-created. First use still requires their cached prediction files. See [fish examples](fish-examples.md).

The server needs outbound access for the first prediction-file download for each input type. Image training caches its prediction files separately from text training. Image requests have a 50 MiB streaming limit, a 5 MiB per-file limit, and a 16-megapixel decoded limit. Configure any additional reverse proxy to allow these multipart requests while retaining authentication. Image ZIPs share the 50 MiB request limit and may expand to at most 50 MiB; their manifests count against the same dataset quota. ZIP entries are read without extracting paths onto disk. Image decoding and training use bounded batches; measure CPU, memory, and export latency for representative workloads. Once cached, select the downloaded-files-only option in training to avoid downloads. ONNX exports are checked against the Python predictions before being made available.

## Configuration

| Setting | Purpose |
| --- | --- |
| `EASY_CLASSIFIERS_ADMIN_TOKEN` | Workspace access token, at least 32 characters; required for public binds. |
| `EASY_CLASSIFIERS_RATE_LIMIT` | Requests per prediction key per minute; defaults to 60. |
| `EASY_CLASSIFIERS_PLAN` | Server-controlled workspace plan: `free` (20 samples/dataset), `pro` (2,000), or `business` (20,000). Defaults to `free`; this is not a billing integration. |
| `DOMAIN` | Domain used by the Docker HTTPS proxy. |
| `--workspace` | Persistent datasets, runs, API-key hashes, sessions, and exports. |
| `--cache-dir` | Downloaded prediction files and cached text and image representations. |

API keys are shown only on creation. A key is scoped to one classifier and cannot administer the workspace. Key revocation is immediate. Session cookies are HttpOnly, SameSite=Strict, secure over HTTPS, and expire after 12 hours. Signing out revokes the session. Rotating the workspace access token requires restarting the server and automatically invalidates existing browser sessions.

This deployment does not include per-user registration, organization isolation, billing, a public training API, usage-based payments, or an SLA. The API reference at `/api-reference` and OpenAPI at `/v1/openapi.json` are public; predictions always require a classifier key.

The public homepage is `/`, Studio is `/studio`, and `/pricing` opens the homepage at the pricing section. `/api/plans` exposes the public plan catalog without workspace access. Paid prices are a preview; there is no checkout or subscription management. See [plans and pricing](pricing.md).
