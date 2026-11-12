# Hosting sortfish

The included deployment serves a shared training service and a versioned prediction API through FastAPI. Email/password accounts protect Studio, with server-side ownership checks on uploaded datasets, trained classifiers, exports, and API-key management. Each classifier has separately revocable prediction keys stored as SHA-256 hashes. See [accounts and authentication](authentication.md) for signup, sessions, and compatibility with existing data.

## Docker with HTTPS

Use a Linux server with Docker Compose, persistent disk, and enough CPU memory for training, inference, and export. Start with at least 8 GB RAM and 10 GB free disk; measure resource use for your workload. Complete exports are cached on disk and include all prediction weights. Export preparation is serialized within the server process.

1. Copy `.env.example` to `.env`.
2. Optionally generate an operator workspace token with `python -c 'import secrets; print(secrets.token_urlsafe(48))'` and put it in `EASY_CLASSIFIERS_ADMIN_TOKEN`. Tokens must contain at least 32 characters. This grants access to all saved data, including historical data that predates accounts. Account login works without it.
3. Replace `DOMAIN=your-domain.example` in `.env` with your chosen domain and point its DNS at your server.
4. Allow incoming TCP 80 and 443.
5. Run `docker compose --profile public up -d --build`.
6. Open your configured HTTPS domain, open Studio, and create an account. Train a classifier, create a prediction key, and copy its API example. Use **Administrator sign in** for operator access to historical data.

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

Place this behind an HTTPS reverse proxy. Run one application process per workspace; it owns one serial training worker. Do not configure multiple Uvicorn workers against the same workspace. Accounts share storage, compute, and plan configuration. Separate deployments are required for independent customer infrastructure.

Studio includes an optional training tutorial with small image and text datasets. Tutorial actions require workspace authentication and use the same plan limits and serial worker as other training runs. No API key is pre-created. See the [Studio tutorial](fish-examples.md).

The server needs outbound access for the first prediction-file download for each input type. Image training caches its prediction files separately from text training. Image requests have a 50 MiB streaming limit, a 5 MiB per-file limit, and a 16-megapixel decoded limit. Configure any additional reverse proxy to allow these multipart requests while retaining authentication. Image ZIPs share the 50 MiB request limit and may expand to at most 50 MiB; their manifests count against the same dataset quota. ZIP entries are read without extracting paths onto disk. Image decoding and training use bounded batches; measure CPU, memory, and export latency for representative workloads. Once cached, select the downloaded-files-only option in training to avoid downloads. ONNX exports are checked against the Python predictions before being made available.

## Configuration

| Setting | Purpose |
| --- | --- |
| `EASY_CLASSIFIERS_ADMIN_TOKEN` | Optional operator workspace token, at least 32 characters; grants access to all saved data. |
| `EASY_CLASSIFIERS_JWT_SECRET` | Optional account JWT signing key, at least 32 characters; defaults to a generated key persisted in SQLite. |
| `EASY_CLASSIFIERS_RATE_LIMIT` | Requests per prediction key per minute; defaults to 60. |
| `EASY_CLASSIFIERS_PLAN` | Server-controlled workspace plan: `free` (20 samples/dataset), `pro` (2,000), or `business` (20,000). Defaults to `free`; this is not a billing integration. |
| `DOMAIN` | Domain used by the Docker HTTPS proxy. |
| `--workspace` | Persistent datasets, runs, API-key hashes, sessions, and exports. |
| `--cache-dir` | Downloaded prediction files and cached text and image representations. |

API keys are shown only on creation. A key is scoped to one classifier and cannot administer the workspace. Key revocation is immediate. Account JWTs and legacy operator session cookies are HttpOnly, SameSite=Strict, secure over HTTPS, and expire after 12 hours. Signing out revokes the session immediately. Rotating the operator token requires restarting the server and invalidates operator browser sessions. Account JWTs use their own signing key.

Registration is open to anyone who can reach the service. Email verification, password reset, social login, organization roles, isolated customer infrastructure, billing, a public training API, usage-based payments, and an SLA are not included. The API reference at `/api-reference` and OpenAPI at `/v1/openapi.json` are public; predictions always require a classifier key. This remains a conventional Python deployment: switching to FastAPI does not move model execution, subprocess training, or persistent files into Cloudflare Workers.

The public homepage is `/`, Studio is `/studio`, and `/pricing` opens the homepage at the pricing section. `/api/plans` exposes the public plan catalog without workspace access. Paid prices are a preview; there is no checkout or subscription management. See [plans and pricing](pricing.md).
