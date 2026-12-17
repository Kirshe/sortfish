# Workspace architecture

The React/Vite Studio connects to a FastAPI API. A separate serial worker trains classifiers. SQLite stores dataset metadata, runs, accounts, password hashes, ownership records, sessions, API-key hashes, and rate-limit buckets. Files store uploaded datasets, immutable training snapshots, and prediction artifacts.

## Development

```sh
uv pip install --python .venv/bin/python -r requirements-export.txt
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m easy_classifiers serve
```

For frontend development, run `npm --prefix frontend run dev` while the Python service runs on port 8000. Vite proxies `/api` and `/v1` requests. Production serves the built UI, API reference, and prediction endpoints from the same origin.

## Lifecycle

Training returns a run ID immediately. The worker claims queued jobs transactionally, reports progress, and writes results. Leaving the page does not interrupt training. On restart, interrupted jobs are marked failed and may be retried. Training uses downloaded prediction files and caches text or image representations. Dataset input_type selects the encoder automatically. Image datasets store manifests and image blobs; queued runs copy both into immutable snapshots. Existing datasets and classifiers without input_type default to text.

Inference runs in a thread pool with serialized model access. The server keeps one classifier in memory between requests. Training has its own prediction instance in the worker process. Run one application server per workspace.

Exports are prepared in a thread pool, serialized within the server process, and cached by artifact hash. ZIP files are streamed from disk. A Python export includes local weights; an ONNX export includes an end-to-end prediction graph and is checked against Python predictions at multiple batch and sequence lengths. Both include a standalone runtime, text tokenization or image preprocessing, examples, and dependency requirements. Image ONNX graphs accept dynamic batches of [3,224,224] pixel tensors; text graphs retain dynamic batch and sequence dimensions. Image bundles omit training images and share the hosted preprocessing implementation.

## Private workspace routes

Local and hosted deployments require an account session for private `/api/` routes. Signup and login create a revocable 12-hour JWT in an HttpOnly cookie. Ownership checks restrict datasets, runs, exports, and key management to their owner. The optional operator token retains access to all existing and account-owned data. Health, plans, session status, signup, login, and logout are public; unsafe cross-origin workspace requests are rejected. See [accounts and authentication](authentication.md) for the full contract and limits. FastAPI's combined schema and interactive documentation require login at `/api/openapi.json` and `/api/docs`; the prediction-only schema remains public at `/v1/openapi.json`.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/api/plans` | Public plan catalog and billing availability; no workspace login required. |
| GET | `/api/health` | Server and worker status. |
| GET / POST / DELETE | `/api/session` | Read auth status, operator sign-in, or revoke the browser session. |
| POST | `/api/auth/signup` | Create an email/password account and sign in. |
| POST | `/api/auth/login` | Sign in to an existing account. |
| POST | `/api/auth/logout` | Immediately revoke the current session. |
| GET | `/api/auth/me` | Read the current account or operator identity. |
| GET | `/api/workspace` | Account-visible runs, configuration, and optional sample datasets; `models` is retained as an empty compatibility field. |
| POST | `/api/datasets` | Upload `{name, filename, csv}` for text. |
| POST | `/api/datasets/text` | Validate and save manual `{name, examples: [{text, label, group_id?}]}` using normal CSV validation and grouping. |
| POST | `/api/datasets/images` | Upload multipart name, JSON manifest (label and optional group_id per image), and repeated images files. Validates the complete dataset. |
| POST | `/api/datasets/images/zip` | Upload multipart `name` and one `archive` ZIP with one folder per label or a label CSV and images. Reads entries without path extraction and reuses normal image validation. |
| GET | `/api/datasets/{dataset_id}/images/{image_id}` | Authenticated processed image preview. |
| GET | `/api/models/{model_id}/images/{image_id}` | Authenticated run-snapshot image preview for mistake review. |
| GET | `/api/datasets/{id}` | Dataset and validation summary. |
| POST | `/api/datasets/{id}/validate` | Map text, label, and optional identity columns. |
| POST | `/api/examples/{id}` | Load an included dataset. |
| POST | `/api/runs` | Queue `{dataset_id, name?, offline?, seed?}`. |
| GET | `/api/runs/{id}` | Training progress and outcome. |
| GET | `/api/models/{id}/report` | Evaluation report. |
| POST | `/api/models/{id}/predict` | Browser prediction preview. |
| POST | `/api/models/{id}/exports` | Prepare a bundle in the background with `{format}`. |
| GET | `/api/exports/{export_id}` | Read preparation status and the final download URL. |
| GET | `/api/models/{id}/download?format=python` | Complete Python bundle. |
| GET | `/api/models/{id}/download?format=onnx` | Complete ONNX bundle. |
| GET | `/api/models/{id}/download?file=report.json` | Individual evaluation artifact; allowlisted filenames only. |
| GET / POST | `/api/models/{id}/keys` | List keys or create `{name}`. The secret is returned only on creation. |
| DELETE | `/api/models/{id}/keys/{key_id}` | Revoke a classifier key. |

## Public prediction API

The versioned `/v1/models` and `/v1/systemone` endpoints require a classifier API key, including on a local deployment. Keys are scoped to one classifier. The decision endpoint projects the same learned label probabilities into choice, noul, or score answers; instructions do not change the trained task. Rate limits use SQLite transactions, persist across restarts, and apply before inference. `/api-reference` and `/v1/openapi.json` are public. See [the API reference](api-reference.md) and [hosting instructions](hosting.md).

Earlier lexical classifiers remain readable by the internal Python artifact loader, but are retired from the workspace, training CLI, and public API. Internal encoder identity remains in machine-readable artifacts so prediction is reproducible; it is not a user-facing training choice.

## Checks

```sh
.venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run test:integration
```

Python checks cover grouped evaluation, frozen prediction weights, binary and multiclass training, standalone export reloads, dynamic ONNX predictions, workspace authentication, model scope, revocation, persistence, limits, and API responses. Interface checks use a DOM environment. The integration check exercises the built production frontend, real worker, cached prediction files, exports, and restart through an in-process ASGI transport.

For browser rendering checks, start the service and run `npm --prefix frontend run test:e2e`. Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to use an existing browser. Artifacts are saved under `frontend/test-results/`.

## Homepage and dataset quotas

The public homepage at `/` introduces the workflow, offers an illustrative interactive example, and displays the server’s plan catalog. `/pricing` links directly to its pricing section. The existing Builder is served at `/studio`; both pages use the same React build and service origin.

`plans.py` defines the catalog and resolves the operator-controlled `EASY_CLASSIFIERS_PLAN`. Workspace validation enforces the sample limit on uploads, column validation, and training of saved datasets. Free is limited to 20 CSV records or 20 labeled images per dataset; inputs are rejected rather than silently truncated. Client requests cannot change the workspace plan. Paid pricing is marked as coming soon because payment processing is not connected.

The optional Studio tutorial guides a user through loading a fish dataset, explicitly validating it, training a new classifier, reading its evaluation, and trying predictions. It uses the normal private dataset and run endpoints; no training begins until the user selects Train classifier. Browser storage remembers dismissal, while the page holds walkthrough progress. Tutorial-created datasets and runs persist normally. Archived `fish-images`, `fish-text`, and `example-classifier` saved heads stay addressable for existing keys, but do not appear in the personal classifier library or its count. New accounts begin with an empty library; samples are offered as datasets in the Builder. Only the two named tutorial sample photos under `/example-images/{filename}` are public; workspace image previews require authentication. See the [Studio tutorial](fish-examples.md).
