# Development

Run commands from the repository root. Start with the [local setup](getting-started.md), then install the development dependencies.

```sh
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run test:integration
```

Integration checks require cached prediction files for both text and images and use a real background worker, with the built React app in a DOM environment. Browser checks use `npm --prefix frontend run test:e2e` against a running server; set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` if needed. They cover text and image uploads, held-out evaluation, hosted predictions, complete exports, and restart. Small local encoder fixtures in the Python suite check correctness without establishing real-world accuracy. See [architecture and development notes](web-ui.md).

## Frontend development

Keep the Python service running on port 8000 and start Vite:

```sh
npm --prefix frontend run dev
```

Vite proxies `/api` and `/v1` requests to the Python service. Rebuild the frontend to serve changes through Python.

## Code map

The product name is **sorteazy**. The Python module remains `easy_classifiers`, and existing `EASY_CLASSIFIERS_*` operator settings, API-key prefixes, and session cookies retain their technical names for compatibility. API client examples use `SORTEAZY_API_KEY` as a server environment variable for the bearer key.

| Location | Responsibility |
| --- | --- |
| `easy_classifiers/data.py` | CSV validation, labels, grouping, and splits. |
| `easy_classifiers/features.py`, `linear.py`, `pipeline.py` | Text representations, training, and evaluation; image_data.py, image_processing.py, image_features.py add image manifests, shared preprocessing, and frozen image features. |
| `easy_classifiers/classifier.py` | Reusable in-process predictions. |
| `easy_classifiers/decisions.py` | Validation and typed views of a classifier's learned label probabilities. |
| `easy_classifiers/workspace.py`, `web_worker.py` | Persistent datasets, training jobs, keys, and sessions. |
| `easy_classifiers/web.py`, `reference.py`, `plans.py` | Workspace routes, hosted predictions, OpenAPI, and server-controlled plan limits. |
| `easy_classifiers/exports.py`, `bundle_runtime.py` | Portable Python and ONNX bundles; image_exports.py and image_bundle_runtime.py cover image bundles. |
| `frontend/src/` | Public homepage, pricing, Builder, classifier library, developer tools, and API reference page. |
| `tests/`, `frontend/tests/` | Python, interface, integration, and browser checks. |

## Local state and generated files

`.web/` contains workspace data, including datasets, runs, session records, and API-key hashes. `.cache/` contains downloaded prediction files and cached text representations. `frontend/dist/`, `frontend/test-results/`, and generated export archives are build or test outputs. Keep these generated files and secrets out of version control.

Architecture and private workspace routes are documented in [web-ui.md](web-ui.md). Repository contributor guidance is in [AGENTS.md](../AGENTS.md).
