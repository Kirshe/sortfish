# Development

Run commands from the repository root. Start with the [local setup](getting-started.md), then install the development dependencies.

```sh
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run test:integration
```

Integration checks require cached prediction files for both text and images and use a real background worker, with the built React app in a DOM environment. Browser checks use `npm --prefix frontend run test:e2e` against a running server; set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` if needed. They cover manual text samples, CSV imports, manual image uploads, ZIP image imports, held-out evaluation, hosted predictions, complete exports, and restart. Small local encoder fixtures in the Python suite check correctness without establishing real-world accuracy. See [architecture and development notes](web-ui.md).

## Real-photo workflow check

The opt-in photo check uses two classes, cat and dog, from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) through its [image-dataset mirror](https://huggingface.co/datasets/timm/oxford-iiit-pet). The dataset is distributed under CC BY-SA 4.0 and the original image owners retain copyright. The preparation command downloads 30 unmodified images into the ignored `.cache/image-flow-real-photos/` directory, with attribution, source IDs, and content hashes. It selects 20 dataset images and 10 separate prediction inputs without measuring their classifier results.

```sh
.venv/bin/python scripts/prepare_image_smoke.py
npm --prefix frontend run build
```

Start an isolated local workspace in another terminal, keeping existing workspace state separate:

```sh
.venv/bin/python -m easy_classifiers serve \
  --workspace /tmp/sortfish-photo-smoke --port 8018
```

Then run the browser check:

```sh
EASY_CLASSIFIERS_URL=http://127.0.0.1:8018 \
  npm --prefix frontend run test:real-images
```

Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to an installed browser if necessary. `IMAGE_SMOKE_MANIFEST` can select another manifest prepared by the script. The check verifies a folder-labeled ZIP upload, rejection of a one-class dataset, training, held-out evaluation, new-image playground and API predictions, Python and ONNX download parity, reopening a saved classifier, and key revocation. Extracted bundles predict on CPU in isolated Python processes without application imports or network access. Reports, ZIP downloads, and screenshots stay in ignored `frontend/test-results/real-images/` by default; set `IMAGE_SMOKE_OUTPUT` to choose a separate directory. API-key secrets are not written into the report.

The uploaded 20-image dataset produces 16 fitted images and four held-out images under the default split. The separate 10-photo check exercises prediction and export consistency. Exact image hashes differ, but subject-level relationships are unknown. These small checks establish workflow behavior, not production accuracy. Network downloads are never part of the default unit-test suite.

## Frontend development

Keep the Python service running on port 8000 and start Vite:

```sh
npm --prefix frontend run dev
```

Vite proxies `/api` and `/v1` requests to the Python service. Rebuild the frontend to serve changes through Python.

## Code map

The product name is **sortfish**. The Python module remains `easy_classifiers`, and existing `EASY_CLASSIFIERS_*` operator settings, API-key prefixes, and session cookies retain their technical names for compatibility. API client examples use `SORTFISH_API_KEY` as a server environment variable for the bearer key.

| Location | Responsibility |
| --- | --- |
| `easy_classifiers/data.py` | CSV validation, labels, grouping, and splits. |
| `easy_classifiers/features.py`, `linear.py`, `pipeline.py` | Text representations, training, and evaluation; image_data.py, image_archives.py, image_processing.py, image_features.py add image manifests, bounded ZIP imports, shared preprocessing, and frozen image features. |
| `easy_classifiers/classifier.py` | Reusable in-process predictions. |
| `easy_classifiers/decisions.py` | Validation and typed views of a classifier's learned label probabilities. |
| `easy_classifiers/workspace.py`, `web_worker.py` | Persistent datasets, training jobs, keys, and sessions. |
| `easy_classifiers/auth.py` | Email/password accounts, Argon2id hashes, revocable JWT sessions, authentication rate limits, and resource ownership. |
| `easy_classifiers/web.py`, `reference.py`, `plans.py` | FastAPI workspace routes and authorization dependencies, hosted predictions, OpenAPI, and server-controlled plan limits. |
| `easy_classifiers/exports.py`, `bundle_runtime.py` | Portable Python and ONNX bundles; image_exports.py and image_bundle_runtime.py cover image bundles. |
| `frontend/src/` | Public homepage, pricing, Builder, classifier library, developer tools, and API reference page. |
| `tests/`, `frontend/tests/` | Python, interface, integration, and browser checks, including manual text entry and ZIP image imports. |

## Local state and generated files

`.web/` contains workspace data, including datasets, runs, session records, and API-key hashes. `.cache/` contains downloaded prediction files and cached text representations. `frontend/dist/`, `frontend/test-results/`, and generated export archives are build or test outputs. Keep these generated files and secrets out of version control.

Architecture and private workspace routes are documented in [web-ui.md](web-ui.md). Repository contributor guidance is in [AGENTS.md](../AGENTS.md).

Studio tutorial components live in `frontend/src/tutorial.jsx`. They use the normal dataset validation and training endpoints with example datasets from `easy_classifiers/example_catalog.py`. Sources, tutorial behavior, and saved-artifact compatibility are documented in the [Studio tutorial](fish-examples.md).
