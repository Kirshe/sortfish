# Working on Easy Classifiers

## Project scope

Easy Classifiers is a Python text-classification service with a React/Vite interface. Users upload labeled CSV examples, train a classifier, inspect its evaluation, and use it through classifier-scoped API keys or standalone Python and ONNX bundles.

Keep training and prediction flows understandable to end users. Training-method choices and foundation-model names do not belong in user-facing copy or code examples. Preserve internal encoder identity and preprocessing metadata where they are needed for reproducible predictions. Retain compatibility with existing saved artifacts when changing their formats; retired training methods should not reappear in the product.

## Repository layout

- `easy_classifiers/`: dataset validation, training, evaluation, prediction, persistence, exports, and HTTP service.
- `frontend/src/`: public homepage and pricing, Builder, classifier library, prediction playground, API-key management, and API reference.
- `tests/`: Python checks and the ASGI transport used by frontend integration checks.
- `frontend/tests/`: interface, production integration, and browser checks.
- `docs/`: project documentation; start at [docs/README.md](docs/README.md).
- `examples/`, `data/`: example datasets, preparation scripts' inputs, and attribution.
- `artifacts/`: saved example classifiers and evaluation reports.
- `Dockerfile`, `compose.yaml`, `Caddyfile`: hosted deployment configuration.

See [development](docs/development.md) for a more detailed code map and [architecture](docs/web-ui.md) for the service lifecycle.

## Setup and commands

Run commands from the repository root. Use the project virtual environment for Python commands.

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m easy_classifiers serve
```

For frontend development, keep the Python service running on port 8000 and run `npm --prefix frontend run dev`. Vite proxies `/api` and `/v1` to that service.

## Implementation guidance

- Keep dataset handling, training, and prediction logic reusable by the CLI, worker, HTTP service, and exports; avoid separate implementations with different behavior.
- Keep related examples in the same group across train/test and validation splits. Fit learned preprocessing and select training parameters using training data only. Do not use test labels to tune a classifier.
- Preserve saved label order, binary and multiclass prediction behavior, and rejection of overlong inputs without silent truncation. Do not describe probability scores as calibrated confidence.
- Preserve the server-enforced plan limits: Free allows 20 CSV records per dataset. Check uploads, validation, and new training runs against the operator-controlled plan; client requests cannot upgrade it. Paid plan cards are previews until billing is implemented.
- Keep hosted workspace administration separate from the public prediction API. Classifier keys must remain scoped to one classifier, stored as hashes, shown only at creation, and revocable immediately. Never include real keys or workspace access tokens in code, fixtures, logs, or documentation.
- Run one application server and its serial training worker per workspace. Do not imply the deployment provides separate customer accounts or workspace isolation that it does not implement.
- Keep exported bundles usable without this repository or a connection to the service. The standalone runtime must not import application modules. Include the required prediction weights, tokenizer, loader, dependencies, and working examples.
- ONNX exports must cover encoding and classification, preserve dynamic batch and sequence dimensions, and be checked against the original predictions.
- Keep the public API reference page, OpenAPI specification, and written API documentation aligned when changing the contract.

## Verification

Choose checks appropriate to the change. Documentation-only edits need link and command-reference checks rather than training or browser runs.

```sh
.venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run build
```

For workflow changes, run the relevant integration checks:

```sh
npm --prefix frontend run test:integration
npm --prefix frontend run test:e2e
```

The production integration check requires cached prediction files and exercises a real background worker. Browser checks require a running service and Chromium; `PLAYWRIGHT_CHROMIUM_EXECUTABLE` selects an existing browser. Export checks require the dependencies in `requirements-export.txt`, which are included by `requirements-dev.txt`.

Report what was verified and any checks that could not be run. Distinguish a prepared deployment from a publicly running service.

## Documentation and generated files

Store project guides in `docs/` and link them from [docs/README.md](docs/README.md). Keep the root README concise. Leave dataset-specific notes and evaluation reports alongside their source data or artifacts.

Update documentation with behavior changes, including API examples, export instructions, and hosting limits. Use placeholders or environment variables for secrets. Describe benchmark scope and limitations accurately; synthetic examples do not establish production performance.

Treat `.web/` as persistent workspace state and `.cache/` as downloaded prediction files and cached representations. Preserve existing local state and unrelated changes. Keep virtual environments, frontend dependencies, built assets, test outputs, generated export archives, and secrets out of version control.
