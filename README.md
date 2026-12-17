# sortfish

Train small, task-specific text and image classifiers from your own labeled examples. Run sortfish on infrastructure you control to keep training data in your workspace. Review results on held-out examples, then serve predictions from the workspace API or export a standalone Python or ONNX bundle for offline CPU inference.

## Quickstart

Python 3.11+ and Node.js 20.19+ or 22.12+ are required. Run from the repository root:

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-export.txt
npm --prefix frontend ci
./run.sh
```

Open http://127.0.0.1:8000 for the homepage and pricing. Select **Open Studio** or visit `/studio` to create a classifier. The first training run downloads the required prediction files; later runs reuse the cache.

## Documentation

The [documentation directory](docs/README.md) contains the full guides:

- [Getting started](docs/getting-started.md) — setup, dataset requirements, and training.
- [Image classification](docs/image-classification.md) — labeled images, evaluation, predictions, and downloads.
- [API reference](docs/api-reference.md) — authentication, endpoints, limits, and errors.
- [Exports](docs/exports.md) — standalone Python and ONNX bundles with sample code.
- [Plans and pricing](docs/pricing.md) — dataset limits, availability, and plan configuration.
- [Hosting](docs/hosting.md) — deployment, HTTPS, storage, and workspace authentication.
- [Development](docs/development.md) — code map, development workflow, and checks.
- [Architecture](docs/web-ui.md) — workspace lifecycle and private API routes.
- [Evaluation](docs/evaluation.md) — validation approach and example results.

The running application also serves `/api-reference` and `/v1/openapi.json`.

Contributor and coding-agent guidance is in [AGENTS.md](AGENTS.md).

## Data attribution

SplitEasy contributors, [Indian Payment SMS Corpus](https://github.com/skyaara/indian-payment-sms-dataset), v0.2.0, CC BY 4.0. See [download notes](data/raw/indian-payment-sms/README.md), [license](data/raw/indian-payment-sms/LICENSE.txt), and [preparation notes](data/processed/README.md).

New to training? Studio offers an optional [guided tutorial](docs/fish-examples.md) using small image and text datasets, from validation through training and prediction.
