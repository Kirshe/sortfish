# sortfish

Build custom decision models for your software. Train on labeled text or images, review evaluation results, and call predictions through an API. Text classifiers also provide structured choices, yes/no probabilities, and ordered scores. Export complete Python / ONNX bundles to run predictions independently.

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

Try the included **Fish types** image classifier and **Fish care messages** text classifier in Studio, with prediction playgrounds, API keys, and portable downloads. [Example datasets, attribution, and evaluation scope](docs/fish-examples.md).
