# Documentation

sortfish turns labeled text or image examples into custom classifiers. Use predictions through the API, typed decisions for text, or export a classifier to run independently.

## Guides

| Guide | Contents |
| --- | --- |
| [Getting started](getting-started.md) | Local setup, dataset requirements, and the training workflow. |
| [Studio tutorial](fish-examples.md) | Guided validation, training, evaluation, and prediction using example datasets. |
| [Image classification](image-classification.md) | Labeled images, processed previews, evaluation, prediction API, and portable downloads. |
| [API reference](api-reference.md) | Classifier API keys, typed decisions, batch predictions, responses, limits, and errors. |
| [Exports](exports.md) | Complete Python and ONNX bundles and reusable prediction examples. |
| [Plans and pricing](pricing.md) | Dataset limits, paid-plan previews, and server configuration. |
| [Hosting](hosting.md) | Docker deployment, HTTPS, persistent storage, and authentication. |
| [Accounts and authentication](authentication.md) | Signup, login, JWT sessions, ownership checks, and administrator compatibility. |
| [Development](development.md) | Source layout, frontend development, generated files, and verification. |
| [Architecture](web-ui.md) | Worker lifecycle, persistence, export preparation, and private workspace routes. |
| [Evaluation](evaluation.md) | Grouped holdouts, interpretation of scores, and example performance. |
| [Image classification implementation plan](image-classification-plan.md) | Design and implementation milestones for the image workflow. |

The running service provides a browser API reference at `/api-reference` and its OpenAPI specification at `/v1/openapi.json`.

## Maintaining documentation

Keep project guides in this directory and add new guides to the table above. Keep the repository [README](../README.md) focused on the project introduction, quickstart, and links to these guides. Update the relevant guide when behavior, commands, API contracts, or deployment configuration changes.

Dataset attribution and preparation notes stay with their datasets under `data/`. Evaluation reports stay with their artifacts under `artifacts/`. Link to those files rather than duplicating their contents.

Repository-wide contributor guidance lives in [AGENTS.md](../AGENTS.md).
