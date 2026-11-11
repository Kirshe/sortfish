# Getting started

Run the commands below from the repository root.

Python 3.11+ and Node.js 20.19+ or 22.12+ are required.

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-export.txt
npm --prefix frontend ci
./run.sh
```

After the initial setup, use `./run.sh` to rebuild the frontend and start the service. The script uses the project virtual environment and passes arguments to `serve`, for example `./run.sh --port 8080`. Press Ctrl+C to stop the service and its training worker.

Open http://127.0.0.1:8000 for the homepage and pricing, then select **Open Studio** (or visit `/studio`). The first training run downloads the prediction files; later runs reuse the cache. Training and prediction run on CPU by default. Data, immutable training snapshots, API-key hashes, and run history live in `.web/`; downloaded prediction files live in `.cache/`. Keep both directories to preserve your workspace.

1. Select **Text classification** and upload a UTF-8 CSV with text and label columns, or try an included dataset. For labeled photos, select **Image classification** and follow the [image workflow](image-classification.md).
2. Map the columns and validate the examples.
3. Train the classifier. Training settings are chosen automatically.
4. Review per-label performance, the confusion matrix, and mistakes. Try new texts.
5. Create a classifier API key or download a complete export under **Connect your decision model**.

Each text has one label. Labels are discovered from your data. Optional `id` and `group_id` columns retain identities and keep related examples together during evaluation. Exact duplicate texts share a group automatically. Each label needs at least three independent groups for the default split; this is a minimum to run training, not enough to establish reliable quality.

Use category labels for routing, two outcomes for yes/no checks, or ordered labels for scoring. Each classifier learns one decision task from your examples.

When your classifier is ready, use the [decision and batch prediction API](api-reference.md) or [download a standalone bundle](exports.md). To run a public service, see [hosting](hosting.md).

The Free plan accepts up to **20 samples per dataset**. One labeled image or CSV record is one sample, even when its quoted text spans several lines; headers and empty lines do not count. Uploads above the limit are rejected without saving or truncating the dataset. The 18-sample support-ticket example fits Free; the 99-sample banking example requires a higher plan. See [plans and pricing](pricing.md).
