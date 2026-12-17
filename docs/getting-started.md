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

Open http://127.0.0.1:8000 for the homepage and pricing, then select **Open Studio** (or visit `/studio`). Choose **Create an account** and enter your email and a password of 12–128 characters. Returning users sign in. Historical data remains accessible through optional administrator sign-in; see [accounts and authentication](authentication.md). The first training run downloads the prediction files; later runs reuse the cache. Training and prediction run on CPU by default. Accounts, data, immutable training snapshots, API-key hashes, and run history live in `.web/`; downloaded prediction files live in `.cache/`. Keep both directories to preserve your workspace.

New to Studio? Start the optional **Image tutorial** or **Text tutorial** to learn with a fish dataset. You’ll review and validate labeled examples, train a new classifier, inspect its evaluation, and make a prediction. Choose **Skip tutorial** to use your own data immediately. See the [Studio training tutorial](fish-examples.md) for details.

1. Select **Text classification** or **Image classification**. Both builders offer **Add examples** and **Import file**.
2. Add classes and labeled examples by hand, import a text CSV, or import an image ZIP with one folder per label. Map text CSV columns if needed, validate the examples, and review the dataset summary. See the [image workflow](image-classification.md) for ZIP layouts and image previews.
3. Train the classifier. Training settings are chosen automatically.
4. Review per-label performance, the confusion matrix, and mistakes on held-out examples. Try new text or images.
5. Create a classifier API key or download a complete export under **Connect your decision model**.

Each text has one label. Labels are discovered from your data. Optional `id` and `group_id` columns retain identities and keep related examples together during evaluation. Exact duplicate texts share a group automatically. Each label needs at least three independent groups for the default split; this is a minimum to run training, not enough to establish reliable quality.

To enter text manually, name at least two classes, choose **Add text sample** for each class, and type your examples into the sample cards. You can edit a sample, change its label, remove it, or assign a related-sample group. Choose **Validate text dataset**, review the counts and examples, then continue to training. Quoted text, commas, Unicode, and line breaks are preserved. Editing a validated sample requires validating again. The same dataset rules and server-controlled sample limits apply to manual entries and CSV imports.

To import text, choose **Import file** and upload a UTF-8 CSV, then select its text and label columns and validate. Included examples remain available from either entry method. The training, evaluation, playground, API-key, and download steps are shared across entry methods.

Use category labels for routing, two outcomes for yes/no checks, or ordered labels for scoring. Each classifier learns one decision task from your examples.

When your classifier is ready, use the [decision and batch prediction API](api-reference.md) or [download a standalone bundle](exports.md). To run a public service, see [hosting](hosting.md).

The Free plan accepts up to **20 samples per dataset**. One labeled image or CSV record is one sample, even when its quoted text spans several lines; headers and empty lines do not count. Uploads above the limit are rejected without saving or truncating the dataset. Both fish examples and the 18-sample support-ticket example fit Free; the 99-sample banking example requires a higher plan. See [plans and pricing](pricing.md).
