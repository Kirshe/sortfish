# Local web application

The Studio design is the active React/Vite interface: a wide workspace, horizontal
navigation, cobalt accents, and a contextual summary beside each workflow step.
The standalone design study is retained in `designs/01-studio.html`.

The frontend connects to a Python Starlette API, sharing the existing
CSV validation, grouped splits, training, and `Classifier` inference code. The
server owns one serial training worker in a separate Python process. SQLite
stores datasets and runs; local files store raw/normalized CSVs and artifacts.

Starlette is the ASGI foundation used by FastAPI. This implementation uses it
directly to keep the API dependencies small. It serves the production frontend
and API from one origin. See [Starlette's documentation](https://starlette.dev/)
and [Vite's guide](https://vite.dev/guide/) for the underlying tools.

## Start

From the project root:

```sh
uv pip install --python .venv/bin/python -r requirements-web.txt
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m easy_classifiers serve
```

Open http://127.0.0.1:8000. For development, run `npm --prefix frontend run dev`
in another terminal; Vite proxies API requests to the Python server on port 8000.

## Workflow

1. Name a classifier, upload a CSV, and select its text/label columns. Optional
   ID and group columns keep related examples together. An example dataset can
   be loaded instead.
2. Validate the dataset. Review the preview, class counts, and independent group
   counts. Identical texts share generated groups; grouping does not remove rows.
3. Choose frozen ModernBERT embeddings or TF-IDF and start training. Seed and
   offline mode are available under advanced settings. Device is CPU, batch size
   8, and PyTorch thread count 2 in this initial web version.
4. Review accuracy, macro-F1, per-class metrics, confusion matrix, and mistakes.
   Switch between evaluation by group and by text. The saved head is trained
   only on the training partition, matching these reports.
5. Try new text or a batch of up to 100 texts, one per line.
6. Download the model JSON or an archive with the head, reports, test predictions,
   and split manifest when available. The encoder weights are not part of the
   download and must be available for ModernBERT inference.

## Architecture

```mermaid
flowchart LR
    Browser[React browser UI] --> API[Starlette API]
    API --> DB[(SQLite: datasets and runs)]
    API --> Files[Dataset snapshots and model artifacts]
    Worker[Serial Python worker] --> DB
    Worker --> Core[Existing embedding and training pipeline]
    Core --> Files
    API --> Inference[Loaded classifier for predictions]
    Inference --> Files
```

The server starts its worker during ASGI lifespan and terminates it on shutdown.
Run one server per workspace. The default workspace is `.web/`; cache defaults
to `.cache/`. Both paths are configurable through `serve`.

Training returns a run ID immediately. The worker claims queued jobs
transactionally, reports phase/progress through explicit pipeline callbacks,
and persists results or failure details. Each run receives an immutable copy of
the normalized dataset in its own directory. Browser polling follows progress;
leaving the current view does not stop training. A restarted worker marks
interrupted runs as failed, and the interface allows a new run using the same
dataset and settings. Cached embeddings can be reused.

Inference executes in a thread pool with serialized model access. One classifier
is held in memory between requests; selecting a different classifier replaces
that cached instance. Training and inference have separate encoder instances
because they run in separate processes.

## HTTP API

All routes are prefixed by `/api`. JSON requests are used throughout, including
CSV uploads as UTF-8 strings. Generated IDs determine file locations.

| Route | Purpose |
| --- | --- |
| `GET /health` | Server and worker status. |
| `GET /workspace` | Saved runs, included models/examples, and encoder cache availability. |
| `POST /datasets` | Upload `{name, filename, csv}`; return columns and preview. |
| `GET /datasets/{id}` | Retrieve a dataset and validation summary. |
| `POST /datasets/{id}/validate` | Map `{text, label, group_id?, id?}` to CSV column names. |
| `POST /examples/{id}` | Load and validate `support-tickets` or `credit-debit`. |
| `POST /runs` | Queue `{dataset_id, name?, features, offline, seed?}`. |
| `GET /runs/{id}` | State, phase, progress, settings, error, and result summary. |
| `GET /models/{id}/report` | Full evaluation report for a completed run or included model. |
| `POST /models/{id}/predict` | Classify `{texts: ["..."]}`. |
| `GET /models/{id}/download` | ZIP with artifacts; `?file=model.json` downloads an individual file. |

Training states are `queued`, `running`, `succeeded`, and `failed`. Included
model IDs are `example-modernbert` and `example-tfidf`. For completed training
runs, the model ID is the run ID.

Uploads are limited to 5 MB and 20,000 rows. Validation requires at least two
labels and enough independent groups per label for the default holdout and
training-only cross-validation. Expected input errors return JSON `detail`
messages. Unfinished models cannot be used for prediction or export.

## Verification

```sh
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run build
```

The Python checks include the in-process HTTP upload/train/predict/export
workflow, snapshots, input errors, and persisted failures. React DOM tests
cover CSV mapping, completion transitions, batch predictions, request races,
validation errors, saved classifiers, and escaped label rendering.

For a real browser with the server running:

```sh
npm --prefix frontend exec -- playwright install chromium
npm --prefix frontend run test:e2e
```

Set `EASY_CLASSIFIERS_URL` to test another port, or
`PLAYWRIGHT_CHROMIUM_EXECUTABLE` to select an installed Chromium. The script
captures desktop/mobile screenshots and checks horizontal overflow, reload,
prediction, and model downloads. This environment blocked local TCP sockets
and Chromium startup, so browser/visual QA was not completed here. The build,
React DOM tests, in-process API tests, and real pretrained ModernBERT worker
workflow were verified.

A complete production-code integration check also runs without a TCP server:

```sh
npm --prefix frontend run test:integration
```

It serves the built frontend assets through the actual ASGI application, runs
that production JavaScript in JSDOM, and transports requests to the API over
stdin/stdout. The application's own lifespan starts its real training worker;
training, inference, and exports use the real code and cached encoder. There
are no stubbed API responses or model predictions in this test.

The check uploads a CSV with custom column names, trains a three-label
ModernBERT head, inspects evaluation, predicts single/batch inputs, checks a
validation error, exports and independently reloads the model, restarts the
backend, reopens the persisted classifier, and repeats training/prediction with
TF-IDF. Artifacts, HTML snapshots, and `report.json` are written under
`frontend/test-results/integration/`. The Python environment needs
`requirements-dev.txt`, and the encoder must already be cached. This complements
the browser checks; it does not measure actual layout or browser behavior.
