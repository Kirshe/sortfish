# Web interface proposal

This is a design for the next implementation. The current project provides a
CLI and reusable Python inference API; HTTP routes and a frontend are not yet
implemented.

## User workflow

1. Create a project with a name, such as "Support ticket routing".
2. Upload a CSV. Preview rows and select the text, label, and optional group
   columns. Show label counts and actionable validation errors before training.
3. Train with a default frozen ModernBERT encoder. Show phases for model loading,
   encoding, fitting, and evaluation. Keep regularization choices automatic;
   expose encoder/device and split settings as advanced options.
4. Review accuracy, macro-F1, per-label precision/recall, a confusion matrix,
   and misclassified held-out examples. Show how many independent groups were
   tested so tiny datasets do not look more conclusive than they are.
5. Try individual texts or upload a batch. Display a label and class scores.
6. Download the classifier and reports. Explain that a ModernBERT JSON head
   requires the pinned encoder and runtime; offer an optional complete bundle
   later for users who need offline deployment.

Start with CSV upload and a prediction playground. An in-browser labeling
editor can follow once this path works end to end.

## Suggested architecture

Use a React frontend, a Python FastAPI backend, a single training worker, SQLite
for project/run metadata, and local directories for datasets and model artifacts.
This is an initial single-user or local application design. React can be built
as a client-only app; see the [official React setup guidance](https://react.dev/learn/creating-a-react-app).

```mermaid
flowchart LR
    Browser[Browser UI] --> API[Python API]
    API --> DB[(SQLite: projects and runs)]
    API --> Files[Datasets and model artifacts]
    API --> Jobs[Persisted training jobs]
    Jobs --> Worker[Python training worker]
    Worker --> Core[Existing embedding and training pipeline]
    Core --> Files
    Worker --> DB
    API --> Inference[Loaded classifiers for predictions]
```

Training should return a run ID immediately and execute outside the request
handler. A single worker that claims pending jobs from SQLite is sufficient for
the first version. Poll run status from the browser; add server-sent progress
events later if useful. Persist queued/running/completed/failed states and
errors. A restart should mark interrupted runs and allow an explicit retry that
can reuse cached embeddings.

FastAPI's [background-task guidance](https://fastapi.tiangolo.com/tutorial/background-tasks/#caveat)
distinguishes substantial background computation from small response-following
tasks. A dedicated worker also makes job state and resource use easier to
control. Add a distributed job queue only when multiple machines or concurrent
training demand it.

Keep loaded encoder instances available across inference requests instead of
loading weights for every prediction. FastAPI documents shared ML-model loading
through its [application lifespan](https://fastapi.tiangolo.com/advanced/events/).
The current `Classifier` object supports repeated predictions on one model;
sharing a single encoder across several classifier heads is a future optimization.
Limit concurrency to fit available memory and avoid competing encoding jobs.

## Proposed API

| Route | Purpose |
| --- | --- |
| `POST /projects` | Create a project. |
| `POST /projects/{id}/datasets` | Upload a CSV and preview its columns. |
| `POST /datasets/{id}/validate` | Map columns and validate labels/groups. |
| `POST /projects/{id}/runs` | Queue training with an immutable dataset snapshot and settings. |
| `GET /runs/{id}` | Read state, phase, progress, errors, and resulting model ID. |
| `GET /runs/{id}/report` | Read metrics and held-out predictions. |
| `POST /models/{id}/predict` | Classify a list of texts with a loaded model. |
| `GET /models/{id}/download` | Download the head, label mapping, and encoder metadata. |

Every training run gets its own output directory. Store the dataset fingerprint,
split, settings, model revision, and artifact paths with the run. Store uploaded
files under generated IDs rather than client-provided paths. Expose progress
through explicit pipeline callbacks instead of parsing CLI output. Reuse the
same data validation, grouped splitting, `train_one`, artifact writing, and
`Classifier.predict` logic behind both interfaces.

## Implementation order

1. Add a reusable training service with progress callbacks and persistent run
   records, wrapping the existing core.
2. Add upload/validation, job status, reports, and prediction HTTP routes.
3. Build the upload, training, results, and playground screens.
4. Verify one complete upload-to-export workflow with a small multiclass dataset
   and the SMS example.
