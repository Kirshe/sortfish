# Easy Classifiers

Train small text classifiers with two or more arbitrary labels on frozen
ModernBERT embeddings. Each text has one label. The encoder remains unchanged;
only the linear classification weights and biases train.
A TF-IDF comparison uses the same split, validation procedure, and linear head.
Credit/debit SMS remains the included worked example.

## Web application

The Studio interface uses a spacious layout with horizontal navigation and cobalt
accents. It provides CSV upload and column mapping, label counts and
validation, local training with progress, per-label evaluation, a confusion
matrix, mistakes, single/batch predictions, and model/report downloads. Previous
runs are saved in the workspace. Both included datasets and the previously
trained credit/debit classifiers are available from the interface.

Install the Python web dependencies and build the frontend once (Node.js
20.19+ or 22.12+ is required by Vite):

```sh
uv pip install --python .venv/bin/python -r requirements-web.txt
npm --prefix frontend ci
npm --prefix frontend run build
```

Start the application from the project root:

```sh
.venv/bin/python -m easy_classifiers serve
```

Open **http://127.0.0.1:8000**. One Python server hosts the built UI and API;
it owns a separate serial training worker. Datasets, immutable training
snapshots, run metadata, and generated artifacts are stored in `.web/`, which
is excluded from Git. Use `--port`, `--workspace`, and `--cache-dir` to change
the defaults. Run one server per workspace.

ModernBERT remains the default. Enable "Use cached encoder only" under advanced
settings after the first encoder download, or choose TF-IDF for a run without
an encoder download. Model exports contain the small head, reports, predictions,
and encoder metadata; ModernBERT weights are cached separately.

For frontend development, keep the Python server running and start Vite in
another terminal:

```sh
npm --prefix frontend run dev
```

Vite proxies `/api` requests to port 8000. Rebuild the frontend to serve changes
through the Python server. Implementation and API details are in
[docs/web-ui.md](docs/web-ui.md).

## Setup

Use Python 3.11 or later with a compatible PyTorch wheel. For example, using uv:

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run commands below from the project root. CPU is the default device. Install a
CPU-only PyTorch wheel from https://download.pytorch.org/whl/cpu if you want to
avoid installing CUDA libraries on a CPU-only machine.

## Train your own classifier

Provide a UTF-8 CSV with `text` and `label` columns. Labels are discovered from
the dataset, sorted deterministically, and stored with the trained head. For
example, a support-ticket classifier can use `billing`, `shipping`, and
`technical`. A small synthetic example is in `examples/support-tickets.csv`:

```sh
.venv/bin/python -m easy_classifiers train \
  --csv examples/support-tickets.csv \
  --out artifacts/support-tickets \
  --features modernbert

.venv/bin/python -m easy_classifiers predict \
  --model artifacts/support-tickets/modernbert/model.json \
  --text 'Please send me an invoice for my order.'
```

Use `--features tfidf` for a quick run without downloading an encoder, or
`--features both` to compare both approaches. Use a separate output directory
for each dataset/split. The example demonstrates the workflow, not model quality.

Optional `id` and `group_id` columns retain explicit identities and group related
examples together. Without `id`, row IDs are generated. Without `group_id`,
identical texts (after trimming surrounding whitespace) share a group
automatically. Paraphrases and template variants still need an explicit shared
group ID to keep them together across splits. Conflicting labels for a group
are rejected; supplied ID/group columns must be complete.

At the default 20% holdout, every label needs at least three independent groups:
one for testing and at least two for training-only cross-validation. This is a
minimum to run the procedure, not a sufficient dataset for reliable evaluation.
The training and validation partitions retain every label. Multi-label outputs
(several simultaneous labels per text) require a different training objective.

Two-label tasks use balanced binary logistic regression. Three or more labels
use balanced multinomial logistic regression with softmax. All scores,
per-class metrics, confusion matrices, and CSV probability columns follow the
saved label order. New artifacts use schema version 2; existing version-1
credit/debit artifacts still load with their original predictions.

For Python applications, including a web backend, reuse a loaded classifier:

```python
from easy_classifiers.classifier import Classifier

classifier = Classifier("artifacts/support-tickets/modernbert/model.json", offline=True)
results = classifier.predict(["Please send me my invoice."])
# Each result contains text, label, and a probabilities dictionary.
```

The encoder stays loaded on this object between prediction calls. The web
interface uses this same API for predictions.

## Train and evaluate the SMS example

The downloaded dataset and prepared CSV are already present. Rebuild the CSV
when needed with:

```sh
.venv/bin/python scripts/prepare_credit_debit.py
```

Run both the TF-IDF baseline and frozen ModernBERT classifier:

```sh
.venv/bin/python -m easy_classifiers train
```

The first embedding run downloads the approximately 149M-parameter
[`Alibaba-NLP/gte-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-modernbert-base)
checkpoint. The model card prescribes CLS pooling; we use that representation
and L2-normalize it. No prefix is added. Model files and embeddings are cached
under `.cache/`. The resolved Hub commit, preprocessing, and software versions
are recorded so an incompatible encoder cannot silently reuse the cache or head.

Texts are checked against the checkpoint's context limit, including special
tokens. Oversized inputs fail rather than being truncated. Encoding runs in
evaluation/inference mode with gradients disabled and uses float32 weights.

To run the two approaches independently:

```sh
.venv/bin/python -m easy_classifiers train --features tfidf
.venv/bin/python -m easy_classifiers train --features modernbert
```

Once the model is cached, add `--offline` to avoid network access. You can also
pass `--model-id /path/to/a/local/gte-modernbert-checkpoint`. The local model's
files are fingerprinted and must remain available for predictions. Custom
ModernBERT checkpoints must also be suitable for CLS pooling. The tool does not
automatically select pooling for other architectures.

Other options include `--batch-size 8`, `--device cuda`, `--threads 2`,
`--cache-dir .cache`, and `--out artifacts/credit-debit`.

## Evaluation and outputs

The CSV contains 99 synthetic messages in 33 original seed groups. Credit includes
refunds; debit includes purchases on credit cards. This classifier assumes the
input describes a completed credit or debit. It has no other/unknown class.

The default fixed split (seed 42) contains:

| Partition | Messages | Credit seed groups | Debit seed groups |
| --- | ---: | ---: | ---: |
| Training | 75 | 5 | 20 |
| Test | 24 | 2 | 6 |

Each original seed and all of its numeric variants stay together. Three-fold
validation within the training partition selects L2 regularization from
`1, 0.1, 0.01, 0.001, 0.0001`, using mean seed-level macro-F1. Exact ties favor
stronger regularization. TF-IDF vocabulary and IDF weights are fit separately
inside each validation fold, then on the full training partition. Word unigrams
and bigrams use smoothed IDF and L2 normalization.

The class-balanced logistic head minimizes weighted mean cross-entropy (binary
for two labels, softmax for three or more) plus `l2 * ||weights||² / 2`; biases
are unregularized. PyTorch L-BFGS fits this
small convex model. The test partition does not select regularization or learn
vocabulary. The saved head remains fit to the training partition only, matching
the reported evaluation. There is no automatic refit on the test data.

Outputs under `artifacts/credit-debit/`:

- `split.json`: input fingerprint, fixed split IDs, and seed groups shared by
  both approaches. Reusing the directory with a different split/data fails.
- `tfidf/` and `modernbert/`, each containing `model.json`, `report.json`,
  `report.md`, and `predictions.csv` after that approach completes.

Reports contain message-level and seed-level metrics, per-class precision/recall,
confusion matrices, validation scores, a majority-class baseline, and incorrect
predictions. Seed-level metrics first average probabilities within a group so
three numeric variants are not reported as three independent test examples.

Only eight original seeds are held out, including two credits. Different seeds
may still use similar templates. These are preliminary synthetic-data results,
not evidence of performance across real banks or inboxes. Predicted probabilities
are not calibrated confidence estimates.

## Predict new text

```sh
.venv/bin/python -m easy_classifiers predict \
  --model artifacts/credit-debit/modernbert/model.json \
  --text 'Your account XX1234 was credited with Rs.500.'
```

Repeat `--text` for multiple texts. The command prints JSON labels and every
class probability. The saved encoder revision and preprocessing are reused.
The head is small, but ModernBERT inference still requires the encoder weights.
To try the trained TF-IDF baseline, use its `tfidf/model.json` path instead.

## Verification

### Evaluate the saved classifier on FinEE

```sh
.venv/bin/python -m easy_classifiers evaluate-finee
```

This downloads only the test JSON/JSONL file from
[`Ranjit0034/finee-dataset`](https://huggingface.co/datasets/Ranjit0034/finee-dataset)
and evaluates the existing ModernBERT head without retraining or threshold
tuning. Duplicates and all languages are retained. Rows without a usable
credit/debit annotation or message text are counted and listed in `skipped.json`.
Only the SMS/message text is encoded; gold annotations and extraction prompts
are not passed into the encoder. The published test split has 7,627 examples;
the report records the actual downloaded and evaluated counts.

Reports go to `artifacts/finee/`: `report.md`, `report.json`, `predictions.csv`,
`incorrect.csv`, and `skipped.json`. Dataset revision, input checksum, and head
checksum are recorded. Per-message accuracy, macro-F1, per-class metrics, and
a confusion matrix are reported. No duplicate-removal checks are performed.

Downloaded inputs and chunked embeddings are cached, so an interrupted run can
reuse completed encoding chunks. The first download needs terminal network
access. To evaluate a test file downloaded separately:

```sh
.venv/bin/python -m easy_classifiers evaluate-finee --input /path/to/test.jsonl --offline
```

Both documented `input`/`output` records and ChatML `messages` records are
supported. Unknown instruction wrappers are reported as unscorable rather than
silently encoding the prompt as SMS text. Use `--model` to select another saved
head and `--out` to keep reports from separate classifiers.

The completed FinEE evaluation scored 7,619 rows (8 whole bank statements lacked
a single debit/credit label): accuracy 88.12%, macro-F1 0.8113. Credit recall was
57.06% and debit recall 97.86%. Duplicates, all languages, and original labels
were retained. The first run included some extraction instructions in the input;
the evaluator now strips all eight observed FinEE instruction forms. The original
80.50% result is preserved in `artifacts/finee-before-prompt-fix/`.

See `artifacts/finee/analysis.md` for language-specific results and the audit of
84 messages that say "debited" but are annotated as credit. Those labels were
not changed or excluded from the reported metrics.

### Automated checks

```sh
.venv/bin/python -m unittest discover -s tests -v
npm --prefix frontend test
```

Install `requirements-dev.txt` to include the in-process HTTP API checks;
they are skipped when the optional web/test dependencies are absent. The
interface tests exercise React interactions in a DOM environment without a
browser or network. To test the built production frontend against the real
API, background worker, ModernBERT, and TF-IDF without a network port:

```sh
npm --prefix frontend run test:integration
```

This requires the ModernBERT encoder to be cached. It uses an isolated workspace
under `frontend/test-results/integration/`, checks upload, training, evaluation,
prediction, export/reload, and a backend restart, and writes `report.json` plus
HTML snapshots there. It uses JSDOM and an in-process ASGI transport over pipes;
it does not verify browser rendering or mobile layout.

With the server running, browser checks use:

```sh
npm --prefix frontend exec -- playwright install chromium
npm --prefix frontend run test:e2e
```

Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to use an existing Chromium executable.
Browser screenshots are saved to `frontend/test-results/`. Browser tests require
an environment that permits browser startup and a local HTTP server.

Tests cover grouped evaluation, train/test isolation, linear-head fitting,
cache identity, context-length rejection, frozen encoder weights, and saving
and reloading the encoder/head prediction workflow. Multiclass checks cover
arbitrary labels, class imbalance, absent evaluation classes, both feature
extractors, and compatibility with the saved binary models. Encoder tests create a
tiny random ModernBERT locally; they make no downloads and do not measure the
quality of the pretrained checkpoint.

## Current workspace run

The local virtual environment reuses compatible packages already cached on this
host. This run used PyTorch 2.14.0+cpu, Transformers 5.17.0, and Tokenizers 0.23.2.
The pretrained model download and ModernBERT training were completed after the
initial run was blocked by terminal network restrictions.

The TF-IDF run completed: 7/8 held-out seeds correct, seed macro-F1 0.795.
It missed one of the two credit seeds (a credit-card payment confirmation).
The complete report and incorrect messages are in
`artifacts/credit-debit/tfidf/`. This result belongs to the lexical baseline.

The frozen ModernBERT run also completed: 7/8 held-out seeds correct, seed
macro-F1 0.795. It missed the same credit-card payment confirmation as TF-IDF.
It classified all six debit seeds correctly and one of the two credit seeds.
On this small holdout, the embedding model shows no accuracy improvement over
the lexical baseline. Its selected L2 was 0.001; TF-IDF selected 1.0.

The encoder revision is `e7f32e3c00f91d699e8c43b53106206bcc72bb22`.
The saved model and reports are under `artifacts/credit-debit/modernbert/`.
Cached model files support subsequent `--offline` runs. There is no fallback
to random embeddings for actual training.

The saved ModernBERT head was also evaluated on `tests/sms-fixtures.json`:
8/9 transaction directions were correct (macro-F1 0.800). The missed example
was a credit to a loan account. The OTP and promotional fixtures are outside
the binary task and are excluded from those metrics; both received debit
predictions. These fixtures were not used for training. See
`artifacts/sms-fixtures/report.md` for the full results.

Small trained heads, the fixed split, and evaluation reports are versioned as
an example snapshot of this run. Pretrained encoder weights, embedding caches,
and the local Python environment are excluded from version control. Download
the pinned encoder revision to use the saved head on another machine.

## Data attribution

SplitEasy contributors, [Indian Payment SMS Corpus](https://github.com/skyaara/indian-payment-sms-dataset),
v0.2.0, CC BY 4.0. See the [download notes](data/raw/indian-payment-sms/README.md),
[license](data/raw/indian-payment-sms/LICENSE.txt), and
[preparation notes](data/processed/README.md).
