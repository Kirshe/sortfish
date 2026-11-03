# Easy Classifiers

Train a linear credit/debit SMS classifier on frozen ModernBERT embeddings.
The encoder remains unchanged; only logistic-regression weights and a bias train.
A TF-IDF comparison uses the same split, validation procedure, and linear head.

## Setup

Use Python 3.11 or later with a compatible PyTorch wheel. For example, using uv:

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run commands below from the project root. CPU is the default device. Install a
CPU-only PyTorch wheel from https://download.pytorch.org/whl/cpu if you want to
avoid installing CUDA libraries on a CPU-only machine.

## Train and evaluate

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

The class-balanced logistic head minimizes weighted mean binary cross-entropy
plus `l2 * ||weights||² / 2`; the bias is unregularized. PyTorch L-BFGS fits this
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

## Predict new SMS

```sh
.venv/bin/python -m easy_classifiers predict \
  --model artifacts/credit-debit/modernbert/model.json \
  --text 'Your account XX1234 was credited with Rs.500.'
```

Repeat `--text` for multiple messages. The command prints JSON labels and both
class probabilities. The saved encoder revision and preprocessing are reused.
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
```

Tests cover grouped evaluation, train/test isolation, linear-head fitting,
cache identity, context-length rejection, frozen encoder weights, and saving
and reloading the encoder/head prediction workflow. Encoder tests create a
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
