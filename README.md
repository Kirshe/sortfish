# sortfish

**Custom text and image classifiers you train on your own data and own outright.**

Run sortfish on infrastructure you control to keep training data in your workspace. Review results on held-out examples, then serve predictions from the workspace API or export a standalone Python or ONNX bundle for offline CPU inference.

Most "AI features" are a question with three or four answers: is this ticket a refund or a bug, is this
invoice approved or rejected, is this part damaged, does this photo show the right product. A general
LLM is an expensive, slow and leaky way to answer that. sortfish trains a small classifier on a few
hundred of *your* labelled examples, shows you how well it actually performs, and gives you a model you
can run on your own machine — as an API or as a folder of Python you keep forever.

No prompt engineering. No data leaving your network. No dependency on a model vendor that can change
pricing or shut you off next quarter.

## Demo

### Text classification

[![Text-classification demo preview](docs/media/sortfish-text-flow-poster.jpg)](docs/media/sortfish-text-flow.mp4)

[Watch the text-classifier demo (43 sec, MP4)](docs/media/sortfish-text-flow.mp4).
It shows how to train a classifier on labelled support messages, review its evaluation, classify a new
message, and explore the export options.

### Image classification

[![Image-classification demo preview](docs/media/sortfish-image-flow-poster.jpg)](docs/media/sortfish-image-flow.mp4)

[Watch the image-classifier demo (1 min, MP4)](docs/media/sortfish-image-flow.mp4).
It shows how to train a classifier on labelled pet photos, review its evaluation, classify new images,
and export an ONNX bundle.

## What it does

1. **Bring examples.** Upload a CSV of `text,label`, or a ZIP of labelled images, or type a handful in
   by hand. Labels are discovered from your data — no schema to invent first.
2. **Validate before you train.** sortfish groups related examples (duplicates, same customer, same
   photo series) so the validation split cannot leak between train and test, then shows per-label counts
   and refuses a dataset that cannot be split honestly.
3. **Train and look at the numbers.** Every run produces an evaluation you can read before anything is
   promoted — precision, recall and confusion per label, not a single "accuracy" number.
4. **Use it.** Call it with a classifier-scoped API key (`60 requests/minute`, `429` with `Retry-After`
   when you exceed it), or download a self-contained bundle and run predictions locally.

## Why the export matters

The download is the product. A bundle contains the model, the tokenizer or image pipeline, a
`predict.py`, and a README telling you how to install and call it — either the Python form or a single
**ONNX** file that runs under `onnxruntime` anywhere.

That property is what makes this sellable inside a company that cannot send customer data to an
American API: you train where you like, verify the accuracy yourself, then move the model behind your
own firewall and delete the account. Nothing about the workflow holds you hostage.

## Where this fits

There is a category of model built for exactly this shape of problem — a text plus a question with a
fixed set of answers, returning a probability per answer rather than prose. TypeSafe AI's **Jev** (they
call it a System One Decision Model) is the best known of these, and an open ecosystem of Jev-like
decision models — Kev, bekko-system-one, Open-Jev — is growing quickly.

sortfish takes a deliberately different path:

- **Task-specific instead of general.** Those models try to generalise across every classification task.
  sortfish trains one small model on *your* labelled examples, so it becomes good at your problem and
  has no opinion about anything else.
- **No GPU, no per-call bill.** A trained classifier is a few megabytes and answers in milliseconds on a
  CPU — on a laptop, a small VM, or a device at the edge. Not a 4B-parameter model with an inference
  cost attached to every question.
- **The split is honest.** Related examples are grouped so near-duplicates cannot leak across train and
  test; you get per-label precision and recall rather than one flattering accuracy number.
- **It leaves.** After you have verified the numbers, the model goes out as an ONNX or Python bundle and
  runs on your hardware.

What you give up is generality: it will not answer a question it was not trained on, and it needs a few
hundred labelled examples. If your task is broad, or you cannot produce labels, a general decision model
such as Jev is the right tool and sortfish is not.

## What it is not

Stated plainly, because these are the questions a buyer asks first:

- **Not generative.** Classification and scoring only — no summaries, no free-text answers.
- **Not a fine-tune of a large model.** Small, fast, inspectable models that run on a laptop or a small
  VM. If your problem is "write a reply", this is the wrong tool.
- **Not magic on 20 rows.** Free allows 20 samples to prove the workflow; real use needs a few hundred
  labelled examples, at least three independent groups per label, and at least two distinct labels.
  Quality tracks your labels — the evaluation is there so you find that out before deployment, not after.
- **Not billing-complete.** Paid tiers are a pricing preview; there is no payment collection yet.
  `EASY_CLASSIFIERS_PLAN` is a deployment entitlement set by the operator, not proof of purchase.

## Plans

| Plan | Monthly | Samples per dataset | Status |
| --- | ---: | ---: | --- |
| Free | $0 | 20 | Available |
| Pro | $19 | 2,000 | Coming soon |
| Business | $79 | 20,000 | Coming soon |

Limits are enforced server-side at upload, validation and training — editing a plan field in a browser
request cannot raise it. Existing datasets above a plan limit stay readable but cannot start a new run.

## Work with me

Self-serve is fine if you have a clean dataset and know the shape of the problem. If you would rather
not own the implementation, I take fixed-scope engagements:

- **Classifier pilot — two weeks.** You bring up to 500 labelled examples; you get a trained model, an
  evaluation report with per-label precision and recall, and either a hosted API on your infrastructure
  or an ONNX bundle on your own hardware. One revision round included.
- **Data-in, classifier-out** — if your examples are stuck in PDFs, tickets or spreadsheets, the pilot
  can include getting them into a usable labelled set, which is usually the real work.
- **Something adjacent** — RAG over your document library with page-level citations, or the data
  pipeline behind the classifier.

Nothing is charged before scope and price are agreed in writing. Write to
**saurabhshirke0055@gmail.com** with one sentence about what you want classified and roughly how many
examples you have, and you will get an honest answer — including "this is the wrong tool for that".

## Run it

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-export.txt
npm --prefix frontend ci
./run.sh
```

Open `http://127.0.0.1:8000` for the homepage and pricing, or `/studio` to create a classifier. The
first training run downloads the encoder and caches it; later runs reuse it.

Self-hosting runs the same image behind Caddy with HTTPS; storage, workspace authentication and
operator configuration are documented in [docs/hosting.md](docs/hosting.md).

## API

Model-scoped keys, documented error codes (`401 403 404 409 410 413 415 422 429 503`), rate limiting,
and a live OpenAPI document at `/v1/openapi.json` that is also rendered at `/api-reference`. Text
classifiers additionally return structured choices, yes/no probabilities and ordered scores.

## Documentation

- [Getting started](docs/getting-started.md) — dataset rules and training
- [Image classification](docs/image-classification.md) — labelled photos, evaluation, downloads
- [API reference](docs/api-reference.md) — authentication, endpoints, limits, errors
- [Exports](docs/exports.md) — standalone Python and ONNX bundles
- [Plans and pricing](docs/pricing.md) — what each limit means and where it is enforced
- [Hosting](docs/hosting.md) — deployment, HTTPS, storage, workspace auth
- [Architecture](docs/web-ui.md) — workspace lifecycle and private API routes
- [Evaluation](docs/evaluation.md) — how validation avoids leakage and what the numbers mean

## Licence

**AGPL-3.0** — see [LICENSE](LICENSE). In short: use it, change it, self-host it, sell services on top
of it, as long as anyone who uses your modified version over a network can get the source.

If AGPL does not fit — internal policy bans it, you need to embed it in a closed product, or you want to
offer it as a hosted service without publishing your changes — a commercial licence is available. See
[COMMERCIAL.md](COMMERCIAL.md).

## Data attribution

SplitEasy contributors, [Indian Payment SMS Corpus](https://github.com/skyaara/indian-payment-sms-dataset),
v0.2.0, CC BY 4.0. See [download notes](data/raw/indian-payment-sms/README.md) and
[preparation notes](data/processed/README.md).
