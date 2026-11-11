# Plans and pricing

The homepage at `/` introduces sortfish and includes pricing at `/#pricing`. `/pricing` also opens that section. Studio lives at `/studio`.

| Plan | Monthly price (USD) | Samples per dataset | Availability |
| --- | ---: | ---: | --- |
| Free | $0 | 20 | Available |
| Pro | $19 | 2,000 | Coming soon; pricing preview |
| Business | $79 | 20,000 | Coming soon; pricing preview |

The product includes classifier training, evaluation, a hosted prediction API with classifier-specific keys, and complete Python / ONNX exports. The plans differ by the maximum dataset size. Paid subscriptions, payment collection, and automatic upgrades are not implemented. The paid cards say “Coming soon” and direct visitors to start with Free in the meantime.

## How the Free limit works

A sample is one labeled image or one CSV record containing text and a label. Each dataset contains one input type. Manual text samples and image rows imported from a ZIP count just like other examples; importing files does not bypass the sample limit. Image datasets have additional per-file and request limits; see [image classification](image-classification.md). The header and empty lines do not count. A quoted field can contain line breaks without becoming multiple samples.

Free accepts datasets containing up to 20 samples. A 21-sample dataset is rejected with an explanation and a link to pricing. The service does not truncate an oversized upload, and rejected uploads are not saved. The limit is per dataset, rather than a combined workspace total.

The server enforces the limit when uploading, validating datasets, and starting training from an existing dataset. Changing a plan field in a browser request cannot increase the limit. Saved datasets that exceed the current plan remain readable, but cannot be revalidated or used to start another training run until the operator configures a sufficient plan or the user uploads a smaller dataset.

The fish image example has 16 samples, and the fish-care text and support-ticket examples each have 18; all fit Free. The banking example has 99 and requires a higher plan. Minimum examples per label and independent grouping requirements still apply; see [getting started](getting-started.md) and [evaluation](evaluation.md).

## Server configuration

`EASY_CLASSIFIERS_PLAN` controls the plan for the deployment's workspace. It defaults to `free`. An operator can configure `pro` or `business` for an authorized workspace and restart the service. This is a deployment entitlement setting, not proof of payment or a self-service subscription mechanism.

```sh
EASY_CLASSIFIERS_PLAN=free .venv/bin/python -m easy_classifiers serve
```

The setting is included in `.env.example` and `compose.yaml`. See [hosting](hosting.md) for deployment details. CLI training outside the workspace is a separate local developer workflow; the workspace plan applies to Studio and its dataset/training endpoints.

`GET /api/plans` returns the public catalog and `billing_available: false`. The authenticated workspace response includes the current plan. Dataset quota errors return HTTP 422 with `code: "dataset_limit_exceeded"`, the plan ID, sample limit, actual sample count, and pricing URL.
