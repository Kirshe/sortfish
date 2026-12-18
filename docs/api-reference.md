# Decision API v1

sortfish turns labeled text or image examples into custom classifiers. Both support batch predictions; text classifiers also provide a structured choice, yes/no probability, or ordered score.

Base URL: the origin where your service is hosted, for example `https://your-domain.example`. Replace this placeholder with your configured domain. The browser reference is `/api-reference`; the OpenAPI 3.1 document is `/v1/openapi.json`.

## Authentication

Create an API key under **Connect your decision model** on a trained classifier's results page. Send `Authorization: Bearer YOUR_API_KEY` with every request. Each key permits decisions, batch prediction, and metadata access for one classifier only. Account JWTs, browser session cookies, and operator workspace tokens cannot replace classifier API keys. Studio signup and login use the separate [workspace authentication API](authentication.md).

Keys are shown once, stored as hashes, and can be revoked immediately. Keep keys in server environment variables rather than browser applications or source control.

## Quickstart

Replace the host, classifier ID, and criteria keys with your classifier's values. This example assumes a classifier trained with `billing`, `shipping`, and `technical` labels. Set `SORTFISH_API_KEY` in your server environment.

```sh
export SORTFISH_API_KEY='YOUR_API_KEY'
curl 'http://127.0.0.1:8000/v1/systemone' \
  -H "Authorization: Bearer $SORTFISH_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "YOUR_MODEL_ID",
    "state": "Please send me an invoice.",
    "questions": {
      "department": {
        "type": "choice",
        "instructions": "Route the support ticket.",
        "criteria": {"billing": null, "shipping": null, "technical": null}
      }
    }
  }'
```

For Python, install `requests` with `python -m pip install requests`, then:

```python
import os
import requests

response = requests.post(
    "https://your-domain.example/v1/systemone",
    headers={"Authorization": f"Bearer {os.environ['SORTFISH_API_KEY']}"},
    json={
        "model": "YOUR_MODEL_ID",
        "state": "Please send me an invoice.",
        "questions": {
            "department": {
                "type": "choice",
                "criteria": dict.fromkeys(["billing", "shipping", "technical"]),
            }
        },
    },
    timeout=60,
)
response.raise_for_status()
print(response.json()["answers"]["department"]["choice"])
```

The browser reference also provides JavaScript examples and fills in labels and IDs for a selected saved classifier.

## Endpoints

| Method | Path | Result |
| --- | --- | --- |
| GET | `/v1/models` | `{"models": [...]}` with the classifier accessible to the key. |
| GET | `/v1/models/{model_id}` | Classifier metadata. |
| POST | `/v1/systemone` | Typed answers to named questions about one state. |
| POST | `/v1/models/{model_id}/predict` | Batch predictions in input order. |

Metadata contains `id`, `name`, `labels`, `status`, `input_type`, `max_batch_size`, `endpoint`, `description`, and `release_date` (the training run's creation date, or the example artifact's saved date). Text classifiers retain `max_tokens` and `decision_endpoint`. Image classifiers instead include `max_image_bytes`, `max_image_pixels`, `max_request_bytes`, and `image_formats`. Use `id` as the stable `model` value. The returned display `name` is also accepted as an alias within the key's classifier scope. Responses always resolve that alias to the ID.

## Typed decisions

`POST /v1/systemone` requires `model`, `state`, and `questions`.

- `state` is nonempty text, an object, or an array. Text passes directly to prediction. Objects and arrays become compact JSON with sorted keys and literal Unicode, for example `{"a":"text","z":["café",1]}`. Train on the same representation when using structured states.
- `questions` maps 1–100 nonempty names to typed question objects. Answers preserve those names.
- Each classifier learns one fixed task. Every question in a request projects the **same learned label distribution**. Instructions and choice descriptions document that task; they do not change inference or teach new decisions. Train a separate classifier for another task.

### Choice

Use `{"type":"choice","criteria":{"billing":null,"shipping":null,"technical":null}}`. Criteria keys must match **all** trained labels exactly. Descriptions may be text, objects, arrays, or null; they do not affect predictions. The selected choice uses the saved classifier's label order to break ties.

Example response; labels, probabilities, and token counts are illustrative:

```json
{
  "model": "YOUR_MODEL_ID",
  "answers": {
    "department": {
      "type": "choice",
      "choice": "billing",
      "confidence": 0.92,
      "probabilities": {"billing": 0.92, "shipping": 0.05, "technical": 0.03}
    }
  },
  "usage": {"input_tokens": 9, "output_tokens": 0}
}
```

### Yes/no (noul)

Use a binary classifier and explicitly map the two learned labels to true and false:

```json
{"type":"noul","criteria":{"true":"block","false":"allow"}}
```

The answer is `{"type":"noul","noul":0.8}` when the learned probability of `block` is 0.8. The mapping can be reversed explicitly. Criteria may be omitted for classifiers whose labels are `true`/`false` or `yes`/`no` (case insensitive). For any other binary labels the mapping is required; multiclass classifiers cannot answer noul questions. Instructions are never used to infer polarity.

### Ordered score

Train on ordered labels, then list every label exactly once from lowest to highest (2–10 levels):

```json
{"type":"score","criteria":["low","medium","high"]}
```

Given probabilities 0.1, 0.2, and 0.7, the answer is:

```json
{
  "type": "score",
  "score": 1.6,
  "confidence": 0.7,
  "legend": {"0":"low","1":"medium","2":"high"},
  "probabilities": {"0":0.1,"1":0.2,"2":0.7}
}
```

`score` is the probability-weighted average of the zero-based rubric levels. The requested order determines the numeric scale; the saved label order and prediction distribution remain unchanged.

### Scores, usage, and protocol limits

For choice and score, `confidence` is the **largest class probability**, supplied as a numeric field for client compatibility. It is uncalibrated and is not a separate estimate of decision reliability. Evaluate thresholds on representative data before automating actions.

`usage.input_tokens` counts the encoded state once, including tokenizer special tokens. Instructions and descriptions are not encoded or counted. `usage.output_tokens` is zero: the classifier does not generate text. `X-Request-ID` identifies each call for troubleshooting.

The endpoint follows the System One text request and answer shapes. It supports trained-label decisions; it does not support arbitrary instruction following, independent tasks within one request, media assets, box questions, compressed requests, or extended context. Use raw HTTP with uncompressed JSON, or configure your client's transport accordingly. This is protocol overlap, not a promise of full SDK or behavioral interchangeability.

## Batch prediction

The existing batch route remains available:

```sh
curl 'http://127.0.0.1:8000/v1/models/YOUR_MODEL_ID/predict' \
  -H "Authorization: Bearer $SORTFISH_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["Please send me an invoice.", "Where is my parcel?"]}'
```

Example response (illustrative):

```json
{
  "model_id": "YOUR_MODEL_ID",
  "request_id": "b231c8d4479c42af891a1e8a2ab2e445",
  "predictions": [
    {"text":"Please send me an invoice.","label":"billing","probabilities":{"billing":0.92,"shipping":0.08}},
    {"text":"Where is my parcel?","label":"shipping","probabilities":{"billing":0.03,"shipping":0.97}}
  ]
}
```

Every result contains every training label in `probabilities`. The `X-Request-ID` header matches the batch JSON request ID.

## Image prediction

The same prediction route accepts multipart uploads for classifiers with `input_type: "image"`. Repeat the `images` file field for a batch. Do not send JSON texts to an image classifier or image files to a text classifier. The typed `/v1/systemone` route currently supports text classifiers only.

```sh
curl 'http://127.0.0.1:8000/v1/models/YOUR_MODEL_ID/predict' \
  -H "Authorization: Bearer $SORTFISH_API_KEY" \
  -F 'images=@photo.jpg' \
  -F 'images=@another.png'
```

```python
import os
import requests

with open("photo.jpg", "rb") as image:
    response = requests.post(
        "https://your-domain.example/v1/models/YOUR_MODEL_ID/predict",
        headers={"Authorization": f"Bearer {os.environ['SORTFISH_API_KEY']}"},
        files=[("images", ("photo.jpg", image, "image/jpeg"))],
        timeout=60,
    )
response.raise_for_status()
print(response.json()["predictions"])
```

Example response; labels and scores are illustrative:

```json
{
  "model_id": "YOUR_MODEL_ID",
  "request_id": "b231c8d4479c42af891a1e8a2ab2e445",
  "predictions": [
    {"image_index":0,"label":"product","probabilities":{"product":0.8,"packaging":0.2}}
  ]
}
```

Results stay in input order. `image_index` starts at zero; each result includes every saved label in `probabilities`. Images are oriented using EXIF and converted to RGB (transparency on white). Each classifier uses the image preparation chosen during training: a 224 × 224 center crop or the whole photo resized to fit and padded. Standalone bundles use the same preparation. See [image classification](image-classification.md).

Image batches contain 1–10 JPEG, PNG, or static WebP files. Each file must be nonempty, at most 5 MiB, and at most 16 megapixels when decoded. Total multipart requests, including overhead, must be at most 50 MiB. Corrupt, animated, and unsupported images are rejected. Content-compressed requests are unsupported. Keys, rate limits, revocation, and request IDs behave the same as for text predictions.

## Limits and errors

Text batches contain 1–100 nonempty strings. Decision requests contain one state and 1–100 named questions. Both routes accept at most 256 KB of uncompressed JSON. The default rate is 60 requests per key per minute, configurable by the operator and shared across public endpoints. Authenticated requests with invalid input also count. Token limits are included in classifier metadata; oversized states and texts are rejected without truncation.

| Status | Error code | Meaning |
| --- | --- | --- |
| 401 | invalid_api_key | Missing, invalid, or revoked key. |
| 403 | model_access_denied | Key belongs to another classifier. |
| 404 | not_found | Unknown classifier or endpoint. |
| 409 | model_not_ready | Training has not completed. |
| 410 | model_retired | Retrain an older classifier. |
| 413 | request_too_large | Text body exceeds 256 KB, image file exceeds 5 MiB, or multipart body exceeds 50 MiB. |
| 415 | unsupported_media_type | Use uncompressed JSON for text or uncompressed multipart files for images. |
| 422 | invalid_request | Invalid JSON, state, question mapping, batch, text, token length, or image content/dimensions. |
| 429 | rate_limit_exceeded | Wait for the `Retry-After` seconds before retrying. |
| 503 | service_unavailable | Prediction temporarily unavailable. Retry with backoff. |

Errors retain the existing envelope and add a readable `detail`:

```json
{"detail":"Provide between 1 and 100 nonempty texts","error":{"code":"invalid_request","message":"Provide between 1 and 100 nonempty texts"},"request_id":"b231c8d4479c42af891a1e8a2ab2e445"}
```

Classifier keys do not grant access to the private `/api/` workspace routes. Training, downloads, and key management happen through the authenticated Builder.
