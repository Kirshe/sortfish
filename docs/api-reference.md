# Prediction API v1

Base URL: the origin where your service is hosted, for example `https://classifiers.example.com`. The interactive reference is `/api-reference`; the OpenAPI 3.1 document is `/v1/openapi.json`.

## Authentication

Create an API key from a trained classifier's results page. Send `Authorization: Bearer YOUR_API_KEY` with every request. A key permits prediction and metadata access for one classifier only. Workspace access tokens are for administration and cannot replace classifier API keys.

Keys are shown once, stored as hashes, and can be revoked immediately. Keep keys in server environment variables rather than browser applications or source control.

## Quickstart examples

Replace the host and classifier ID with the values shown on your classifier's results page. Set `EASY_CLASSIFIERS_API_KEY` in your server environment.

```sh
export EASY_CLASSIFIERS_API_KEY='YOUR_API_KEY'
curl 'http://127.0.0.1:8000/v1/models/YOUR_MODEL_ID/predict' \
  -H "Authorization: Bearer $EASY_CLASSIFIERS_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["Please send me an invoice."]}'
```

For Python, install `requests` with `python -m pip install requests`, then:

```python
import os
import requests

response = requests.post(
    "https://YOUR_DOMAIN/v1/models/YOUR_MODEL_ID/predict",
    headers={"Authorization": f"Bearer {os.environ['EASY_CLASSIFIERS_API_KEY']}"},
    json={"texts": ["Please send me an invoice."]},
    timeout=60,
)
response.raise_for_status()
print(response.json()["predictions"])
```

The application's `/api-reference` page also provides JavaScript examples and lets you select a saved classifier to fill in its ID.

## Endpoints

| Method | Path | Result |
| --- | --- | --- |
| GET | `/v1/models` | `{"models": [...]}` with the classifier accessible to the key. |
| GET | `/v1/models/{model_id}` | Classifier ID, name, labels, status, max_tokens, max_batch_size, and endpoint. |
| POST | `/v1/models/{model_id}/predict` | Predictions in input order. |

Prediction body:

```json
{"texts": ["Please send me an invoice.", "Where is my parcel?"]}
```

Example response (labels and scores are illustrative):

```json
{
  "model_id": "YOUR_MODEL_ID",
  "request_id": "b231c8d4479c42af891a1e8a2ab2e445",
  "predictions": [
    {"text": "Please send me an invoice.", "label": "billing", "probabilities": {"billing": 0.92, "shipping": 0.08}},
    {"text": "Where is my parcel?", "label": "shipping", "probabilities": {"billing": 0.03, "shipping": 0.97}}
  ]
}
```

The selected label has the highest probability. Every result contains every training label in `probabilities`. Scores are not calibrated confidence estimates. The `X-Request-ID` response header matches the JSON request ID.

## Limits and errors

Batches contain 1–100 nonempty strings. Request bodies are limited to 256 KB. The default rate is 60 requests per key per minute, configurable by the operator. Authenticated requests with invalid input also count. Token limits are included in classifier metadata; oversized inputs are rejected without truncation.

| Status | Error code | Meaning |
| --- | --- | --- |
| 401 | invalid_api_key | Missing, invalid, or revoked key. |
| 403 | model_access_denied | Key belongs to another classifier. |
| 404 | not_found | Unknown classifier or endpoint. |
| 409 | model_not_ready | Training has not completed. |
| 410 | model_retired | Retrain an older classifier. |
| 413 | request_too_large | Body exceeds 256 KB. |
| 422 | invalid_request | Invalid JSON, batch, text, or token length. |
| 429 | rate_limit_exceeded | Wait for the `Retry-After` seconds before retrying. |
| 503 | service_unavailable | Prediction temporarily unavailable. Retry with backoff. |

Errors use this shape:

```json
{"error": {"code": "invalid_request", "message": "Provide between 1 and 100 nonempty texts"}, "request_id": "b231c8d4479c42af891a1e8a2ab2e445"}
```

Prediction keys do not grant access to the private `/api/` workspace routes. Training, downloads, and key management happen through the authenticated Builder.
