"""Public, model-agnostic API contract."""


def openapi_document(rate_limit=60):
    error = {"description": "Request failed", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}}
    responses = {str(code): error for code in [401, 403, 404, 409, 410, 413, 422, 429, 503]}
    responses["429"] = {**error, "headers": {"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds before retrying"}}}
    parameter = {"name": "model_id", "in": "path", "required": True, "schema": {"type": "string"}}
    return {
        "openapi": "3.1.0", "info": {"title": "Easy Classifiers API", "version": "1.0.0",
            "description": f"Call trained classifiers using model-scoped API keys. Limit: {rate_limit} requests per key per minute. "
                           "Prediction batches contain 1–100 nonempty texts; request bodies are limited to 256 KB. "
                           "Token limits vary by classifier. Oversized inputs are rejected without truncation. "
                           "Probabilities are scores, not calibrated confidence estimates."},
        "servers": [{"url": "/"}], "security": [{"ApiKey": []}],
        "paths": {
            "/v1/models": {"get": {"operationId": "listModels", "summary": "List classifiers accessible to this key",
                "responses": {"200": {"description": "The classifier associated with the API key", "content": {"application/json": {
                    "schema": {"type": "object", "required": ["models"], "properties": {"models": {"type": "array", "items": {"$ref": "#/components/schemas/Model"}}}}}}}, **responses}}},
            "/v1/models/{model_id}": {"get": {"operationId": "getModel", "summary": "Get classifier details", "parameters": [parameter],
                "responses": {"200": {"description": "Classifier metadata", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Model"}}}}, **responses}}},
            "/v1/models/{model_id}/predict": {"post": {"operationId": "predict", "summary": "Classify one or more texts", "parameters": [parameter],
                "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["texts"],
                    "properties": {"texts": {"type": "array", "minItems": 1, "maxItems": 100, "items": {"type": "string", "minLength": 1}}}},
                    "example": {"texts": ["Please send me an invoice."]}}}},
                "responses": {"200": {"description": "Predictions in input order", "headers": {"X-Request-ID": {"schema": {"type": "string"}}},
                    "content": {"application/json": {"schema": {"type": "object", "required": ["model_id", "request_id", "predictions"],
                        "properties": {"model_id": {"type": "string"}, "request_id": {"type": "string"},
                            "predictions": {"type": "array", "items": {"$ref": "#/components/schemas/Prediction"}}}}}}}, **responses}}},
        },
        "components": {"securitySchemes": {"ApiKey": {"type": "http", "scheme": "bearer", "bearerFormat": "ec_…"}},
            "schemas": {
                "Model": {"type": "object", "required": ["id", "name", "labels", "status", "max_batch_size", "max_tokens", "endpoint"],
                    "properties": {"id": {"type": "string"}, "name": {"type": "string"}, "labels": {"type": "array", "items": {"type": "string"}},
                        "status": {"type": "string", "enum": ["ready"]}, "max_batch_size": {"type": "integer"}, "max_tokens": {"type": "integer"}, "endpoint": {"type": "string"}}},
                "Prediction": {"type": "object", "required": ["text", "label", "probabilities"], "properties": {
                    "text": {"type": "string"}, "label": {"type": "string"}, "probabilities": {"type": "object", "additionalProperties": {"type": "number", "minimum": 0, "maximum": 1}}}},
                "Error": {"type": "object", "required": ["error", "request_id"], "properties": {"request_id": {"type": "string"},
                    "error": {"type": "object", "required": ["code", "message"], "properties": {"code": {"type": "string"}, "message": {"type": "string"}}}}},
            }},
    }
