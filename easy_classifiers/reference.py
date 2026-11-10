"""Public, model-agnostic API contract."""


def openapi_document(rate_limit=60):
    error = {"description": "Request failed", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}}
    responses = {str(code): error for code in [401, 403, 404, 409, 410, 413, 415, 422, 429, 503]}
    responses["429"] = {**error, "headers": {"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds before retrying"}}}
    parameter = {"name": "model_id", "in": "path", "required": True, "schema": {"type": "string"}}
    return {
        "openapi": "3.1.0", "info": {"title": "Easy Classifiers Decision API", "version": "1.1.0",
            "description": f"Call custom decision models using model-scoped API keys. Limit: {rate_limit} requests per key per minute. "
                           "Prediction batches contain 1–100 nonempty texts; request bodies are limited to 256 KB. "
                           "Token limits vary by classifier. Oversized inputs are rejected without truncation. "
                           "Probabilities are scores, not calibrated confidence estimates."},
        "servers": [{"url": "/"}], "security": [{"ApiKey": []}],
        "paths": {
            "/v1/models": {"get": {"operationId": "listModels", "summary": "List classifiers accessible to this key",
                "responses": {"200": {"description": "The classifier associated with the API key", "content": {"application/json": {
                    "schema": {"type": "object", "required": ["models"], "properties": {"models": {"type": "array", "items": {"$ref": "#/components/schemas/Model"}}}}}}}, **responses}}},
            "/v1/systemone": {"post": {"operationId": "systemOne", "summary": "Make typed decisions about a state",
                "description": "Questions are views of one trained label distribution, not independent instruction-following tasks. "
                               "Choice criteria keys must equal the trained labels. Score criteria list every label once in score order. "
                               "Noul requires a binary classifier and true/false criteria mapped to its labels; criteria may be omitted for true/false or yes/no labels. "
                               "Instructions and choice descriptions are documentation only. Media assets and box questions are unsupported. "
                               "Confidence is the largest class probability, not a calibrated estimate. Input token usage counts encoded state tokens including special tokens; output_tokens is zero.",
                "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SystemOneRequest"}}}},
                "responses": {"200": {"description": "Typed answers keyed by question name", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SystemOneResponse"}}}}, **responses}}},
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
                "Model": {"type": "object", "required": ["id", "name", "description", "release_date", "decision_endpoint", "labels", "status", "max_batch_size", "max_tokens", "endpoint"],
                    "properties": {"id": {"type": "string"}, "name": {"type": "string", "description": "Display name; also accepted as a key-scoped model alias. Prefer id for a stable reference."},
                        "description": {"type": "string"}, "release_date": {"type": "string", "format": "date"}, "decision_endpoint": {"type": "string"}, "labels": {"type": "array", "items": {"type": "string"}},
                        "status": {"type": "string", "enum": ["ready"]}, "max_batch_size": {"type": "integer"}, "max_tokens": {"type": "integer"}, "endpoint": {"type": "string"}}},
                "Prediction": {"type": "object", "required": ["text", "label", "probabilities"], "properties": {
                    "text": {"type": "string"}, "label": {"type": "string"}, "probabilities": {"type": "object", "additionalProperties": {"type": "number", "minimum": 0, "maximum": 1}}}},
                **decision_schemas(),
                "Error": {"type": "object", "required": ["detail", "error", "request_id"], "properties": {"detail": {"type": "string"}, "request_id": {"type": "string"},
                    "error": {"type": "object", "required": ["code", "message"], "properties": {"code": {"type": "string"}, "message": {"type": "string"}}}}},
            }},
    }


def decision_schemas():
    content = {"type": ["string", "object", "array", "null"]}
    probability = {"type": "number", "minimum": 0, "maximum": 1}
    distribution = {"type": "object", "additionalProperties": probability}
    questions, answers = {}, {}
    for kind in ["choice", "noul", "score"]:
        criteria = ({"type": "object", "minProperties": 2, "maxProperties": 255, "additionalProperties": content} if kind == "choice" else
                    {"type": "array", "minItems": 2, "maxItems": 10, "uniqueItems": True, "items": {"type": "string"}} if kind == "score" else
                    {"type": ["object", "null"], "required": ["true", "false"], "additionalProperties": False,
                     "properties": {"true": {"type": "string"}, "false": {"type": "string"}}})
        questions[kind.title() + "Question"] = {"type": "object", "additionalProperties": False,
            "required": ["type"] + ([] if kind == "noul" else ["criteria"]),
            "properties": {"type": {"const": kind}, "instructions": content, "criteria": criteria}}
        properties = {"type": {"const": kind}}
        if kind == "noul":
            properties["noul"] = probability
        else:
            properties.update(confidence={**probability, "description": "Largest class probability; uncalibrated."}, probabilities=distribution)
            if kind == "choice":
                properties["choice"] = {"type": "string"}
            else:
                properties.update(score={"type": "number", "minimum": 0, "maximum": 9},
                                  legend={"type": "object", "additionalProperties": {"type": "string"}})
        answers[kind.title() + "Answer"] = {"type": "object", "required": list(properties), "properties": properties}
    return {**questions, **answers,
        "SystemOneRequest": {"type": "object", "additionalProperties": False, "required": ["model", "state", "questions"], "properties": {
            "model": {"type": "string", "minLength": 1, "description": "Classifier ID or key-scoped name from GET /v1/models."},
            "state": {"type": ["string", "object", "array"], "description": "Text to classify. Objects and arrays use compact, key-sorted JSON with literal Unicode; train on the same representation."},
            "questions": {"type": "object", "minProperties": 1, "maxProperties": 100, "propertyNames": {"pattern": "\\S"}, "additionalProperties": {
                "oneOf": [{"$ref": f"#/components/schemas/{kind.title()}Question"} for kind in ["choice", "noul", "score"]]}}}},
        "SystemOneResponse": {"type": "object", "required": ["model", "answers", "usage"], "properties": {
            "model": {"type": "string"}, "answers": {"type": "object", "minProperties": 1, "additionalProperties": {
                "oneOf": [{"$ref": f"#/components/schemas/{kind.title()}Answer"} for kind in ["choice", "noul", "score"]]}},
            "usage": {"type": "object", "required": ["input_tokens", "output_tokens"], "properties": {
                "input_tokens": {"type": "integer", "minimum": 0}, "output_tokens": {"const": 0, "type": "integer"}}}}}}
