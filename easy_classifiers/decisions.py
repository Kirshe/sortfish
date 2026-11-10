"""Typed views of a trained classifier's fixed label distribution."""

import json


def prepare_decision(data, labels):
    """Validate every question before inference; return text and answer mappings.

    Instructions and descriptions document the trained task. They cannot change
    a classifier's behavior or introduce labels it has never learned.
    """
    if set(data) - {"model", "state", "questions"}:
        raise ValueError("Supported fields are model, state, and questions; media assets are not supported")
    state = data.get("state")
    if not isinstance(state, (str, dict, list)) or isinstance(state, str) and not state.strip():
        raise ValueError("state must be nonempty text, an object, or an array")
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    questions = data.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 100:
        raise ValueError("Provide between 1 and 100 named questions")
    mappings = {}
    for name, question in questions.items():
        if not name.strip() or not isinstance(question, dict):
            raise ValueError("Each named question must be an object with a nonempty name")
        if set(question) - {"type", "instructions", "criteria"}:
            raise ValueError(f"Question {name}: supported fields are type, instructions, and criteria")
        instructions = question.get("instructions")
        if instructions is not None and not isinstance(instructions, (str, dict, list)):
            raise ValueError(f"Question {name}: instructions must be text, an object, or an array")
        kind, criteria = question.get("type"), question.get("criteria")
        if kind == "choice":
            if (not isinstance(criteria, dict) or set(criteria) != set(labels)
                    or len(criteria) > 255
                    or any(value is not None and not isinstance(value, (str, dict, list)) for value in criteria.values())):
                raise ValueError(f"Question {name}: choice criteria must contain every trained label as a key, with text, object, array, or null descriptions")
            mappings[name] = (kind, list(labels))
        elif kind == "noul":
            if len(labels) != 2:
                raise ValueError(f"Question {name}: noul requires a binary classifier")
            if criteria is None:
                boolean_labels = {label.lower(): label for label in labels}
                for positive, negative in [("true", "false"), ("yes", "no")]:
                    if set(boolean_labels) == {positive, negative}:
                        criteria = {"true": boolean_labels[positive], "false": boolean_labels[negative]}
                        break
            if (not isinstance(criteria, dict) or set(criteria) != {"true", "false"}
                    or any(not isinstance(value, str) for value in criteria.values())
                    or set(criteria.values()) != set(labels)):
                raise ValueError(f"Question {name}: noul criteria must map true and false to the two trained labels")
            mappings[name] = (kind, criteria["true"])
        elif kind == "score":
            if (not isinstance(criteria, list) or not 2 <= len(criteria) <= 10
                    or any(not isinstance(value, str) for value in criteria)
                    or len(criteria) != len(labels) or set(criteria) != set(labels)):
                raise ValueError(f"Question {name}: score criteria must list every trained label once, in score order (2–10 levels)")
            mappings[name] = (kind, list(criteria))
        else:
            raise ValueError(f"Question {name}: supported types are choice, noul, and score")
    return text, mappings


def decision_answers(prediction, mappings):
    probabilities = prediction["probabilities"]
    answers = {}
    for name, (kind, mapping) in mappings.items():
        if kind == "noul":
            answers[name] = {"type": kind, "noul": probabilities[mapping]}
        elif kind == "choice":
            answers[name] = {"type": kind, "choice": prediction["label"],
                             "confidence": max(probabilities.values()),
                             "probabilities": {label: probabilities[label] for label in mapping}}
        else:
            answers[name] = {"type": kind,
                             "score": sum(index * probabilities[label] for index, label in enumerate(mapping)),
                             "confidence": max(probabilities.values()),
                             "legend": {str(index): label for index, label in enumerate(mapping)},
                             "probabilities": {str(index): probabilities[label] for index, label in enumerate(mapping)}}
    return answers
