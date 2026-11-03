"""Regularized logistic regression; only the linear weights and bias train."""

import torch
from torch.nn import functional as F


def fit_head(features, labels, l2):
    x = features.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError("Features must be a finite matrix")
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("Training needs at least two distinct labels")
    if not isinstance(l2, (int, float)) or not 0 <= l2 < float("inf"):
        raise ValueError("L2 regularization must be finite and nonnegative")
    y = torch.tensor([classes.index(label) for label in labels], dtype=torch.long)
    counts = torch.bincount(y, minlength=len(classes))
    if x.shape[0] != len(labels) or (counts == 0).any():
        raise ValueError("Training features must align with labels and contain all classes")
    binary = len(classes) == 2
    weights = torch.zeros(x.shape[1] if binary else (len(classes), x.shape[1]),
                          dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(() if binary else (len(classes),), dtype=torch.float64, requires_grad=True)
    sample_weights = len(y) / (len(classes) * counts[y])
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=200, tolerance_grad=1e-8,
        tolerance_change=1e-11, line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        if binary:
            losses = F.binary_cross_entropy_with_logits(x @ weights + bias, y.double(), reduction="none")
        else:
            losses = F.cross_entropy(x @ weights.T + bias, y, reduction="none")
        loss = (losses * sample_weights).mean() + l2 * weights.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    loss = closure()
    if not torch.isfinite(loss):
        raise ValueError("Linear classifier training produced a non-finite loss")
    gradient = max(weights.grad.abs().max().item(), bias.grad.abs().max().item())
    if gradient > 1e-4:
        raise RuntimeError(f"Linear classifier did not converge (gradient {gradient:.3g})")
    return {"kind": "binary_logistic" if binary else "multinomial_logistic", "labels": classes,
            "weights": weights.detach().tolist(), "bias": bias.detach().tolist(), "l2": l2}


def probabilities(features, head):
    x = features.to(device="cpu", dtype=torch.float64)
    weights = torch.tensor(head["weights"], dtype=torch.float64)
    bias = torch.tensor(head["bias"], dtype=torch.float64)
    kind = head.get("kind", "binary_logistic")  # Version-1 heads predate kind/labels.
    binary = kind == "binary_logistic"
    if kind not in {"binary_logistic", "multinomial_logistic"}:
        raise ValueError("Unsupported linear classifier kind")
    valid_shape = (weights.ndim == 1 and bias.ndim == 0) if binary else (
        weights.ndim == 2 and weights.shape[0] >= 3 and tuple(bias.shape) == (weights.shape[0],))
    count = 2 if binary else (weights.shape[0] if weights.ndim == 2 else 0)
    if (not valid_shape or x.ndim != 2 or x.shape[1] != weights.shape[-1]
            or not torch.isfinite(x).all() or not torch.isfinite(weights).all()
            or not torch.isfinite(bias).all()
            or ("labels" in head and len(head["labels"]) != count)):
        raise ValueError("Features do not match the saved linear classifier")
    if binary:
        positive = torch.sigmoid(x @ weights + bias)
        return torch.stack([1 - positive, positive], dim=1).tolist()
    return torch.softmax(x @ weights.T + bias, dim=1).tolist()


def metrics(labels, scores, classes=None):
    classes = list(classes) if classes is not None else sorted(set(labels))
    if (not labels or len(labels) != len(scores) or not classes
            or len(classes) != len(set(classes)) or not set(labels).issubset(classes)
            or any(len(row) != len(classes) for row in scores)):
        raise ValueError("Labels and scores must align with the classifier's label order")
    predictions = [classes[max(range(len(classes)), key=lambda i: row[i])] for row in scores]
    indices = {label: i for i, label in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    for actual, predicted in zip(labels, predictions):
        matrix[indices[actual]][indices[predicted]] += 1
    per_class = {}
    for i, label in enumerate(classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {
        "accuracy": sum(y == p for y, p in zip(labels, predictions)) / len(labels),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(classes),
        "per_class": per_class,
        "confusion_matrix": {"labels": classes, "rows": "actual", "columns": "predicted", "values": matrix},
    }
