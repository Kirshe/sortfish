"""Regularized logistic regression; only the linear weights and bias train."""

import torch
from torch.nn import functional as F

from .data import LABELS


def fit_head(features, labels, l2):
    x = features.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError("Features must be a finite matrix")
    y = torch.tensor([LABELS.index(label) for label in labels], dtype=torch.float64)
    counts = torch.bincount(y.long(), minlength=2)
    if x.shape[0] != len(labels) or (counts == 0).any():
        raise ValueError("Training features must align with labels and contain both classes")
    weights = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    sample_weights = len(y) / (2 * counts[y.long()])
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=200, tolerance_grad=1e-8,
        tolerance_change=1e-11, line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(x @ weights + bias, y, reduction="none")
                * sample_weights).mean() + l2 * weights.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    loss = closure()
    if not torch.isfinite(loss):
        raise ValueError("Linear classifier training produced a non-finite loss")
    gradient = max(weights.grad.abs().max().item(), bias.grad.abs().item())
    if gradient > 1e-4:
        raise RuntimeError(f"Linear classifier did not converge (gradient {gradient:.3g})")
    return {"weights": weights.detach().tolist(), "bias": bias.item(), "l2": l2}


def probabilities(features, head):
    x = features.to(device="cpu", dtype=torch.float64)
    weights = torch.tensor(head["weights"], dtype=torch.float64)
    if x.ndim != 2 or x.shape[1] != len(weights) or not torch.isfinite(x).all():
        raise ValueError("Features do not match the saved linear classifier")
    debit = torch.sigmoid(x @ weights + head["bias"])
    return torch.stack([1 - debit, debit], dim=1).tolist()


def metrics(labels, scores):
    predictions = [LABELS[max(range(2), key=lambda i: row[i])] for row in scores]
    matrix = [[sum(y == a and p == b for y, p in zip(labels, predictions))
               for b in LABELS] for a in LABELS]
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {
        "accuracy": sum(y == p for y, p in zip(labels, predictions)) / len(labels),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / 2,
        "per_class": per_class,
        "confusion_matrix": {"labels": LABELS, "rows": "actual", "columns": "predicted", "values": matrix},
    }
