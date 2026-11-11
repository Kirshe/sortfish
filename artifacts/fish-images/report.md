# Classifier evaluation

Train: 12 images, 12 seed groups.
Test: 4 images, 4 seed groups.

Metrics below average predictions within each held-out seed group.

Accuracy: 1.000. Macro-F1: 1.000.
Selected L2: 1.0 (training-only group cross-validation).

| Label | Precision | Recall | F1 | Test seeds |
| --- | ---: | ---: | ---: | ---: |
| clownfish | 1.000 | 1.000 | 1.000 | 2 |
| goldfish | 1.000 | 1.000 | 1.000 | 2 |

Confusion matrix: rows are actual, columns predicted; label order: ["clownfish", "goldfish"].

```text
[2, 0]
[0, 2]
```

The saved head is trained on the training partition only.

See predictions.csv for every test example and report.json for validation scores,
message-level metrics, the majority baseline, and incorrect predictions.

Small holdouts can give uncertain estimates of performance.
Group related images together.
Predictions always choose a training label; scores are not calibrated.
Included demonstration dataset; not a production benchmark or fish identification guide.
