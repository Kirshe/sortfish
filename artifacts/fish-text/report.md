# Classifier evaluation

Train: 12 messages, 12 seed groups.
Test: 6 messages, 6 seed groups.

Metrics below average predictions within each held-out seed group.

Accuracy: 0.833. Macro-F1: 0.822.
Selected L2: 1.0 (training-only group cross-validation).

| Label | Precision | Recall | F1 | Test seeds |
| --- | ---: | ---: | ---: | ---: |
| feeding | 0.667 | 1.000 | 0.800 | 2 |
| tank_setup | 1.000 | 0.500 | 0.667 | 2 |
| water_quality | 1.000 | 1.000 | 1.000 | 2 |

Confusion matrix: rows are actual, columns predicted; label order: ["feeding", "tank_setup", "water_quality"].

```text
[2, 0, 0]
[1, 1, 0]
[0, 0, 2]
```

The saved head is trained on the training partition only.

See predictions.csv for every test example and report.json for validation scores,
message-level metrics, the majority baseline, and incorrect predictions.

Small holdouts can give uncertain estimates of performance.
Separate groups can still share similar wording; group related examples together.
Predictions always choose a training label; scores are not calibrated.
Included demonstration dataset; not a production benchmark or fish identification guide.
These fish care messages are original synthetic examples, not real customer conversations or animal-care advice.
