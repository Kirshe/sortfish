# modernbert evaluation

Train: 75 messages, 25 seed groups.
Test: 24 messages, 8 seed groups.

Metrics below average predictions within each held-out seed group.

Accuracy: 0.875. Macro-F1: 0.795.
Selected L2: 0.001 (training-only group cross-validation).

| Label | Precision | Recall | F1 | Test seeds |
| --- | ---: | ---: | ---: | ---: |
| credit | 1.000 | 0.500 | 0.667 | 2 |
| debit | 0.857 | 1.000 | 0.923 | 6 |

Confusion matrix: rows are actual, columns predicted; order is credit, debit.

```text
[1, 1]
[0, 6]
```

The saved head is trained on the training partition only.

See predictions.csv for every test example and report.json for validation scores,
message-level metrics, the majority baseline, and incorrect predictions.

Small synthetic dataset; this is a preliminary template holdout.
Separate seeds can still share similar wording.
Only completed credit/debit inputs are in scope; scores are not calibrated.
