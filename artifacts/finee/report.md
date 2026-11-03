# FinEE external evaluation

Source: [Ranjit0034/finee-dataset](https://huggingface.co/datasets/Ranjit0034/finee-dataset), test split. License: Apache 2.0.

Evaluated **7,619/7,627 rows**; 8 unscorable rows (see skipped.json).

Duplicates retained. All languages retained. No retraining or threshold tuning.

**Accuracy: 88.12%. Macro-F1: 0.8113.**

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| credit | 0.8933 | 0.5706 | 0.6964 | 1819 |
| debit | 0.8790 | 0.9786 | 0.9262 | 5800 |

Confusion matrix (rows actual, columns predicted; order credit, debit):

```text
[1038, 781]
[124, 5676]
```

See predictions.csv for all predictions and incorrect.csv for mistakes.
Scores are per message; duplicated templates are included and the source is mostly synthetic.

Input preprocessing version 2: all eight observed extraction instruction forms were removed.
See [analysis.md](analysis.md) for the input correction, language breakdown, and potential annotation errors.
