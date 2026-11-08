# Evaluation

Training uses grouped holdouts and training-only cross-validation. Related examples must share a `group_id` to prevent them appearing on both sides of the split. Class balance, per-label metrics, group-level metrics, and mistakes are available in the UI. Saved prediction weights are fitted only to the training partition, matching the displayed evaluation.

Predictions always choose a training label. Include representative “other” examples if your task needs that category. Scores are not calibrated confidence estimates. Inputs beyond the recorded token limit fail without truncation.

The included credit/debit example is a demonstration trained on 99 synthetic messages, not evidence of production performance. Its external evaluation scored 88.12% accuracy and 0.8113 macro-F1 on 7,619 FinEE messages, with 57.06% credit recall. The source contains duplicates and annotation issues. See [the evaluation analysis](../artifacts/finee/analysis.md). Validate with representative customer data before choosing an operating threshold or automation policy.

See [getting started](getting-started.md) for dataset requirements and [development](development.md) for automated verification commands.
