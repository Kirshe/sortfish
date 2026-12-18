# Evaluation

Training uses grouped holdouts and training-only cross-validation. Related examples must share a `group_id` to prevent them appearing on both sides of the split. Class balance, per-label metrics, group-level metrics, and mistakes are available in the UI. Saved prediction weights are fitted only to the training partition, matching the displayed evaluation. New classifiers select regularization using training-fold group log loss, with macro-F1 breaking exact ties.

Predictions always choose a training label. Include representative “other” examples if your task needs that category. Scores are not calibrated confidence estimates. Inputs beyond the recorded token limit fail without truncation.

The [Studio tutorial](fish-examples.md) uses tiny holdouts: four images and six synthetic messages with its default seed. These demonstrate how to evaluate a classifier, not expected performance on unseen data.

The older credit/debit example is a demonstration trained on 99 synthetic messages, not evidence of production performance. Its external evaluation scored 88.12% accuracy and 0.8113 macro-F1 on 7,619 FinEE messages, with 57.06% credit recall. The source contains duplicates and annotation issues. See [the evaluation analysis](../artifacts/finee/analysis.md). Validate with representative customer data before choosing an operating threshold or automation policy.

Image classifiers use the same grouped holdout and training-only parameter selection. Exact duplicate images share a group automatically; assign related photos of the same subject to a shared group as well. Start with at least five varied images per label. Ten independent images divided evenly between two classes yield only two held-out test images, so one mistake changes accuracy by 50 percentage points. Perfect results on such a holdout do not establish production quality. Inspect per-label support and mistaken-image previews, and assess representative unseen images. Image preprocessing is deterministic and shared with exports; see [image classification](image-classification.md).

See [getting started](getting-started.md) for dataset requirements and [development](development.md) for automated verification commands.
