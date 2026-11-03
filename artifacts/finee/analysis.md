# FinEE result analysis

Corrected evaluation: **88.12% accuracy**, **0.8113 macro-F1**, on 7,619 messages.

The classifier detects 1,038/1,819 credits (57.06% recall) and 5,676/5,800 debits (97.86% recall).
It misses 781 credits and incorrectly calls 124 debits credit.

## Input parsing correction

The original run passed extraction instructions into the encoder for seven of the eight prompt forms.
The evaluator now strips all eight forms. It was rerun with the same saved head, source file, labels,
and 7,619 scored rows. Original reports are preserved in ../finee-before-prompt-fix/.
Accuracy changed from 80.50% to 88.12%; macro-F1 changed from 0.6026 to 0.8113.

## Breakdown by dataset language annotation

Language tags below come from the source annotations. Unspecified does not imply an independently verified language.

| Language tag | Messages | Accuracy | Credit recall | Debit recall |
| --- | ---: | ---: | ---: | ---: |
| bn | 422 | 76.54% | 0.00% | 100.00% |
| en | 383 | 88.51% | 97.12% | 85.30% |
| hi | 432 | 71.30% | 0.00% | 93.90% |
| kn | 429 | 61.07% | 5.31% | 81.01% |
| ta | 443 | 77.65% | 0.00% | 100.00% |
| te | 437 | 76.43% | 0.00% | 99.70% |
| unspecified | 5073 | 94.70% | 77.71% | 99.95% |

Credit recall is zero for the Hindi, Bengali, Tamil, and Telugu tagged subsets.
Kannada credit recall is 6/113 (5.31%). Across the five non-English tagged subsets,
only 6/517 credit messages are classified as credit.

## Annotation audit

84 messages contain "debited", do not contain "credited", and are annotated as credit.
These are potential direction-label errors; all remain in the scored data with their original labels.
All 84 were predicted as debit, matching the explicit wording; the original credit labels still count these as errors.
The check is a limited wording audit, not a full ground-truth review. See label-audit.json.

The 8 unscorable rows are bank-statement documents with no single transaction-direction label.
No duplicates or languages were removed and the classifier was not retrained.

See report.md for overall metrics, predictions.csv for every scored example, and incorrect.csv for mistakes.
