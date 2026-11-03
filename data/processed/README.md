# Credit versus debit SMS

`credit-debit.csv` is derived from the Indian Payment SMS Corpus v0.2.0.

Attribution: SplitEasy contributors, Indian Payment SMS Corpus.
Source: https://github.com/skyaara/indian-payment-sms-dataset
License: CC BY 4.0. See [license](../raw/indian-payment-sms/LICENSE.txt) and
[source notes](../raw/indian-payment-sms/SOURCES.txt).

## Preparation

From the project root, run:

```sh
python scripts/prepare_credit_debit.py
```

The script selects records whose upstream `expected.direction` is `credit` or
`debit`. Credit includes refunds; debit includes spending on credit cards.
The target is transaction direction, not the type of card used.

Reversals, future payments, failed/declined payments, mandates, bills, and
non-financial messages are excluded. The resulting binary task assumes an
input describing a completed credit or debit; these labels do not establish
how a classifier should handle other SMS messages.

| Label | Messages | Independent seed groups |
| --- | ---: | ---: |
| credit | 21 | 7 |
| debit | 78 | 26 |
| Total | 99 | 33 |

## Columns

- `id`: upstream record identifier.
- `text`: upstream `raw_sms`, preserved without text normalization.
- `label`: upstream transaction direction.
- `group_id`: upstream `variant_of` when present, otherwise the record ID.

All messages sharing a `group_id` must stay in the same training/evaluation
split. Review similarities across seed groups as well. Credit has only seven
independent seed groups, so evaluation will be preliminary. Training commands
save grouped splits and model results under `artifacts/credit-debit`; this CSV
contains all selected examples.
