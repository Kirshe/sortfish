# SMS fixture evaluation

Evaluated the saved frozen-ModernBERT credit/debit classifier on `tests/sms-fixtures.json`.
The fixture data was not added to training. Only SMS bodies were passed to the encoder.

Direction: **8/9 correct (88.9%)**, macro-F1 **0.800**. Seven debit fixtures were correct; one of two credit fixtures was correct.
The two fixtures expected to be ignored are excluded from direction metrics.

| Fixture | Expected | Predicted | Result |
| --- | --- | --- | --- |
| debit-with-available-balance | debit | debit | correct |
| card-spend | debit | debit | correct |
| upi-pay | debit | debit | correct |
| credit-refund | credit | credit | correct |
| ignore-otp | ignored | debit | out of scope: no ignore class |
| ignore-promo | ignored | debit | out of scope: no ignore class |
| hdfc-sender-institution | debit | debit | correct |
| card-with-available-limit | debit | debit | correct |
| emi-savings-and-loan-account | debit | debit | correct |
| loan-credit-to-loan-account | credit | debit | incorrect |
| emi-savings-only-is-bank | debit | debit | correct |

The incorrect direction prediction was:

> Rs.50,000.00 credited to Loan A/c XX7788 on 01-Sep-26.

Expected credit; predicted debit (p_debit 0.574).

No exact SMS body matched the training partition.

Some fixture bodies share similar wording, so these are per-fixture results rather than independent-template results.
Amounts, account numbers, institutions, channels, dates, and other extraction fields were not evaluated.
Class probabilities are not calibrated confidence estimates.

See `report.json` for full probabilities, metrics, and input/model checksums.
