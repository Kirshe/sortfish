# Indian Payment SMS Corpus

Source: https://github.com/skyaara/indian-payment-sms-dataset

Credit: SplitEasy contributors, Indian Payment SMS Corpus.

Version: 0.2.0. Retrieved on 2026-11-03 from the upstream `main` branch.
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
See LICENSE.txt and SOURCES.txt for the license notice and upstream credits.

## Files

- `indian-payment-sms-dataset.json`: complete corpus, including upstream metadata,
  labels, provenance, and variant relationships.
- `LICENSE.txt`: upstream license text, retrieved from the rendered GitHub page.
- `SOURCES.txt`: upstream source ledger, retrieved as rendered text. Link labels
  and formatting differ from the original Markdown; consult the source URL in
  that file for the original links.

The JSON was retrieved in numbered text segments using the browsing tool because
direct terminal downloads could not resolve the host. Segments were assembled
in order, with complete line coverage and matching overlapping lines, and the
result was parsed and validated. Supporting documents use rendered page text,
so this directory is not a byte-for-byte clone of the upstream repository.

## Contents

172 synthetic, redacted SMS records: 58 seed fixtures and 114 numeric variants.
These are invented examples based on public parser grammars, not private inbox
messages or a representative sample of real banking traffic.

| `kind` | Records |
| --- | ---: |
| debit | 78 |
| non_financial | 43 |
| credit | 15 |
| upcoming | 9 |
| card_bill | 6 |
| refund | 6 |
| reversal | 6 |
| declined | 3 |
| failed | 3 |
| mandate | 3 |

`raw_sms` contains the input text; `kind` contains the message category.
The upstream `expected.bookable` boolean has 78 true and 94 false values.
It expresses this corpus's expense-booking decision, not a general indicator
that a message is financial or describes any completed transaction.

## Future training and evaluation

Keep a seed and every record referring to it through `variant_of` in the same
split. Randomly splitting individual rows would allow nearly identical message
templates to appear in both training and evaluation data. Review similar seed
templates as well. Several classes have very few independent seed examples.

This raw download contains no added training/evaluation splits or labels.

Local JSON SHA-256 (not independently compared with an upstream checksum):

```text
15ad367803331d0666ad6aac1846ec8355cf71689193d066447e33c26043e8dc
```
