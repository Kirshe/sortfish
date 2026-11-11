# Fish examples

sortfish includes two trained classifiers in **Your classifiers**, also available through **Open example classifier** in each Builder. Opening one goes straight to its evaluation, prediction playground, API keys, and Python or ONNX download. No training run is needed to try an included classifier. The first prediction or export downloads its prediction files if they are not already cached.

| Classifier | ID | Labels | Dataset |
| --- | --- | --- | --- |
| Fish types | `fish-images` | `goldfish`, `clownfish` | [16 attributed photographs](../examples/fish-images/README.md) |
| Fish care messages | `fish-text` | `feeding`, `water_quality`, `tank_setup` | [18 original text samples](../examples/fish-text.csv) |

Use **Load example dataset** in either Builder to train your own copy. Both datasets fit Free's 20-sample limit. Text and image inputs belong to separate classifiers. The existing support-ticket dataset remains available, and the larger banking dataset still obeys the workspace plan limit. Existing keys and requests for the older `example-classifier` ID continue to work.

The fish image classifier only distinguishes the two listed types. It always selects one of them for every image, including other fish, drawings, or unrelated objects. The text example routes messages by topic; it does not answer aquarium questions or provide care advice. The homepage is an illustrative preview; the Studio playground runs the actual trained classifiers.

## Sources and evaluation

The photos are Wikimedia Commons thumbnails with individual CC0, public-domain, CC BY, or CC BY-SA terms. [Photo attribution](../examples/fish-images/README.md) and the [source manifest](../examples/fish-images/sources.json) include creators, source pages, license links, and hashes of the distributed bytes. Known photo sequences from the same session were excluded; one photographer per class was selected for each image. Unknown relationships between subjects may remain. Homepage photos have visible credit links. Uploaded user images remain private to the workspace.

The fish-care texts were written as synthetic examples for this project. They are not real customer conversations, independently collected evaluation data, or a source of fish-care facts.

Training uses the normal grouped holdout, training-only cross-validation, and frozen prediction files. Saved heads use only the training partition. The image example uses 12 training photos and four held-out photos; all four were classified correctly. The text example uses 12 training messages and six held-out messages; five were classified correctly. These tiny results demonstrate the workflow and do not establish production performance. The classes and sample selection were fixed before training; no changes were made in response to the holdout scores. See the saved [image evaluation](../artifacts/fish-images/report.md), [text evaluation](../artifacts/fish-text/report.md), and [evaluation guidance](evaluation.md).

## Rebuild the included classifiers

Install the normal project dependencies, then run from the repository root:

```sh
.venv/bin/python scripts/train_fish_examples.py
# Once prediction files are cached:
.venv/bin/python scripts/train_fish_examples.py --offline
```

This uses the same dataset validation, preprocessing, split, parameter selection, and persistence code as Studio. It writes the small heads, reports, predictions, and split manifests to `artifacts/fish-images/` and `artifacts/fish-text/`. Encoder revisions and preprocessing metadata are recorded in each saved model. Training images are not added to export bundles; exported bundles contain the complete prediction weights and a standalone runtime.

To exercise image ZIP import with the bundled photos:

```sh
cd examples/fish-images
zip -r /tmp/fish-types.zip labels.csv images README.md sources.json
```

Choose **Image classification → Import file**, upload that ZIP, and validate it. Labels and group IDs come from `labels.csv`; images retain their attribution files in the ZIP. The normal import limits apply.
