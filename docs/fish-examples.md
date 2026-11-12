# Studio training tutorial

The website is named **sortfish**; its Builder supports classification tasks using your own text or images. Fish datasets are used for the optional Studio tutorial.

When a user opens Studio, **Learn to train your first classifier** offers an **Image tutorial** and a **Text tutorial**. Loading an example does not start training. The user creates a real dataset and training run in the current workspace, using the same validation, worker, evaluation, prediction, API-key, and export paths as their own classifier.

## Walkthrough

1. Choose **Start image tutorial** or **Start text tutorial**. Review the labeled photos or text and, for text, the column mapping.
2. Select **Validate example dataset**. Review the sample count, class balance, and training/evaluation split. Loading a tutorial dataset observes the workspace plan limit.
3. Select **Continue tutorial**, then **Train classifier**. Follow the actual background-worker progress. A first run may need a few minutes to download prediction files.
4. Inspect the held-out score, per-label results, confusion matrix, and mistakes. Select **Try your classifier** to move to the prediction playground.
5. Choose **Use goldfish sample**, **Use clownfish sample**, or **Use sample text**, then run a prediction. Users can also supply their own input. The sample photos are part of the tutorial dataset, so these predictions are practice with the controls, not an independent quality test.
6. The final tutorial step explains where to create an API key or download a complete Python or ONNX bundle. **Finish tutorial** keeps the results open. **Build with your own data** opens a fresh Builder; the trained tutorial classifier remains in **Your classifiers**.

**Skip tutorial** leaves the normal Builder available. **Exit tutorial** removes the guidance while retaining any dataset or trained run already created. Dismissal is remembered in that browser; **Training tutorial** in an empty Builder opens it again. Progress through an active walkthrough is held in the current page; after a reload, saved runs remain in the classifier library. Visiting the library or another classifier leaves the walkthrough.

## Datasets and sources

| Tutorial | Labels | Dataset |
| --- | --- | --- |
| Image | `goldfish`, `clownfish` | [16 attributed photographs](../examples/fish-images/README.md) |
| Text | `feeding`, `water_quality`, `tank_setup` | [18 original text samples](../examples/fish-text.csv) |

Both datasets fit Free's 20-sample limit. Image and text inputs belong to separate classifiers. Other tasks, names, and labels remain yours to define. Support-ticket and banking example datasets are still available through the normal text Builder, with their existing plan limits.

The photos are Wikimedia Commons thumbnails with individual CC0, public-domain, CC BY, or CC BY-SA terms. [Attribution](../examples/fish-images/README.md) and the [source manifest](../examples/fish-images/sources.json) include creators, source pages, license links, and hashes of the distributed bytes. Known photo sequences from the same session were excluded; one photographer per class was selected for each image. Unknown relationships between subjects may remain. Tutorial sample buttons show creator and license links. Uploaded user images remain private to the workspace.

The fish-care texts are original synthetic examples, not real customer conversations or fish-care advice. The text task routes messages by topic; it does not answer the questions. The image classifier always chooses one of the two trained types, including for unrelated images.

## Evaluation and saved examples

Training uses the normal grouped holdout and training-only cross-validation. With the default seed, the image dataset uses 12 training photos and four held-out photos; the text dataset uses 12 training messages and six held-out messages. These tiny holdouts demonstrate the workflow and do not establish production performance. See [evaluation guidance](evaluation.md).

Saved example artifacts from the earlier implementation remain addressable by `fish-images`, `fish-text`, and `example-classifier` for compatibility with existing keys and requests. These ready-made classifiers are not included in a user's classifier library or count. Sample datasets remain optional choices in the Builder. The tutorial always creates a new training run rather than using these saved heads.

To reproduce the archived reference results (four of four photos and five of six messages correct), maintainers can run `.venv/bin/python scripts/train_fish_examples.py --offline` after caching the prediction files. The script records encoder identity, preprocessing, training-only selection, and split manifests under `artifacts/fish-images/` and `artifacts/fish-text/`; the [image report](../artifacts/fish-images/report.md) and [text report](../artifacts/fish-text/report.md) describe these demonstration results. These scores were not used to change the examples.

To practice ZIP import separately, zip `labels.csv`, `images/`, `README.md`, and `sources.json` from `examples/fish-images/` and upload the ZIP through **Image classification → Import file**. The standard [image import rules](image-classification.md) apply.
