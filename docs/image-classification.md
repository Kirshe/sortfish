# Image classification

Train a classifier to assign one of your labels to each image, then use it through the hosted prediction API or a complete Python or ONNX download.

## Build a classifier

1. Open **Studio**, start a new classifier, and select **Image classification**.
2. Give the classifier a name. Choose **Add examples** to create at least two classes and add images, or **Import file** to upload a ZIP with one folder per label.
3. If photos show the same subject, assign a shared related-image group by hand or in a ZIP with a label CSV. Groups stay together during evaluation. Exact duplicates are grouped automatically and cannot have conflicting labels.
4. Select **Validate image dataset** or **Validate ZIP dataset**. Review the label counts and whole-photo previews. You do not need to resize or crop your photos before uploading.
5. Continue to training. The run continues in the workspace if you leave the page.
6. Review the held-out metrics, per-label performance, confusion matrix, and mistake thumbnails. Try new files in the image playground.
7. Under **Connect your decision model**, create a classifier API key or download either standalone bundle format.

**Two classes is the minimum.** You do not need three classes. An initial two-class dataset might contain 5–10 varied images per class. The separate minimum of three independent image groups per class allows the default training, validation, and test splits. More representative examples are needed to assess useful quality. Ten total images do not support a task with ten labels under this evaluation policy.

Use variation in subjects, backgrounds, lighting, and camera angles. Avoid treating many nearly identical photos as independent examples. Each prediction always chooses one training label; include representative examples of an “other” label if that is part of your task.

## Import an image ZIP

Choose **Import file** and select a ZIP with one folder per label. Put JPEG (`.jpg` or `.jpeg`), PNG, or static WebP images directly in each label folder. The folders can be at the ZIP root or inside one common parent folder. Folder names must still be distinct after trimming leading and trailing spaces.

```text
photos.zip
  cat/
    cat-1.jpg
    cat-2.jpg
    cat-3.jpg
  dog/
    dog-1.jpg
    dog-2.jpg
    dog-3.jpg
```

If you need to group related photos or list files explicitly, include exactly one UTF-8 CSV. When present, its rows are used instead of folder names. The CSV must have `filename,label` columns; `class` is accepted as an alias for `label`. An optional `group_id` column groups related images. List each filename once, relative to the CSV's folder, with forward slashes and matching case.

For example:

```text
photos.zip
  labels.csv
  images/
    cat-1.jpg
    cat-2.jpg
    cat-3.jpg
    dog-1.jpg
    dog-2.jpg
    dog-3.jpg
```

```csv
filename,label
images/cat-1.jpg,cat
images/cat-2.jpg,cat
images/cat-3.jpg,cat
images/dog-1.jpg,dog
images/dog-2.jpg,dog
images/dog-3.jpg,dog
```

The CSV and image folders may also be inside a common parent folder in the ZIP. Only images listed in the CSV become examples; unlisted files are ignored. Missing referenced files, duplicate names, conflicting labels, invalid image content, unsafe paths, links, and password-protected archives are rejected. The archive is read without extracting its paths onto the server filesystem. Normal stored or deflated ZIP compression is supported.

Choose **Validate ZIP dataset** to import and validate in one step. A rejected ZIP does not leave a partial dataset. Review the same class counts and processed previews as a manually assembled image dataset, then continue to the shared training flow. The original ZIP is not needed after import. ZIPs are for dataset import; the prediction playground and public API continue to accept individual image files.

ZIP uploads share the 50 MiB total request limit, including multipart overhead. The ZIP must also expand to at most 50 MiB, an optional CSV must be at most 5 MiB, and each example must satisfy the existing image limits. Free allows 20 images, whether the labels come from folders or a CSV. Importing a ZIP does not change the plan or the required independent examples per class.

## Files, limits, and preprocessing

| Constraint | Limit |
| --- | --- |
| Image formats | JPEG, PNG, static WebP |
| Image size | 5 MiB per file |
| Decoded dimensions | At most 16 megapixels per image |
| Total upload or prediction request | 50 MiB, including multipart overhead |
| Prediction batch | 1–10 images |
| Free dataset | At most 20 labeled images |

Animated, corrupt, unsupported, and oversized images are rejected. Extremely narrow or wide images that would exceed the 16-megapixel intermediate resize budget are also rejected. Each uploaded example counts toward the dataset limit, including duplicates. The server checks the operator-controlled plan during upload, validation, and new training. Larger plan counts do not remove per-file or request byte limits. Paid plan cards remain previews.

Images are oriented using EXIF and converted to RGB, with transparent pixels composited on white. Training automatically compares a 224 × 224 center crop with the whole photo resized to fit inside the same square without stretching. Your classifier uses the whole photo if that works better on its training validation groups, and the center crop otherwise. Mistake thumbnails, hosted prediction, and both bundle formats use the preparation chosen during training. Existing classifiers and their downloads keep their saved preparation.

The first image run downloads its prediction files separately from the text prediction files. Later runs reuse them. The downloaded-files-only option works once those files have been cached. Training and prediction run on CPU by default.

## Interpret the evaluation

Training selects settings using only training groups. The held-out test images do not tune the classifier. The saved head is fitted only to the training partition, so its predictions match the reported evaluation.

Small holdouts are uncertain. For example, ten independent images split evenly across two labels produce eight training images and two test images with the default split. One test mistake changes accuracy by 50 percentage points. Review per-label support and try genuinely new images rather than treating a perfect tiny holdout as proof of quality.

Probabilities are scores, not calibrated confidence estimates. See [evaluation](evaluation.md).

## Predict through the API

Use the prediction endpoint and a key created for this image classifier. Repeat the `images` multipart field for a batch. Your HTTP client sets the boundary; do not manually set a JSON content type.

```sh
curl 'http://127.0.0.1:8000/v1/models/YOUR_MODEL_ID/predict' \
  -H "Authorization: Bearer $SORTFISH_API_KEY" \
  -F 'images=@photo.jpg' \
  -F 'images=@another.png'
```

Results contain `image_index` (starting at zero), `label`, and all label `probabilities`, in input order. The response also includes `model_id` and `request_id`. Image bytes and internal file paths are not returned. `GET /v1/models/{model_id}` identifies `input_type: "image"` and the relevant image limits. The typed `/v1/systemone` endpoint currently supports text classifiers; image clients use the multipart prediction endpoint.

See the [API reference](api-reference.md) for Python examples, authentication, errors, and the complete contract.

## Run independently

Both download formats contain preprocessing, prediction weights, a standalone loader, requirements, reports, and a working example. Training images are not included. The included geometric sample is an illustration, not a quality benchmark.

```sh
python -m pip install -r requirements.txt
python predict.py
```

```python
from classifier import Classifier

classifier = Classifier("/path/to/extracted-bundle")
results = classifier.predict(["/path/to/photo.jpg", "/path/to/another.png"])
print(results)
```

The Python bundle includes local encoder weights. The ONNX bundle includes image encoding, normalization, and classification in one graph, with decoding and preprocessing in its loader. It requires neither this repository nor PyTorch. Both run offline after their dependencies are installed. See [exports](exports.md) for tensor details.
