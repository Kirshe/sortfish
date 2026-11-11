# Image classification

Train a classifier to assign one of your labels to each image, then use it through the hosted prediction API or a complete Python or ONNX download.

## Build a classifier

1. Open **Studio**, start a new classifier, and select **Image classification**.
2. Give the classifier a name. Create at least two labels and add images for each label. You can move an image to another label or remove it before validation.
3. Give related photos of the same subject a shared related-image group. Groups stay together during evaluation. Exact duplicates are grouped automatically and cannot have conflicting labels.
4. Select **Validate image dataset**. Review the label counts and the processed previews: these show the crop the classifier actually sees.
5. Continue to training. The run continues in the workspace if you leave the page.
6. Review the held-out metrics, per-label performance, confusion matrix, and mistake thumbnails. Try new files in the image playground.
7. Under **Connect your decision model**, create a classifier API key or download either standalone bundle format.

**Two classes is the minimum.** You do not need three classes. An initial two-class dataset might contain 5–10 varied images per class. The separate minimum of three independent image groups per class allows the default training, validation, and test splits. More representative examples are needed to assess useful quality. Ten total images do not support a task with ten labels under this evaluation policy.

Use variation in subjects, backgrounds, lighting, and camera angles. Avoid treating many nearly identical photos as independent examples. Each prediction always chooses one training label; include representative examples of an “other” label if that is part of your task.

## Files, limits, and preprocessing

| Constraint | Limit |
| --- | --- |
| Formats | JPEG, PNG, static WebP |
| Image size | 5 MiB per file |
| Decoded dimensions | At most 16 megapixels per image |
| Total upload or prediction request | 50 MiB, including multipart overhead |
| Prediction batch | 1–10 images |
| Free dataset | At most 20 labeled images |

Animated, corrupt, unsupported, and oversized images are rejected. Extremely narrow or wide images that would exceed the 16-megapixel intermediate resize budget are also rejected. Each uploaded example counts toward the dataset limit, including duplicates. The server checks the operator-controlled plan during upload, validation, and new training. Larger plan counts do not remove per-file or request byte limits. Paid plan cards remain previews.

Images are oriented using EXIF, converted to RGB, resized so the shortest edge is 256 pixels, and center-cropped to 224 × 224. Transparent pixels are composited on white. Pixel values are rescaled and normalized consistently across training, hosted prediction, and both bundle formats. Objects near an edge can be cropped out; review the processed previews before training.

The first image run downloads its prediction files separately from the text prediction files. Later runs reuse them. The downloaded-files-only option works once those files have been cached. Training and prediction run on CPU by default.

## Interpret the evaluation

Training selects settings using only training groups. The held-out test images do not tune the classifier. The saved head is fitted only to the training partition, so its predictions match the reported evaluation.

Small holdouts are uncertain. For example, ten independent images split evenly across two labels produce eight training images and two test images with the default split. One test mistake changes accuracy by 50 percentage points. Review per-label support and try genuinely new images rather than treating a perfect tiny holdout as proof of quality.

Probabilities are scores, not calibrated confidence estimates. See [evaluation](evaluation.md).

## Predict through the API

Use the prediction endpoint and a key created for this image classifier. Repeat the `images` multipart field for a batch. Your HTTP client sets the boundary; do not manually set a JSON content type.

```sh
curl 'http://127.0.0.1:8000/v1/models/YOUR_MODEL_ID/predict' \
  -H "Authorization: Bearer $SORTEAZY_API_KEY" \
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
