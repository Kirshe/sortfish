# Export and run independently

Choose **Python bundle** or **ONNX bundle** on the results page. Both ZIP formats include all prediction weights, text tokenization or image preprocessing, `classifier.json`, a standalone `classifier.py`, `predict.py`, dependency requirements, and evaluation reports. You do not need this repository or an account on the hosted service to run the extracted bundle. The first export can take several minutes, and complete bundles can be several hundred MB.

After extracting:

```sh
python -m pip install -r requirements.txt
python predict.py
```

Use the same interface with either format:

```python
from classifier import Classifier

classifier = Classifier("/path/to/extracted-bundle")
results = classifier.predict(["Please send me an invoice.", "Where is my parcel?"])
print(results)
```

Load once and reuse the instance. Prediction runs offline after dependencies are installed. For text classifiers, each result contains `text`, `label`, and a `probabilities` dictionary. Keep the exported files together.

For text classifiers, the ONNX graph includes text encoding, normalization, and classification. Its inputs are `input_ids` and `attention_mask` (`int64`, `[batch, sequence]`); its output is `probabilities` (`float64`, `[batch, labels]`). Batch and sequence dimensions are dynamic. The included loader handles tokenization and maps columns to the saved label order. The ONNX runtime package does not require PyTorch. Export preparation requires `requirements-export.txt` on the server.

You can also train and export from the command line:

```sh
.venv/bin/python -m easy_classifiers train \
  --csv examples/support-tickets.csv --out artifacts/support-tickets
.venv/bin/python -m easy_classifiers export \
  --model artifacts/support-tickets/model.json --format python
.venv/bin/python -m easy_classifiers export \
  --model artifacts/support-tickets/model.json --format onnx
```

Run training and export commands from the repository root. Run the exported `predict.py` sample from the extracted bundle directory. For application integration, make the bundled `classifier.py` importable alongside your application and pass the bundle directory to `Classifier`.

## Image bundles

For an image classifier, both formats include the complete image encoder and head, preprocessing, standalone loader, reports, requirements, and an illustrative `example.png`. Training image contents are not included. Reports identify image examples by ID rather than internal paths. Model notices and the encoder license are included.

```python
from classifier import Classifier

classifier = Classifier("/path/to/extracted-bundle")
results = classifier.predict(["/path/to/photo.jpg", "/path/to/another.png"])
print(results)
```

Image results contain `image_index`, `label`, and a `probabilities` dictionary in saved label order. The loader accepts local paths or encoded image bytes. JPEG, PNG, and static WebP inputs retain the hosted limits and use the same orientation, RGB conversion, resize, and crop.

The image ONNX graph contains encoding, feature normalization, and classification. Input `pixel_values` is `float32` with shape `[batch, 3, 224, 224]`; output `probabilities` is `float64` with shape `[batch, labels]`. Batch is dynamic, while image resolution is fixed by preprocessing. The included Pillow/NumPy preprocessing and ONNX Runtime loader do not require PyTorch or Transformers. Python bundles include local encoder files and require PyTorch and Transformers. Both run offline after dependencies are installed and work without importing application modules.

Exports are verified against original predictions at multiple batch sizes before becoming available. See [image classification](image-classification.md) for the complete workflow.

For API access without downloading prediction files, see the [API reference](api-reference.md).
