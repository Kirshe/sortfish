# Export and run independently

Choose **Python bundle** or **ONNX bundle** on the results page. Both ZIP formats include all prediction weights, the tokenizer, `classifier.json`, a standalone `classifier.py`, `predict.py`, dependency requirements, and evaluation reports. You do not need this repository or an account on the hosted service to run the extracted bundle. The first export can take several minutes, and complete bundles can be several hundred MB.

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

Load once and reuse the instance. Prediction runs offline after dependencies are installed. Each result contains `text`, `label`, and a `probabilities` dictionary. Keep the exported files together.

The ONNX graph includes text encoding, normalization, and classification. Its inputs are `input_ids` and `attention_mask` (`int64`, `[batch, sequence]`); its output is `probabilities` (`float64`, `[batch, labels]`). Batch and sequence dimensions are dynamic. The included loader handles tokenization and maps columns to the saved label order. The ONNX runtime package does not require PyTorch. Export preparation requires `requirements-export.txt` on the server.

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

For API access without downloading prediction files, see the [API reference](api-reference.md).
