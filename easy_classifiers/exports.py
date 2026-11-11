"""Self-contained Python and end-to-end ONNX classifier bundles."""

import hashlib
import json
import shutil
import tempfile
import threading
import zipfile
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .classifier import Classifier


_export_lock = threading.Lock()


class PredictionGraph(torch.nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.binary = len(head.get("labels", [0, 1])) == 2
        self.register_buffer("weights", torch.tensor(head["weights"], dtype=torch.float64))
        self.register_buffer("bias", torch.tensor(head["bias"], dtype=torch.float64))

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.classify(hidden)

    def classify(self, hidden):
        features = F.normalize(hidden.float(), dim=1).double()
        if self.binary:
            positive = torch.sigmoid(features @ self.weights + self.bias)
            return torch.stack([1 - positive, positive], dim=1)
        return torch.softmax(features @ self.weights.T + self.bias, dim=1)


def build_bundle(model_folder, cache_dir, format="python"):
    if format not in {"python", "onnx"}:
        raise ValueError("Export format must be python or onnx")
    model_folder = Path(model_folder)
    if json.loads((model_folder / "model.json").read_text()).get("input_type") == "image":
        from .image_exports import build_image_bundle
        return build_image_bundle(model_folder, cache_dir, format, _export_lock)
    digest = hashlib.sha256((model_folder / "model.json").read_bytes()
                            + Path(__file__).read_bytes()
                            + Path(__file__).with_name("bundle_runtime.py").read_bytes()).hexdigest()[:16]
    export_dir = model_folder / "exports"
    destination = export_dir / f"{format}-v1-{digest}.zip"
    with _export_lock:
        if destination.is_file():
            return destination
        if format == "onnx":
            try:
                import onnx  # noqa: F401
                import onnxruntime  # noqa: F401
                import onnxscript  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Install requirements-export.txt on the server to enable ONNX exports") from exc
        classifier = Classifier(model_folder / "model.json", cache_dir=cache_dir, offline=True)
        if classifier.encoder is None:
            raise ValueError("This older classifier cannot be exported. Train a new classifier first.")
        encoder = classifier.encoder
        export_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=export_dir) as temporary:
            folder = Path(temporary)
            tokenizer_dir = folder / "tokenizer"
            encoder.tokenizer.save_pretrained(tokenizer_dir)
            config = {"schema_version": 1, "format": format, "task": "single_label_classification",
                      "labels": classifier.labels, "max_tokens": encoder.metadata["max_tokens"],
                      "pad_token_id": encoder.tokenizer.pad_token_id, "head": classifier.artifact["head"]}
            if format == "python":
                encoder.model.save_pretrained(folder / "encoder", safe_serialization=True)
                requirements = (f"numpy>=1.26\ntokenizers=={version('tokenizers')}\ntorch>=2.6,<3\n"
                                f"transformers=={version('transformers')}\n")
            else:
                export_onnx(encoder, classifier.artifact["head"], folder / "classifier.onnx")
                requirements = f"numpy>=1.26\ntokenizers=={version('tokenizers')}\nonnxruntime>=1.20,<2\n"
            (folder / "classifier.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
            shutil.copyfile(Path(__file__).with_name("bundle_runtime.py"), folder / "classifier.py")
            (folder / "predict.py").write_text(
                'import json\nfrom classifier import Classifier\n\n'
                'classifier = Classifier()\n'
                'print(json.dumps(classifier.predict(["Please send me an invoice."]), indent=2))\n')
            (folder / "requirements.txt").write_text(requirements)
            (folder / "README.md").write_text(
                f"# Your classifier ({format})\n\n"
                "Extract this archive, then run:\n\n```sh\n"
                "python -m pip install -r requirements.txt\npython predict.py\n```\n\n"
                "Reuse it in your application:\n\n```python\nfrom classifier import Classifier\n\n"
                "classifier = Classifier('/path/to/extracted-bundle')\n"
                "results = classifier.predict(['Your text here'])\nprint(results)\n```\n\n"
                "All prediction weights and tokenizer files are included. Prediction runs offline after dependencies "
                "are installed. Keep the bundle files together. Load once and reuse the instance.\n\n"
                "Outputs contain text, label, and a probabilities dictionary in the saved label order. "
                "Scores are not calibrated confidence estimates. Oversized inputs fail without truncation.\n\n"
                + ("classifier.onnx includes text encoding, normalization, and classification. "
                   "Inputs: input_ids and attention_mask (int64, [batch, sequence]); "
                   "output: probabilities (float64, [batch, labels]). Both dimensions are dynamic. "
                   "Use tokenizer/tokenizer.json for text preprocessing.\n" if format == "onnx" else ""))
            for name in ["report.json", "report.md", "predictions.csv", "split.json"]:
                if (model_folder / name).is_file():
                    shutil.copyfile(model_folder / name, folder / name)
            if (folder / "report.md").is_file():
                lines = (folder / "report.md").read_text().splitlines()
                (folder / "report.md").write_text("\n".join(["# Classifier evaluation", *lines[1:]]) + "\n")
            # Retain the original artifact for existing Python integrations.
            shutil.copyfile(model_folder / "model.json", folder / "model.json")
            archive_path = folder / "bundle.zip"
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                for file in sorted(folder.rglob("*")):
                    if file.is_file() and file != archive_path:
                        archive.write(file, file.relative_to(folder))
            archive_path.replace(destination)
        return destination


def export_onnx(encoder, head, destination):
    # Eager attention avoids runtime-specific fused attention operators in the graph.
    from transformers import AutoModel
    import numpy as np
    import onnxruntime as ort

    model = AutoModel.from_config(encoder.model.config, attn_implementation="eager", torch_dtype=torch.float32)
    model.load_state_dict(encoder.model.state_dict())
    model.eval()
    graph = PredictionGraph(model, head).eval()
    tokens = encoder.tokenizer(["Example text for export", "Another example"], padding=True, return_tensors="pt")
    inputs = (tokens["input_ids"], tokens["attention_mask"])
    with torch.inference_mode():
        torch.onnx.export(graph, inputs, str(destination), input_names=["input_ids", "attention_mask"],
                          output_names=["probabilities"], opset_version=18, dynamo=False,
                          dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                                        "attention_mask": {0: "batch", 1: "sequence"},
                                        "probabilities": {0: "batch"}})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(destination), sess_options=options, providers=["CPUExecutionProvider"])
    # Verify a different batch and sequence length as well as the traced example.
    reference = PredictionGraph(encoder.model, head).eval()
    for texts in [["Example"], ["Short", "A longer example text", "Third text"],
                  ["Example " * min(160, encoder.metadata["max_tokens"] - 2)]]:
        batch = encoder.tokenizer(texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            expected = reference(batch["input_ids"], batch["attention_mask"]).numpy()
        actual = session.run(None, {key: batch[key].numpy() for key in ["input_ids", "attention_mask"]})[0]
        if not np.allclose(expected, actual, atol=1e-5, rtol=1e-4):
            raise RuntimeError("ONNX export did not pass prediction verification")
