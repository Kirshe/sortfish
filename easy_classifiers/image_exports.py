"""Complete image exports with verified encoder-plus-head ONNX graphs."""

import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .classifier import Classifier
from .exports import PredictionGraph
from .image_processing import preprocess_image


class ImagePredictionGraph(PredictionGraph):
    def forward(self, pixel_values):
        return self.classify(self.encoder(pixel_values=pixel_values).last_hidden_state[:, 0])


def sample_image():
    image = Image.new("RGB", (280, 240), "#f4eee7")
    draw = ImageDraw.Draw(image)
    draw.ellipse((50, 30, 230, 210), fill="#df6d45")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def export_image_onnx(encoder, head, destination):
    import onnxruntime as ort

    graph = ImagePredictionGraph(encoder.model, head).eval()
    pixels = torch.from_numpy(preprocess_image(sample_image(), encoder.metadata["preprocessing"]))[None]
    with torch.inference_mode():
        torch.onnx.export(graph, (pixels,), str(destination), input_names=["pixel_values"],
                          output_names=["probabilities"], opset_version=18, dynamo=False,
                          dynamic_axes={"pixel_values": {0: "batch"}, "probabilities": {0: "batch"}})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(destination), sess_options=options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    for count in (1, 3):
        varied = rng.normal(size=(count, 3, 224, 224)).astype(np.float32)
        with torch.inference_mode():
            expected = graph(torch.from_numpy(varied)).numpy()
        actual = session.run(None, {"pixel_values": varied})[0]
        if not np.allclose(expected, actual, atol=1e-5, rtol=1e-4):
            raise RuntimeError("Image ONNX export did not pass prediction verification")


def build_image_bundle(model_folder, cache_dir, format, lock):
    source = Path(__file__).parent
    digest = hashlib.sha256((model_folder / "model.json").read_bytes())
    for name in ("image_exports.py", "image_processing.py", "image_bundle_runtime.py", "exports.py", "image_model_license.txt"):
        digest.update((source / name).read_bytes())
    export_dir = model_folder / "exports"
    destination = export_dir / f"{format}-image-v1-{digest.hexdigest()[:16]}.zip"
    with lock:
        if destination.is_file():
            return destination
        classifier = Classifier(model_folder / "model.json", cache_dir=cache_dir, offline=True)
        encoder = classifier.encoder
        export_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=export_dir) as temporary:
            folder = Path(temporary)
            config = {"schema_version": 2, "input_type": "image", "format": format,
                      "task": "single_label_classification", "labels": classifier.labels,
                      "head": classifier.artifact["head"], "preprocessing": encoder.metadata["preprocessing"]}
            requirements = f"numpy=={version('numpy')}\nPillow=={version('Pillow')}\n"
            if format == "python":
                encoder.model.save_pretrained(folder / "encoder", safe_serialization=True)
                requirements += f"torch=={version('torch').split('+', 1)[0]}\ntransformers=={version('transformers')}\n"
            else:
                export_image_onnx(encoder, classifier.artifact["head"], folder / "classifier.onnx")
                requirements += "onnxruntime>=1.20,<2\n"
            (folder / "classifier.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
            shutil.copyfile(source / "image_bundle_runtime.py", folder / "classifier.py")
            shutil.copyfile(source / "image_processing.py", folder / "image_processing.py")
            shutil.copyfile(model_folder / "model.json", folder / "model.json")
            for name in ("report.json", "report.md", "predictions.csv", "split.json"):
                if (model_folder / name).is_file():
                    shutil.copyfile(model_folder / name, folder / name)
            (folder / "example.png").write_bytes(sample_image())
            (folder / "predict.py").write_text(
                'import json\nfrom pathlib import Path\nfrom classifier import Classifier\n\n'
                'classifier = Classifier()\n'
                'print(json.dumps(classifier.predict([Path(__file__).with_name("example.png")]), indent=2))\n')
            (folder / "requirements.txt").write_text(requirements)
            (folder / "README.md").write_text(
                f"# Your image classifier ({format})\n\n"
                "Install dependencies and run the included illustrative image:\n\n```sh\n"
                "python -m pip install -r requirements.txt\npython predict.py\n```\n\n"
                "Use your own images:\n\n```python\nfrom classifier import Classifier\n"
                "classifier = Classifier('/path/to/extracted-bundle')\n"
                "print(classifier.predict(['/path/to/image.jpg']))\n```\n\n"
                "All weights and preprocessing are included. Predictions run offline after dependencies are installed; "
                "keep the bundle files together. JPEG, PNG, and static WebP files up to 5 MiB and 16 megapixels are supported. "
                "Images are prepared automatically using the same settings as the hosted classifier. "
                "Outputs contain image_index, label, and probabilities in saved label order. Scores are not calibrated confidence. "
                "Training images are not included. example.png is an original geometric illustration created by sortfish, "
                "provided under CC0; it does not demonstrate your classifier's accuracy.\n\n"
                + ("classifier.onnx contains image encoding, feature normalization, and classification. "
                   "Input pixel_values: float32 [batch,3,224,224]; output probabilities: float64 [batch,labels]. "
                   "Batch is dynamic; the standalone loader performs decoding and preprocessing.\n" if format == "onnx" else ""))
            (folder / "MODEL_NOTICES.txt").write_text(
                "The pretrained image encoder is provided by Meta under Apache License 2.0.\n"
                "Model source and model card: https://huggingface.co/facebook/dinov2-small\n"
                "Original license: https://github.com/facebookresearch/dinov2/blob/main/LICENSE\n")
            shutil.copyfile(source / "image_model_license.txt", folder / "IMAGE_MODEL_LICENSE.txt")
            archive_path = folder / "bundle.zip"
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                for file in sorted(folder.rglob("*")):
                    if file.is_file() and file != archive_path:
                        archive.write(file, file.relative_to(folder))
            archive_path.replace(destination)
    return destination
