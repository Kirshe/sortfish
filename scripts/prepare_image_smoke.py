"""Download a small, attributed photo set for the opt-in two-class browser check."""

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from easy_classifiers.image_processing import MAX_IMAGE_BYTES, decode_image, image_digest


SOURCE = "https://huggingface.co/datasets/timm/oxford-iiit-pet"
ORIGINAL = "https://www.robots.ox.ac.uk/~vgg/data/pets/"
ROWS = "https://datasets-server.huggingface.co/rows?dataset=timm%2Foxford-iiit-pet&config=default&split=train&offset=0&length=100"


def prepare(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(ROWS, headers={"User-Agent": "sortfish-image-flow-test/1.0"}), timeout=45) as response:
        data = json.load(response)
    features = {feature["name"]: feature["type"] for feature in data["features"]}
    classes = features["label_cat_dog"]["names"]
    if classes != ["cat", "dog"]:
        raise ValueError("Dataset species labels changed; inspect the source before using this check")
    breeds = features["label"]["names"]
    selected = []
    for label in classes:
        candidates = [item for item in data["rows"] if classes[item["row"]["label_cat_dog"]] == label]
        if len(candidates) < 15:
            raise ValueError("The source page needs at least 15 photos per species")
        for position, item in enumerate(candidates[:15]):
            row = item["row"]
            if not re.fullmatch(r"[A-Za-z0-9_]+", row["image_id"]):
                raise ValueError("Unexpected source image ID")
            selected.append({"label": label, "breed": breeds[row["label"]], "id": row["image_id"],
                             "source_row": item["row_idx"], "url": row["image"]["src"],
                             "use": "dataset" if position < 10 else "external_test"})

    def download(item):
        path = output / (item["id"] + ".jpg")
        if not path.is_file():
            if not item["url"].startswith("https://"):
                raise ValueError("Expected an HTTPS image URL")
            with urlopen(Request(item["url"], headers={"User-Agent": "sortfish-image-flow-test/1.0"}), timeout=45) as response:
                content = response.read(MAX_IMAGE_BYTES + 1)
            decode_image(content)
            path.write_bytes(content)
        content = path.read_bytes()
        return {key: value for key, value in item.items() if key != "url"} | {
            "path": path.name, "sha256": hashlib.sha256(content).hexdigest(), "pixel_sha256": image_digest(content),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(download, selected))
    if len({row["pixel_sha256"] for row in samples}) != len(samples):
        raise ValueError("The selected dataset and external test photos contain duplicate image content")
    manifest = {"source": SOURCE, "original_source": ORIGINAL, "dataset_split": "train",
                "prepared_at": datetime.now(timezone.utc).isoformat(),
                "license": "CC BY-SA 4.0; original image copyrights retained", "images": samples}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Real-photo workflow check\n\n"
        "Oxford-IIIT Pet Dataset, by O. M. Parkhi, A. Vedaldi, A. Zisserman, and C. V. Jawahar, "
        "Cats and Dogs (CVPR 2012).\n\n"
        f"Original dataset and license: {ORIGINAL}\nMirror: {SOURCE}\n"
        "License: CC BY-SA 4.0; copyright remains with original image owners.\n\n"
        "Unmodified JPEGs, selected from the first 100 rows without measuring classifier predictions. "
        "First 10 per species form the uploaded dataset; the next 5 per species are separate test inputs. "
        "The manifest records image IDs, source row indices, species, breeds, and content hashes. "
        "All 30 decoded images have distinct hashes, but subject-level relationships are not known. "
        "This is a small workflow smoke test, not a production benchmark.\n", encoding="utf-8")
    print(f"Prepared {len(samples)} photos: 20 dataset images and 10 separate test images.")
    print(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/image-flow-real-photos")
    prepare(parser.parse_args().output)
