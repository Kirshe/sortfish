"""One serial training worker, launched and owned by the local web server."""

import argparse
import json
import time

import torch

from .data import load_examples
from .features import FrozenEncoder
from .image_data import load_image_examples
from .image_features import FrozenImageEncoder
from .pipeline import save_result, split_manifest, train_one, write_json
from .workspace import Workspace


def execute_run(workspace, run, cache_dir):
    run_id = run["id"]
    folder = workspace.run_folder(run_id)
    settings = run["settings"]
    try:
        image_input = settings.get("input_type", "text") == "image"
        rows = load_image_examples(folder / "data.json") if image_input else load_examples(folder / "data.csv")
        manifest, training, test = split_manifest(rows, settings["seed"], 0.2)
        write_json(folder / "split.json", manifest)
        encoder_type = FrozenImageEncoder if image_input else FrozenEncoder
        encoder = encoder_type(cache_dir=cache_dir, offline=settings["offline"])

        def progress(phase, value):
            workspace.update_run(run_id, phase=phase, progress=value)

        artifact, report, predictions = train_one(
            settings["features"], rows, training, test, encoder,
            seed=settings["seed"], progress=progress,
        )
        save_result(folder, artifact, report, predictions)
        workspace.update_run(run_id, status="succeeded", phase="completed", progress=100,
                             result_json=json.dumps({"labels": artifact["labels"],
                                                     "metrics": report["seed_metrics"],
                                                     "input_type": "image" if image_input else "text",
                                                     "features": settings["features"]}))
    except Exception as exc:
        workspace.update_run(run_id, status="failed", phase="failed", error=str(exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    workspace = Workspace(args.workspace)
    workspace.recover_interrupted()
    while True:
        run = workspace.claim_run()
        if run:
            execute_run(workspace, run, args.cache_dir)
        else:
            time.sleep(0.4)


if __name__ == "__main__":
    main()
