"""One serial training worker, launched and owned by the local web server."""

import argparse
import json
import time

import torch

from .data import load_examples
from .features import FrozenEncoder
from .pipeline import save_result, split_manifest, train_one, write_json
from .workspace import Workspace


def execute_run(workspace, run, cache_dir):
    run_id = run["id"]
    folder = workspace.run_folder(run_id)
    settings = run["settings"]
    try:
        rows = load_examples(folder / "data.csv")
        manifest, training, test = split_manifest(rows, settings["seed"], 0.2)
        write_json(folder / "split.json", manifest)
        encoder = (FrozenEncoder(cache_dir=cache_dir, offline=settings["offline"])
                   if settings["features"] == "modernbert" else None)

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
