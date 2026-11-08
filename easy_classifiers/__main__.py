import argparse
import os
import sys
from pathlib import Path

from .features import DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description="Train, export, and serve text classifiers with your own labels.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and evaluate on a holdout of complete seed groups")
    training.add_argument("--csv", type=Path, default=Path("data/processed/credit-debit.csv"),
                          help="CSV with text,label and optional id,group_id columns")
    training.add_argument("--out", type=Path, default=Path("artifacts/credit-debit"))
    training.set_defaults(model_id=DEFAULT_MODEL, revision="main", features="modernbert")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--test-fraction", type=float, default=0.2)
    prediction = commands.add_parser("predict", help="Load a saved classifier and classify text")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--text", action="append", required=True)
    evaluation = commands.add_parser("evaluate-finee", help="Score the saved classifier on FinEE's test split; keep duplicates")
    evaluation.add_argument("--model", type=Path, default=Path("artifacts/credit-debit/modernbert/model.json"))
    evaluation.add_argument("--input", type=Path, help="Local FinEE test JSON/JSONL instead of downloading")
    evaluation.add_argument("--out", type=Path, default=Path("artifacts/finee"))
    evaluation.add_argument("--dataset-revision", default="main")
    export = commands.add_parser("export", help="Create a self-contained Python or ONNX bundle")
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--format", choices=["python", "onnx"], default="python")
    export.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    server = commands.add_parser("serve", help="Run the workspace and hosted prediction API")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--workspace", type=Path, default=Path(".web"))
    server.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    for command in [training, prediction, evaluation]:
        command.add_argument("--cache-dir", type=Path, default=Path(".cache"))
        command.add_argument("--offline", action="store_true", help="Use cached/local model files only")
        command.add_argument("--device", default="cpu", help="Encoder device, e.g. cpu or cuda")
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command not in {"serve", "export"} and (args.batch_size < 1 or args.threads < 1):
        parser.error("--batch-size and --threads must be positive")
    try:
        if args.command == "serve":
            if args.host not in {"127.0.0.1", "localhost", "::1"} and not os.environ.get("EASY_CLASSIFIERS_ADMIN_TOKEN"):
                raise ValueError("Set EASY_CLASSIFIERS_ADMIN_TOKEN before serving on a public interface")
            import uvicorn
            from .web import create_app

            uvicorn.run(create_app(args.workspace, args.cache_dir), host=args.host, port=args.port)
            return 0
        if args.command == "export":
            from .exports import build_bundle

            print(build_bundle(args.model.parent, args.cache_dir, args.format))
            return 0
        from .pipeline import predict, train

        if args.command == "evaluate-finee":
            from .evaluate import evaluate_finee

            evaluate_finee(args)
        else:
            (train if args.command == "train" else predict)(args)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.command == "train":
            print("Completed results, if any, remain in the output directory. Model files must be downloaded once before offline embedding runs.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
