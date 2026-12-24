"""Command-line interface (`ft-slm`) for fine-tuning and evaluating SLMs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from typing import Any

from fine_tuning_slms import __version__
from fine_tuning_slms.config import MODEL_PRESETS, get_preset


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "package": "fine-tuning-slms",
        "version": __version__,
        "python": sys.version.split()[0],
        "presets": sorted(MODEL_PRESETS.keys()),
        "dependencies": {
            "torch": _module_available("torch"),
            "transformers": _module_available("transformers"),
            "datasets": _module_available("datasets"),
            "accelerate": _module_available("accelerate"),
        },
        "device": "cpu",
    }
    if info["dependencies"]["torch"]:
        import torch

        if torch.cuda.is_available():
            info["device"] = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["device"] = "mps"
    return info


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `ft-slm` argument parser."""
    parser = argparse.ArgumentParser(
        prog="ft-slm",
        description="Fine-tune and evaluate Small Language Models (BERT, RoBERTa) on text classification.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # presets
    p_presets = subparsers.add_parser("presets", help="List built-in model/training presets.")
    p_presets.add_argument("--json", action="store_true", help="Output presets as JSON.")

    # info
    p_info = subparsers.add_parser("info", help="Show environment, device, and dependency status.")
    p_info.add_argument("--json", action="store_true", help="Output environment info as JSON.")

    # train
    p_train = subparsers.add_parser("train", help="Fine-tune a sequence classification model.")
    p_train.add_argument(
        "--preset",
        default="roberta-pytorch",
        choices=sorted(MODEL_PRESETS.keys()),
        help="Built-in preset to start from (default: roberta-pytorch).",
    )
    p_train.add_argument("--model", dest="model_checkpoint", help="Override model checkpoint.")
    p_train.add_argument("--dataset", dest="dataset_name", help="Override Hugging Face dataset.")
    p_train.add_argument("--backend", choices=["pytorch", "trainer"], help="Training backend.")
    p_train.add_argument("--epochs", type=int, help="Number of training epochs.")
    p_train.add_argument("--batch-size", type=int, help="Training batch size.")
    p_train.add_argument("--eval-batch-size", type=int, help="Evaluation batch size.")
    p_train.add_argument("--lr", dest="learning_rate", type=float, help="Learning rate.")
    p_train.add_argument("--max-length", type=int, help="Max token sequence length.")
    p_train.add_argument("--grad-accum", dest="gradient_accumulation_steps", type=int)
    p_train.add_argument("--max-train-samples", type=int, help="Optional training subset size.")
    p_train.add_argument("--max-eval-samples", type=int, help="Optional evaluation subset size.")
    p_train.add_argument(
        "--precision",
        choices=["auto", "fp32", "fp16", "bf16"],
        default="auto",
        help="Mixed-precision mode (default: auto).",
    )
    p_train.add_argument("--device", default="auto", help="Device: auto, cuda, mps, or cpu.")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_train.add_argument(
        "--output-dir",
        default="./outputs/slm_classifier",
        help="Directory to save best model and training logs.",
    )
    p_train.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved TrainConfig as JSON without starting training.",
    )

    # predict
    p_predict = subparsers.add_parser("predict", help="Classify text with a saved model.")
    p_predict.add_argument("--model-path", required=True, help="Local path or HF model ID.")
    p_predict.add_argument(
        "--text",
        action="append",
        required=True,
        help="Text to classify (repeatable for multiple texts).",
    )
    p_predict.add_argument("--device", default="auto", help="Device: auto, cuda, mps, or cpu.")
    p_predict.add_argument("--max-length", type=int, default=256, help="Max sequence length.")
    p_predict.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    p_predict.add_argument("--json", action="store_true", help="Output predictions as JSON.")

    return parser


def _safe_print(text: str) -> None:
    """Print plain text without crashing on non-UTF-8 consoles (e.g. Windows cp1252)."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, errors="replace").decode(encoding))


def _handle_presets(as_json: bool) -> int:
    if as_json:
        payload = {name: preset.to_dict() for name, preset in sorted(MODEL_PRESETS.items())}
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    for name in sorted(MODEL_PRESETS):
        p = MODEL_PRESETS[name]
        print(
            f"- {p.name:<16} | {p.model_checkpoint:<24} | backend={p.backend:<7} "
            f"| lr={p.learning_rate:g} | bs={p.batch_size} | {p.description}"
        )
    return 0


def _handle_info(as_json: bool) -> int:
    info = _runtime_info()
    if as_json:
        print(json.dumps(info, indent=2, allow_nan=False))
        return 0
    print(f"{info['package']} v{info['version']} (Python {info['python']})")
    print(f"Detected device: {info['device']}")
    deps = ", ".join(
        f"{name}={'ok' if avail else 'missing'}" for name, avail in info["dependencies"].items()
    )
    print(f"ML dependencies: {deps}")
    print(f"Presets: {', '.join(info['presets'])}")
    return 0


def _handle_train(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    overrides: dict[str, Any] = {
        "precision": args.precision,
        "device": args.device,
        "seed": args.seed,
        "output_dir": args.output_dir,
    }
    optional_fields = (
        "model_checkpoint",
        "dataset_name",
        "backend",
        "epochs",
        "batch_size",
        "eval_batch_size",
        "learning_rate",
        "max_length",
        "gradient_accumulation_steps",
        "max_train_samples",
        "max_eval_samples",
    )
    for field_name in optional_fields:
        val = getattr(args, field_name)
        if val is not None:
            overrides[field_name] = val

    config = preset.to_train_config(**overrides)
    if args.dry_run:
        print(json.dumps(config.to_dict(), indent=2, allow_nan=False))
        return 0

    from fine_tuning_slms.trainer import run_training

    result = run_training(config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _handle_predict(args: argparse.Namespace) -> int:
    from fine_tuning_slms.inference import format_prediction_summary, load_and_predict

    results = load_and_predict(
        model_path=args.model_path,
        texts=args.text,
        device=args.device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2, allow_nan=False))
    else:
        _safe_print(format_prediction_summary(results))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "presets":
            return _handle_presets(args.json)
        if args.command == "info":
            return _handle_info(args.json)
        if args.command == "train":
            return _handle_train(args)
        if args.command == "predict":
            return _handle_predict(args)
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
