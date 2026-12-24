# Fine-Tuning SLMs

[![CI](https://github.com/arman1o1/fine-tuning-slms/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/fine-tuning-slms/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A typed Python package, `ft-slm` CLI, and companion notebook suite for fine-tuning Small Language Models (**BERT** and **RoBERTa**) on multiclass text classification (`fancyzhx/ag_news` and custom datasets) using either a **native PyTorch training loop** or the **Hugging Face `Trainer` API**.

## Features

- **Two training backends**:
  - **Native PyTorch (`backend="pytorch"`)**: Explicit training/eval loops with PyTorch 2.x `torch.amp.autocast` / `torch.amp.GradScaler`, unbiased gradient accumulation (including trailing partial windows), overflow-safe LR stepping, clamped linear warmup + decay, gradient clipping, and AdamW no-decay parameter grouping.
  - **Hugging Face Trainer (`backend="trainer"`)**: Signature-aware `Trainer` / `TrainingArguments` configuration compatible with Transformers v4 (`tokenizer`, `evaluation_strategy`, `warmup_ratio`, `use_cpu`) and v4.46+/v5 (`processing_class`, `eval_strategy`, float `warmup_steps`).
- **Zero-network deterministic metrics**: Built-in accuracy, macro/weighted F1, per-class precision/recall/F1, confusion matrix, and plain-text classification report with no `evaluate` or `torchmetrics` downloads required.
- **Lazy ML imports**: `ft-slm --help`, `ft-slm presets`, `ft-slm info`, and `--dry-run` run cleanly without requiring `torch` or `transformers` to be installed.
- **Built-in presets**: Ready-to-run configs matching all three companion notebooks (`bert-pytorch`, `roberta-pytorch`, `roberta-trainer`).

## Built-In Presets

| Preset | Checkpoint | Backend | LR | Batch Size | Description |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `bert-pytorch` | `bert-base-cased` | `pytorch` | `5e-5` | `8` | BERT-base-cased on AG News with native PyTorch loop |
| `roberta-pytorch` | `FacebookAI/roberta-base` | `pytorch` | `2e-5` | `16` | RoBERTa-base on AG News with native PyTorch loop, AMP, and grad clipping |
| `roberta-trainer` | `FacebookAI/roberta-base` | `trainer` | `2e-5` | `16` | RoBERTa-base on AG News with Hugging Face `Trainer` API |

## Installation

```bash
# Core package (config, metrics, CLI metadata & dry-run)
pip install -e .

# Full ML stack (PyTorch, Transformers, Datasets, Accelerate, tqdm)
pip install -e ".[ml]"

# Development & testing tools (pytest, ruff, mypy)
pip install -e ".[dev]"
```

Using `uv`:

```bash
uv venv
uv pip install -e ".[ml,dev]"
```

## CLI Quickstart (`ft-slm`)

Inspect presets and local environment:

```bash
ft-slm presets
ft-slm info
```

Preview a resolved training configuration without downloading weights or data:

```bash
ft-slm train --preset roberta-pytorch --epochs 3 --max-train-samples 5000 --dry-run
```

Run fine-tuning on AG News:

```bash
# Native PyTorch loop (RoBERTa-base)
ft-slm train --preset roberta-pytorch --output-dir ./outputs/roberta_ag_news

# Native PyTorch loop (BERT-base-cased on a quick subset)
ft-slm train --preset bert-pytorch --max-train-samples 5000 --max-eval-samples 1000

# Hugging Face Trainer API
ft-slm train --preset roberta-trainer --output-dir ./outputs/roberta_trainer
```

Classify headlines with a saved checkpoint:

```bash
ft-slm predict \
  --model-path ./outputs/roberta_ag_news/best_model \
  --text "NASA telescope discovers water vapor on distant exoplanet." \
  --text "Federal Reserve signals potential interest rate cuts."
```

## Python API

```python
from fine_tuning_slms import (
    AG_NEWS_ID2LABEL,
    compute_classification_metrics,
    format_classification_report,
    get_preset,
)

# Build a validated TrainConfig from a preset
config = get_preset("roberta-pytorch").to_train_config(
    epochs=3,
    max_train_samples=5000,
    output_dir="./outputs/roberta_ag_news",
)

# Evaluate predictions with zero external metric downloads
report = compute_classification_metrics(
    labels=[0, 1, 2, 3],
    predictions=[0, 1, 2, 3],
    id2label=AG_NEWS_ID2LABEL,
)
print(format_classification_report(report))
```

## Companion Notebooks

The original step-by-step educational notebooks are preserved under [`notebooks/`](notebooks/):

- [`notebooks/Fine-Tuning-BERT-on-AG-News-PyTorch.ipynb`](notebooks/Fine-Tuning-BERT-on-AG-News-PyTorch.ipynb) – Custom PyTorch loop with `bert-base-cased`
- [`notebooks/Fine-tuning-RoBERTa-PyTorch.ipynb`](notebooks/Fine-tuning-RoBERTa-PyTorch.ipynb) – Pure PyTorch loop with `FacebookAI/roberta-base`, AMP, and gradient clipping
- [`notebooks/Fine-tuning-RoBERTa-on-AG-News.ipynb`](notebooks/Fine-tuning-RoBERTa-on-AG-News.ipynb) – Full-dataset fine-tuning with Hugging Face `Trainer`

## Development & Verification

```bash
ruff check src tests
ruff format --check src tests
mypy src/fine_tuning_slms
pytest -v
```

## License

MIT License – see [LICENSE](LICENSE).
