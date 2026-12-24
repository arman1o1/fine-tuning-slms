"""Device selection, reproducibility seeding, and dataset/DataLoader helpers."""

from __future__ import annotations

import random
from typing import Any, Literal

from fine_tuning_slms.config import PrecisionType, TrainConfig

LiteralPrecision = Literal["fp32", "fp16", "bf16"]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy (if installed), and PyTorch (if installed) RNGs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def select_device(requested: str = "auto") -> Any:
    """Resolve a PyTorch device from 'auto', 'cuda', 'mps', or 'cpu'."""
    import torch

    normalized = requested.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(normalized)


def resolve_precision(precision: PrecisionType, device_type: str) -> LiteralPrecision:
    """Resolve effective mixed-precision mode based on hardware capabilities."""
    if precision == "fp32":
        return "fp32"
    if device_type != "cuda":
        # Safe fallback: fp16/bf16 AMP autocast + GradScaler are CUDA-focused here.
        return "fp32"

    if precision == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                try:
                    bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)
                except TypeError:
                    bf16_ok = torch.cuda.is_bf16_supported()
                if bf16_ok:
                    return "bf16"
        except Exception:
            pass
        return "fp16"

    return precision


def prepare_tokenized_dataset(
    config: TrainConfig,
    tokenizer: Any,
    dataset: Any | None = None,
) -> Any:
    """Load (if needed), optionally subsample, and tokenize a classification dataset."""
    if dataset is None:
        from datasets import load_dataset

        dataset = load_dataset(config.dataset_name)

    splits: dict[str, Any] = dict(dataset.items())

    if config.max_train_samples is not None and "train" in splits:
        train_split = splits["train"]
        if config.shuffle_subset:
            train_split = train_split.shuffle(seed=config.seed)
        limit = min(config.max_train_samples, len(train_split))
        splits["train"] = train_split.select(range(limit))

    if config.max_eval_samples is not None and "test" in splits:
        eval_split = splits["test"]
        if config.shuffle_subset:
            eval_split = eval_split.shuffle(seed=config.seed)
        limit = min(config.max_eval_samples, len(eval_split))
        splits["test"] = eval_split.select(range(limit))

    padding_arg: bool | str = False if config.dynamic_padding else "max_length"

    def _tokenize(examples: dict[str, Any]) -> Any:
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.max_length,
            padding=padding_arg,
        )

    model_cols = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    tokenized: dict[str, Any] = {}
    for split_name, split_ds in splits.items():
        remove_cols = ["text"] if "text" in split_ds.column_names else []
        mapped = split_ds.map(_tokenize, batched=True, remove_columns=remove_cols)
        if "label" in mapped.column_names:
            mapped = mapped.rename_column("label", "labels")
        if not config.dynamic_padding and hasattr(mapped, "set_format"):
            cols = [col for col in mapped.column_names if col in model_cols]
            mapped.set_format(type="torch", columns=cols)
        tokenized[split_name] = mapped
    return type(dataset)(tokenized) if isinstance(dataset, dict) else tokenized


def build_dataloaders(
    tokenized_dataset: Any,
    tokenizer: Any,
    config: TrainConfig,
    device_type: str = "cpu",
) -> tuple[Any, Any]:
    """Create training and evaluation PyTorch DataLoaders with dynamic padding."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    collator = DataCollatorWithPadding(tokenizer=tokenizer) if config.dynamic_padding else None
    pin_memory = device_type == "cuda"
    generator = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        tokenized_dataset["train"],
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
        num_workers=0,
        pin_memory=pin_memory,
    )
    eval_loader = DataLoader(
        tokenized_dataset["test"],
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, eval_loader
