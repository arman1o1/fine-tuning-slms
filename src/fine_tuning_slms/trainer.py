"""Native PyTorch and Hugging Face Trainer backends for SLM fine-tuning."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sized
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from fine_tuning_slms.config import EvalMetrics, TrainConfig, TrainHistory
from fine_tuning_slms.data import (
    build_dataloaders,
    prepare_tokenized_dataset,
    resolve_precision,
    seed_everything,
    select_device,
)
from fine_tuning_slms.metrics import ClassificationReport, compute_classification_metrics

NO_DECAY_PATTERNS: tuple[str, ...] = (
    "bias",
    "LayerNorm.weight",
    "LayerNorm.bias",
    "layer_norm.weight",
    "layer_norm.bias",
)


def compute_total_optimizer_steps(
    num_batches: int,
    epochs: int,
    gradient_accumulation_steps: int = 1,
) -> int:
    """Compute exact optimizer steps accounting for gradient accumulation and trailing batches."""
    if num_batches < 1:
        raise ValueError("num_batches must be >= 1.")
    if epochs < 1:
        raise ValueError("epochs must be >= 1.")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    steps_per_epoch = math.ceil(num_batches / gradient_accumulation_steps)
    return steps_per_epoch * epochs


def build_optimizer_param_groups(
    model: Any,
    weight_decay: float,
    no_decay_patterns: tuple[str, ...] = NO_DECAY_PATTERNS,
) -> list[dict[str, Any]]:
    """Split trainable parameters into weight-decayed and no-decay groups."""
    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(pattern in name for pattern in no_decay_patterns):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def build_linear_schedule_with_warmup(
    optimizer: Any,
    num_warmup_steps: int,
    num_training_steps: int,
) -> Any:
    """Create a clamped linear warmup + linear decay LambdaLR scheduler."""
    from torch.optim.lr_scheduler import LambdaLR

    if num_training_steps < 1:
        raise ValueError("num_training_steps must be >= 1.")
    if num_warmup_steps < 0:
        raise ValueError("num_warmup_steps must be >= 0.")

    def _lr_lambda(current_step: int) -> float:
        if num_warmup_steps > 0 and current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        remaining = float(max(0, num_training_steps - current_step))
        decay_steps = float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, remaining / decay_steps)

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _autocast_context(device_type: str, effective_precision: str) -> Any:
    import torch

    if device_type == "cuda" and effective_precision == "fp16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if device_type == "cuda" and effective_precision == "bf16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _step_window(
    model: Any,
    window: list[Mapping[str, Any]],
    optimizer: Any,
    scheduler: Any | None,
    device: Any,
    device_type: str,
    *,
    max_grad_norm: float,
    effective_precision: str,
    scaler: Any | None,
    non_blocking: bool,
) -> tuple[Any, bool]:
    import torch

    window_size = len(window)
    window_loss: Any = None
    for raw_batch in window:
        batch = {k: v.to(device, non_blocking=non_blocking) for k, v in raw_batch.items()}
        with _autocast_context(device_type, effective_precision):
            outputs = model(**batch)
            loss = outputs.loss
            scaled_loss = loss / float(window_size)

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        detached = loss.detach().float()
        window_loss = detached if window_loss is None else window_loss + detached

    step_succeeded = True
    if scaler is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        step_succeeded = float(scaler.get_scale()) >= scale_before
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    if scheduler is not None and step_succeeded:
        scheduler.step()

    optimizer.zero_grad(set_to_none=True)
    return window_loss, step_succeeded


def train_epoch(
    model: Any,
    dataloader: Iterable[Mapping[str, Any]],
    optimizer: Any,
    scheduler: Any | None,
    device: Any,
    *,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
    effective_precision: str = "fp32",
    scaler: Any | None = None,
) -> tuple[float, int]:
    """Run one native PyTorch training epoch with safe grad accumulation and AMP.

    Returns ``(average_loss, optimizer_steps_taken)``.
    """
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and > 0.")

    if isinstance(dataloader, Sized) and len(dataloader) == 0:
        raise ValueError("Training dataloader yielded 0 batches.")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    device_type = getattr(device, "type", str(device))
    non_blocking = device_type == "cuda"

    total_loss: Any = None
    num_batches = 0
    optimizer_steps = 0
    window: list[Mapping[str, Any]] = []

    for raw_batch in dataloader:
        window.append(raw_batch)
        if len(window) == gradient_accumulation_steps:
            # Buffer at most one accumulation window so trailing partial windows are exact
            # without materializing the entire epoch in host memory.
            window_loss, step_succeeded = _step_window(
                model,
                window,
                optimizer,
                scheduler,
                device,
                device_type,
                max_grad_norm=max_grad_norm,
                effective_precision=effective_precision,
                scaler=scaler,
                non_blocking=non_blocking,
            )
            total_loss = window_loss if total_loss is None else total_loss + window_loss
            num_batches += len(window)
            if step_succeeded:
                optimizer_steps += 1
            window.clear()

    if window:
        window_loss, step_succeeded = _step_window(
            model,
            window,
            optimizer,
            scheduler,
            device,
            device_type,
            max_grad_norm=max_grad_norm,
            effective_precision=effective_precision,
            scaler=scaler,
            non_blocking=non_blocking,
        )
        total_loss = window_loss if total_loss is None else total_loss + window_loss
        num_batches += len(window)
        if step_succeeded:
            optimizer_steps += 1

    if num_batches == 0:
        raise ValueError("Training dataloader yielded 0 batches.")

    return float(total_loss.item()) / float(num_batches), optimizer_steps


def evaluate_model(
    model: Any,
    dataloader: Iterable[Mapping[str, Any]],
    device: Any,
    id2label: Mapping[int, str],
    *,
    effective_precision: str = "fp32",
) -> tuple[EvalMetrics, ClassificationReport]:
    """Evaluate a sequence classifier and return structured metrics and full report."""
    import torch

    model.eval()
    device_type = getattr(device, "type", str(device))
    non_blocking = device_type == "cuda"

    total_loss: Any = None
    num_batches = 0
    all_labels: list[int] = []
    all_preds: list[int] = []

    with torch.no_grad():
        for raw_batch in dataloader:
            batch = {k: v.to(device, non_blocking=non_blocking) for k, v in raw_batch.items()}
            with _autocast_context(device_type, effective_precision):
                outputs = model(**batch)

            detached = outputs.loss.detach().float()
            total_loss = detached if total_loss is None else total_loss + detached
            num_batches += 1

            logits = outputs.logits
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            preds = torch.argmax(logits, dim=-1).reshape(-1).detach().cpu().tolist()
            labels = batch["labels"].reshape(-1).detach().cpu().tolist()
            all_preds.extend(int(p) for p in preds)
            all_labels.extend(int(lbl) for lbl in labels)

    if num_batches == 0:
        raise ValueError("Evaluation dataloader yielded 0 batches.")

    report = compute_classification_metrics(
        labels=all_labels,
        predictions=all_preds,
        id2label=id2label,
        num_classes=len(id2label),
    )
    metrics = EvalMetrics(
        loss=float(total_loss.item()) / float(num_batches),
        accuracy=report.accuracy,
        weighted_f1=report.weighted_f1,
        macro_f1=report.macro_f1,
        num_samples=report.total_samples,
    )
    return metrics, report


def _save_checkpoint(model: Any, tokenizer: Any | None, target_dir: Path) -> None:
    import torch

    target_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(str(target_dir))
    else:
        torch.save(model.state_dict(), target_dir / "model_state_dict.pt")
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(target_dir))


def train_pytorch(
    model: Any,
    tokenizer: Any | None,
    train_dataloader: Any,
    eval_dataloader: Any,
    config: TrainConfig,
    device: Any | None = None,
) -> tuple[TrainHistory, ClassificationReport]:
    """Run full multi-epoch native PyTorch training with best-checkpoint saving."""
    import torch
    from torch.optim import AdamW

    seed_everything(config.seed)
    resolved_device = select_device(config.device) if device is None else device
    device_type = getattr(resolved_device, "type", str(resolved_device))
    effective_precision = resolve_precision(config.precision, device_type)

    model.to(resolved_device)

    param_groups = build_optimizer_param_groups(model, weight_decay=config.weight_decay)
    optimizer = AdamW(param_groups, lr=config.learning_rate, eps=1e-8)

    total_steps = compute_total_optimizer_steps(
        num_batches=len(train_dataloader),
        epochs=config.epochs,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
    )
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = build_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = (
        torch.amp.GradScaler("cuda")
        if device_type == "cuda" and effective_precision == "fp16"
        else None
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history = TrainHistory()
    best_report: ClassificationReport | None = None

    for epoch in range(config.epochs):
        train_loss, _ = train_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=resolved_device,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            max_grad_norm=config.max_grad_norm,
            effective_precision=effective_precision,
            scaler=scaler,
        )
        eval_metrics, eval_report = evaluate_model(
            model=model,
            dataloader=eval_dataloader,
            device=resolved_device,
            id2label=config.id2label,
            effective_precision=effective_precision,
        )

        history.train_loss.append(train_loss)
        history.eval_loss.append(eval_metrics.loss)
        history.eval_accuracy.append(eval_metrics.accuracy)
        history.eval_weighted_f1.append(eval_metrics.weighted_f1)
        history.eval_macro_f1.append(eval_metrics.macro_f1)

        if epoch == 0 or eval_metrics.accuracy > history.best_accuracy:
            history.best_accuracy = eval_metrics.accuracy
            history.best_epoch = epoch + 1
            best_report = eval_report
            _save_checkpoint(model, tokenizer, output_dir / "best_model")

        if config.save_epoch_checkpoints:
            _save_checkpoint(model, tokenizer, output_dir / f"checkpoint-epoch-{epoch + 1}")

    (output_dir / "training_config.json").write_text(
        json.dumps(config.to_dict(), indent=2, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history.to_dict(), indent=2, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )

    assert best_report is not None
    return history, best_report


def build_training_arguments_kwargs(
    config: TrainConfig,
    device_type: str = "cpu",
    training_args_cls: Any | None = None,
) -> dict[str, Any]:
    """Construct Transformers v4/v5-compatible TrainingArguments kwargs."""
    if training_args_cls is None:
        from transformers import TrainingArguments

        training_args_cls = TrainingArguments

    params = inspect.signature(training_args_cls.__init__).parameters
    effective_precision = resolve_precision(config.precision, device_type)

    kwargs: dict[str, Any] = {
        "output_dir": config.output_dir,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.epochs,
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": config.eval_batch_size,
        "weight_decay": config.weight_decay,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
        "logging_steps": config.log_steps,
        "fp16": effective_precision == "fp16",
        "bf16": effective_precision == "bf16",
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "max_grad_norm": config.max_grad_norm,
        "seed": config.seed,
        "report_to": "none",
    }

    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = config.warmup_ratio
    elif "warmup_steps" in params:
        # Transformers v5 removed warmup_ratio; float warmup_steps in [0, 1) expresses a ratio.
        kwargs["warmup_steps"] = config.warmup_ratio

    if device_type == "cpu":
        if "use_cpu" in params:
            kwargs["use_cpu"] = True
        elif "no_cuda" in params:
            kwargs["no_cuda"] = True

    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "epoch"

    return {k: v for k, v in kwargs.items() if k in params}


def build_trainer_kwargs(
    *,
    model: Any,
    training_args: Any,
    train_dataset: Any,
    eval_dataset: Any,
    tokenizer: Any,
    data_collator: Any,
    compute_metrics: Callable[[Any], dict[str, float]],
    trainer_cls: Any | None = None,
) -> dict[str, Any]:
    """Construct Transformers v4/v5-compatible Trainer kwargs (processing_class vs tokenizer)."""
    if trainer_cls is None:
        from transformers import Trainer

        trainer_cls = Trainer

    params = inspect.signature(trainer_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    if "processing_class" in params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer
    return kwargs


def train_hf_trainer(
    model: Any,
    tokenizer: Any,
    tokenized_dataset: Any,
    config: TrainConfig,
    device: Any | None = None,
) -> dict[str, float]:
    """Fine-tune using Hugging Face Trainer with v4/v5-safe kwargs and zero-network metrics."""
    import numpy as np
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

    seed_everything(config.seed)
    resolved_device = select_device(config.device) if device is None else device
    device_type = getattr(resolved_device, "type", str(resolved_device))

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = np.argmax(logits, axis=-1).tolist()
        label_list = [int(x) for x in labels.tolist()]
        report = compute_classification_metrics(
            labels=label_list,
            predictions=[int(x) for x in preds],
            id2label=config.id2label,
            num_classes=config.num_labels,
        )
        return {
            "accuracy": report.accuracy,
            "weighted_f1": report.weighted_f1,
            "macro_f1": report.macro_f1,
        }

    args_kwargs = build_training_arguments_kwargs(
        config,
        device_type=device_type,
        training_args_cls=TrainingArguments,
    )
    training_args = TrainingArguments(**args_kwargs)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer_kwargs = build_trainer_kwargs(
        model=model,
        training_args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=_compute_metrics,
        trainer_cls=Trainer,
    )
    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    eval_results: dict[str, float] = {k: float(v) for k, v in trainer.evaluate().items()}

    final_dir = Path(config.output_dir) / "best_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    (Path(config.output_dir) / "training_config.json").write_text(
        json.dumps(config.to_dict(), indent=2, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )
    return eval_results


def run_training(config: TrainConfig) -> dict[str, Any]:
    """End-to-end training entry point loading HF model, tokenizer, and dataset."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_everything(config.seed)
    device = select_device(config.device)
    device_type = getattr(device, "type", str(device))

    tokenizer = AutoTokenizer.from_pretrained(config.model_checkpoint)
    tokenized_dataset = prepare_tokenized_dataset(config, tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_checkpoint,
        num_labels=config.num_labels,
        id2label=config.id2label,
        label2id=config.label2id,
    )

    if config.backend == "trainer":
        eval_results = train_hf_trainer(
            model=model,
            tokenizer=tokenizer,
            tokenized_dataset=tokenized_dataset,
            config=config,
            device=device,
        )
        return {
            "backend": "trainer",
            "output_dir": config.output_dir,
            "eval_results": eval_results,
        }

    train_loader, eval_loader = build_dataloaders(
        tokenized_dataset,
        tokenizer=tokenizer,
        config=config,
        device_type=device_type,
    )
    history, best_report = train_pytorch(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
        config=config,
        device=device,
    )
    return {
        "backend": "pytorch",
        "output_dir": config.output_dir,
        "history": history.to_dict(),
        "best_report": best_report.to_dict(),
    }
