"""CPU-runnable PyTorch tests for training loop, grad accumulation, scheduler, and checkpointing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from fine_tuning_slms.config import AG_NEWS_ID2LABEL, TrainConfig
from fine_tuning_slms.trainer import (
    build_linear_schedule_with_warmup,
    build_optimizer_param_groups,
    compute_total_optimizer_steps,
    evaluate_model,
    train_epoch,
    train_pytorch,
)


@dataclass
class _DummyOutput:
    loss: torch.Tensor
    logits: torch.Tensor


class _TinyClassifier(nn.Module):
    """Minimal sequence classifier exposing HF-compatible forward(input_ids, labels)."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16, num_labels: int = 4) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.LayerNorm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_labels)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> _DummyOutput:
        hidden = self.embedding(input_ids).mean(dim=1)
        hidden = self.LayerNorm(hidden)
        logits = self.classifier(hidden)
        loss = (
            self.loss_fn(logits, labels)
            if labels is not None
            else torch.tensor(0.0, device=logits.device)
        )
        return _DummyOutput(loss=loss, logits=logits)


class _SyntheticTextDataset(Dataset[dict[str, torch.Tensor]]):
    """Separable 4-class token dataset so a tiny classifier learns quickly on CPU."""

    def __init__(self, n_samples: int = 20, seq_len: int = 6) -> None:
        self.items: list[dict[str, torch.Tensor]] = []
        for idx in range(n_samples):
            label = idx % 4
            # Class-specific token cluster
            base = label * 6 + 1
            tokens = torch.tensor([base + (j % 5) for j in range(seq_len)], dtype=torch.long)
            self.items.append(
                {
                    "input_ids": tokens,
                    "attention_mask": torch.ones(seq_len, dtype=torch.long),
                    "labels": torch.tensor(label, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def test_optimizer_param_groups_exclude_bias_and_layernorm() -> None:
    model = _TinyClassifier()
    groups = build_optimizer_param_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    # embedding.weight + classifier.weight -> decay; LayerNorm.weight/bias + classifier.bias -> no_decay
    assert len(groups[0]["params"]) == 2
    assert len(groups[1]["params"]) == 3


def test_linear_schedule_with_warmup_never_negative() -> None:
    model = _TinyClassifier()
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = build_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=2, num_training_steps=6
    )

    lrs: list[float] = []
    for _ in range(9):  # Intentionally step past num_training_steps
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()

    assert lrs[0] == pytest.approx(0.0)
    assert lrs[1] == pytest.approx(5e-4)
    assert lrs[2] == pytest.approx(1e-3)
    assert lrs[6] == pytest.approx(0.0)
    assert all(lr >= 0.0 for lr in lrs)


def test_grad_accumulation_flushes_trailing_partial_batch() -> None:
    # 5 batches with grad_accum=2 -> ceil(5/2) = 3 optimizer steps (not 2!).
    assert (
        compute_total_optimizer_steps(num_batches=5, epochs=2, gradient_accumulation_steps=2) == 6
    )

    torch.manual_seed(0)
    dataset = _SyntheticTextDataset(n_samples=10)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)  # 5 batches
    model = _TinyClassifier()
    optimizer = AdamW(model.parameters(), lr=1e-2)
    scheduler = build_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=1, num_training_steps=3
    )

    avg_loss, steps_taken = train_epoch(
        model=model,
        dataloader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
    )
    assert avg_loss > 0.0
    assert steps_taken == 3


def test_skipped_grad_scaler_step_does_not_advance_scheduler() -> None:
    class _OverflowScaler:
        def __init__(self) -> None:
            self._scale = 1024.0

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, optimizer: AdamW) -> None:
            pass

        def get_scale(self) -> float:
            return self._scale

        def step(self, optimizer: AdamW) -> None:
            # Simulate skipped optimizer step due to inf/NaN
            pass

        def update(self) -> None:
            # GradScaler halves scale when an overflow causes a skipped step
            self._scale *= 0.5

    dataset = _SyntheticTextDataset(n_samples=4)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = _TinyClassifier()
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = build_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=10
    )

    _, steps_taken = train_epoch(
        model=model,
        dataloader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        scaler=_OverflowScaler(),
    )
    assert steps_taken == 0
    assert scheduler.last_epoch == 0


def test_train_pytorch_end_to_end_saves_artifacts_and_learns(tmp_path: Path) -> None:
    train_ds = _SyntheticTextDataset(n_samples=24)
    eval_ds = _SyntheticTextDataset(n_samples=12)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=4, shuffle=False)

    model = _TinyClassifier()
    cfg = TrainConfig(
        model_checkpoint="synthetic-tiny",
        backend="pytorch",
        epochs=6,
        batch_size=4,
        eval_batch_size=4,
        learning_rate=5e-2,
        warmup_ratio=0.1,
        gradient_accumulation_steps=2,
        device="cpu",
        precision="fp32",
        output_dir=str(tmp_path / "run"),
        save_epoch_checkpoints=True,
    )

    history, best_report = train_pytorch(
        model=model,
        tokenizer=None,
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
        config=cfg,
        device=torch.device("cpu"),
    )

    assert len(history.train_loss) == 6
    assert len(history.eval_accuracy) == 6
    assert history.best_accuracy >= 0.75
    assert best_report.total_samples == 12
    assert (tmp_path / "run" / "best_model" / "model_state_dict.pt").exists()
    assert (tmp_path / "run" / "checkpoint-epoch-1" / "model_state_dict.pt").exists()

    saved_cfg = json.loads((tmp_path / "run" / "training_config.json").read_text(encoding="utf-8"))
    saved_hist = json.loads(
        (tmp_path / "run" / "training_history.json").read_text(encoding="utf-8")
    )
    assert saved_cfg["model_checkpoint"] == "synthetic-tiny"
    assert len(saved_hist["train_loss"]) == 6

    eval_metrics, _ = evaluate_model(
        model=model,
        dataloader=eval_loader,
        device=torch.device("cpu"),
        id2label=AG_NEWS_ID2LABEL,
    )
    assert eval_metrics.accuracy >= 0.75


def test_optimizer_param_groups_exclude_1d_norms() -> None:
    class _NormModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)
            self.rms_norm_weight = nn.Parameter(torch.ones(4))

    model = _NormModel()
    groups = build_optimizer_param_groups(model, weight_decay=0.1)
    assert len(groups) == 2
    assert len(groups[0]["params"]) == 1
    assert len(groups[1]["params"]) == 1
    assert groups[1]["params"][0] is model.rms_norm_weight


def test_train_epoch_streams_unsized_generator_and_validates_args() -> None:
    dataset = _SyntheticTextDataset(n_samples=10)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = _TinyClassifier()
    optimizer = AdamW(model.parameters(), lr=1e-2)

    def _gen() -> object:
        yield from loader

    avg_loss, steps_taken = train_epoch(
        model=model,
        dataloader=_gen(),  # type: ignore[arg-type]
        optimizer=optimizer,
        scheduler=None,
        device=torch.device("cpu"),
        gradient_accumulation_steps=2,
    )
    assert avg_loss > 0.0
    assert steps_taken == 3

    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        train_epoch(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=None,
            device=torch.device("cpu"),
            gradient_accumulation_steps=0,
        )


def test_evaluate_model_handles_1d_logits_and_0d_label() -> None:
    class _SqueezedModel(nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            labels: torch.Tensor,
        ) -> _DummyOutput:
            logits = torch.tensor([0.0, 5.0, 0.0, 0.0])
            loss = torch.tensor(0.25)
            return _DummyOutput(loss=loss, logits=logits)

    batch = {
        "input_ids": torch.tensor([[1, 2]]),
        "labels": torch.tensor(1),
    }
    metrics, report = evaluate_model(
        model=_SqueezedModel(),
        dataloader=[batch],
        device=torch.device("cpu"),
        id2label=AG_NEWS_ID2LABEL,
    )
    assert metrics.loss == pytest.approx(0.25)
    assert metrics.accuracy == pytest.approx(1.0)
    assert report.total_samples == 1
