"""Batched sequence-classification inference utilities."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from fine_tuning_slms.config import AG_NEWS_ID2LABEL, PredictionResult
from fine_tuning_slms.data import select_device


def predict_texts(
    texts: Sequence[str],
    model: Any,
    tokenizer: Any,
    *,
    id2label: Mapping[int, str] | None = None,
    device: Any | None = None,
    max_length: int = 256,
    batch_size: int = 32,
) -> list[PredictionResult]:
    """Run batched inference and return structured per-text probabilities."""
    import torch

    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a sequence of strings, not a single str or bytes.")
    if not texts:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if max_length < 1:
        raise ValueError("max_length must be >= 1.")

    resolved_device = select_device("auto") if device is None else device
    label_map = _resolve_label_map(model, id2label)

    model.to(resolved_device)
    model.eval()

    results: list[PredictionResult] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            encoded = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            inputs = {k: v.to(resolved_device) for k, v in encoded.items()}
            outputs = model(**inputs)
            logits = outputs.logits.float()
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            probs_batch = torch.softmax(logits, dim=-1).detach().cpu().tolist()

            for text, probs in zip(chunk, probs_batch, strict=True):
                if not all(math.isfinite(float(prob)) for prob in probs):
                    raise ValueError("Model produced non-finite probabilities.")
                best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
                best_prob = float(probs[best_idx])
                prob_dict = {
                    label_map.get(idx, str(idx)): float(prob) for idx, prob in enumerate(probs)
                }
                results.append(
                    PredictionResult(
                        text=text,
                        label_id=best_idx,
                        label=label_map.get(best_idx, str(best_idx)),
                        confidence=best_prob,
                        probabilities=prob_dict,
                    )
                )
    return results


def _resolve_label_map(
    model: Any,
    id2label: Mapping[int, str] | None,
) -> dict[int, str]:
    if id2label is not None:
        return {int(k): str(v) for k, v in id2label.items()}
    model_cfg = getattr(model, "config", None)
    cfg_map = getattr(model_cfg, "id2label", None)
    if isinstance(cfg_map, Mapping) and cfg_map:
        return {int(k): str(v) for k, v in cfg_map.items()}
    return dict(AG_NEWS_ID2LABEL)


def load_and_predict(
    model_path: str,
    texts: Sequence[str],
    *,
    device: str = "auto",
    max_length: int = 256,
    batch_size: int = 32,
) -> list[PredictionResult]:
    """Load a saved Hugging Face checkpoint from disk or Hub and classify texts."""
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a sequence of strings, not a single str or bytes.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if max_length < 1:
        raise ValueError("max_length must be >= 1.")
    if not texts:
        return []

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    resolved_device = select_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return predict_texts(
        texts=texts,
        model=model,
        tokenizer=tokenizer,
        device=resolved_device,
        max_length=max_length,
        batch_size=batch_size,
    )


def format_prediction_summary(results: Sequence[PredictionResult]) -> str:
    """Format predictions as a clean plain-text table for terminal output."""
    if not results:
        return "No predictions."
    lines: list[str] = []
    for idx, res in enumerate(results, start=1):
        preview = res.text if len(res.text) <= 72 else f"{res.text[:69]}..."
        lines.append(f"{idx}. [{res.label} | {res.confidence:.2%}] {preview}")
    return "\n".join(lines)
