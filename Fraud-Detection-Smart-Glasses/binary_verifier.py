"""
Binary YES/NO verifier on frozen ArcFace embeddings.

Class 0 = NO (not this identity)
Class 1 = YES (is this identity)

Used as two separate models (Ahmed verifier, Suspect2 verifier) for open-set
decisions in live_verifier_match.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

DEFAULT_EMBED_DIM = 512
YES_CLASS_INDEX = 1


class BinaryVerifier(nn.Module):
    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        hidden1: int = 256,
        hidden2: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save_binary_verifier(
    model: BinaryVerifier,
    path: Path | str,
    *,
    verifier_name: str,
    accept_threshold: float,
    extra_meta: Dict[str, Any] | None = None,
) -> None:
    payload: Dict[str, Any] = {
        "model_state": model.state_dict(),
        "verifier_name": verifier_name,
        "embed_dim": int(model.embed_dim),
        "accept_threshold": float(accept_threshold),
        "yes_class_index": YES_CLASS_INDEX,
    }
    if extra_meta:
        payload["meta"] = dict(extra_meta)
    torch.save(payload, str(path))


def load_binary_verifier(
    path: Path | str, device: str = "cpu"
) -> Tuple[BinaryVerifier, float, Dict[str, Any]]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    model = BinaryVerifier(embed_dim=int(ckpt.get("embed_dim", DEFAULT_EMBED_DIM)))
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    threshold = float(ckpt.get("accept_threshold", 0.90))
    meta = {
        "verifier_name": ckpt.get("verifier_name", ""),
        "meta": ckpt.get("meta", {}),
    }
    return model, threshold, meta


@torch.no_grad()
def predict_yes_probability(
    model: BinaryVerifier,
    embedding: np.ndarray,
    device: str = "cpu",
) -> float:
    """Return P(YES) for a single 512-D embedding."""
    if embedding.ndim == 1:
        x = torch.from_numpy(embedding.astype(np.float32)).unsqueeze(0).to(device)
    else:
        x = torch.from_numpy(embedding.astype(np.float32)).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    row = probs[0] if embedding.ndim == 1 else probs
    return float(row[..., YES_CLASS_INDEX])


@torch.no_grad()
def predict_yes_probabilities_batch(
    model: BinaryVerifier,
    embeddings: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    if len(embeddings) == 0:
        return np.zeros(0, dtype=np.float32)
    x = torch.from_numpy(embeddings.astype(np.float32)).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
    return probs[:, YES_CLASS_INDEX]


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    positive_label: int = 1,
) -> Dict[str, Any]:
    """
    y_true / y_pred in {0, 1}. Positive = YES (enrolled identity).
    Dangerous false positive: true=0 predicted=1.
    """
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = len(y_true)
    acc = (tp + tn) / max(n, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "true_negatives": tn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def print_metrics_report(title: str, metrics: Dict[str, Any], threshold: float) -> None:
    print(f"\n=== {title} (threshold={threshold:.2f}) ===")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Precision:         {metrics['precision']:.4f}")
    print(f"Recall:            {metrics['recall']:.4f}")
    print(f"False positive rate: {metrics['false_positive_rate']:.4f}")
    print(f"False positives:   {metrics['false_positives']}")
    print(f"False negatives:   {metrics['false_negatives']}")
    cm = metrics["confusion_matrix"]
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(f"  {cm[0]}")
    print(f"  {cm[1]}")


def tune_accept_threshold(
    yes_probs: np.ndarray,
    y_true: np.ndarray,
    thresholds: List[float],
    *,
    min_recall: float = 0.85,
) -> Tuple[float, Dict[str, Any]]:
    """
    Pick threshold with lowest false positive rate on validation negatives,
    subject to recall on positives >= min_recall. Prefer Unknown over wrong ID.
    """
    best_thr = thresholds[0]
    best_metrics: Dict[str, Any] | None = None
    best_fpr = float("inf")

    for thr in thresholds:
        y_pred = (yes_probs >= thr).astype(np.int64)
        m = binary_metrics(y_true, y_pred)
        if m["recall"] < min_recall:
            continue
        if m["false_positive_rate"] < best_fpr or (
            m["false_positive_rate"] == best_fpr
            and best_metrics is not None
            and m["recall"] > best_metrics["recall"]
        ):
            best_fpr = m["false_positive_rate"]
            best_thr = thr
            best_metrics = m

    if best_metrics is None:
        # Relax recall constraint: pick lowest FPR overall
        for thr in thresholds:
            y_pred = (yes_probs >= thr).astype(np.int64)
            m = binary_metrics(y_true, y_pred)
            if m["false_positive_rate"] < best_fpr:
                best_fpr = m["false_positive_rate"]
                best_thr = thr
                best_metrics = m

    assert best_metrics is not None
    return best_thr, best_metrics
