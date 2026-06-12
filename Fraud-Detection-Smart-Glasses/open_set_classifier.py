"""
Small MLP that classifies a 512-D ArcFace embedding into one of N identities
(currently Ahmed / Suspect2 / Unknown).

The model is intentionally tiny (~165k params) so it adds < 1 ms per face at
inference time on either CPU or GPU. It is trained on top of the frozen
ArcFace embedding space (see train_open_set_classifier.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

DEFAULT_EMBED_DIM = 512


class OpenSetClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        hidden1: int = 256,
        hidden2: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save_classifier(
    model: OpenSetClassifier,
    label_names: List[str],
    path: Path | str,
    extra_meta: dict | None = None,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "label_names": list(label_names),
        "embed_dim": int(model.embed_dim),
        "num_classes": int(model.num_classes),
    }
    if extra_meta:
        payload["meta"] = dict(extra_meta)
    torch.save(payload, str(path))


def load_classifier(
    path: Path | str, device: str = "cpu"
) -> Tuple[OpenSetClassifier, List[str]]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    label_names = list(ckpt["label_names"])
    model = OpenSetClassifier(
        embed_dim=int(ckpt.get("embed_dim", DEFAULT_EMBED_DIM)),
        num_classes=int(ckpt.get("num_classes", len(label_names))),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    return model, label_names


@torch.no_grad()
def predict_proba(
    model: OpenSetClassifier,
    embedding: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Single embedding -> softmax probs (1-D array of length num_classes)."""
    if embedding.ndim == 1:
        x = torch.from_numpy(embedding.astype(np.float32)).unsqueeze(0).to(device)
    else:
        x = torch.from_numpy(embedding.astype(np.float32)).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs[0] if embedding.ndim == 1 else probs
