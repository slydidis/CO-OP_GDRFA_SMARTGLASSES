"""
Train three binary verifiers on frozen ArcFace embeddings:

  Ahmed verifier:    YES = Ahmed,  NO = Suspect2 + Suspect3 + stranger gallery
  Suspect2 verifier: YES = Suspect2, NO = Ahmed + Suspect3 + stranger gallery
  Suspect3 verifier: YES = Suspect3, NO = Ahmed + Suspect2 + stranger gallery

Strangers: violator_gallery/lfw-deepfunneled (all images, identity-disjoint val split).
Train sets are balanced (equal YES/NO; NO drawn evenly from each other class + strangers).

Live uses verifier_state_machine conflict rules (not winner-takes-all when 2+ scores are high).

Checkpoints: ahmed_verifier.pt, suspect2_verifier.pt, suspect3_verifier.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from binary_verifier import (
    BinaryVerifier,
    binary_metrics,
    predict_yes_probabilities_batch,
    print_metrics_report,
    save_binary_verifier,
    tune_accept_threshold,
)
from face_gallery_match_core import build_face_analyzer, resolve_gallery_dir
from verifier_data import (
    build_balanced_train_set,
    load_or_cache_gallery_embs,
    load_or_cache_lfw_embs,
    random_split_embeddings,
    resolve_path,
    sample_rows,
    split_lfw_embeddings_by_identity,
)


THRESHOLD_CANDIDATES = [0.90, 0.92, 0.95, 0.97]


def train_one_verifier(
    *,
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_path: Path,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    min_recall_for_thr: float,
    min_recall_for_checkpoint: float,
) -> None:
    print(f"\n{'=' * 60}\nTraining {name} verifier\n{'=' * 60}")
    print(
        f"Train: {len(X_train)} (pos={int((y_train == 1).sum())}, "
        f"neg={int((y_train == 0).sum())})"
    )
    print(
        f"Val:   {len(X_val)} (pos={int((y_val == 1).sum())}, "
        f"neg={int((y_val == 0).sum())})"
    )

    model = BinaryVerifier().to(device)
    Xt = torch.from_numpy(X_train).to(device)
    yt = torch.from_numpy(y_train).to(device)
    Xv = torch.from_numpy(X_val).to(device)
    yv = torch.from_numpy(y_val).to(device)

    n0 = max(int((y_train == 0).sum()), 1)
    n1 = max(int((y_train == 1).sum()), 1)
    w0 = (n0 + n1) / (2.0 * n0)
    w1 = (n0 + n1) / (2.0 * n1)
    class_weight = torch.tensor([w0, w1], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_fp_rate = float("inf")
    best_recall_at_save = -1.0
    best_state: Dict[str, Any] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        losses: List[float] = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(Xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_probs = predict_yes_probabilities_batch(model, X_val, device=device)
        val_pred = (val_probs >= 0.5).astype(np.int64)
        m = binary_metrics(y_val, val_pred)
        if m["recall"] >= min_recall_for_checkpoint and (
            m["false_positive_rate"] < best_fp_rate
            or (
                m["false_positive_rate"] == best_fp_rate
                and m["recall"] > best_recall_at_save
            )
        ):
            best_fp_rate = m["false_positive_rate"]
            best_recall_at_save = m["recall"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:3d} loss={np.mean(losses):.4f} val_acc={m['accuracy']:.4f} "
            f"val_fpr={m['false_positive_rate']:.4f} val_recall={m['recall']:.4f} "
            f"val_fp={m['false_positives']}{' *' if epoch == best_epoch else ''}"
        )

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print("Warning: no checkpoint met recall guard; using final weights.")

    model.load_state_dict(best_state)
    model.eval()

    val_yes = predict_yes_probabilities_batch(model, X_val, device=device)
    best_thr, thr_metrics = tune_accept_threshold(
        val_yes, y_val, THRESHOLD_CANDIDATES, min_recall=min_recall_for_thr
    )

    print_metrics_report(f"{name} verifier — validation (tuned threshold)", thr_metrics, best_thr)
    print("\nThreshold sweep on validation:")
    for thr in THRESHOLD_CANDIDATES:
        y_pred = (val_yes >= thr).astype(np.int64)
        sm = binary_metrics(y_val, y_pred)
        print(
            f"  thr={thr:.2f}  acc={sm['accuracy']:.4f}  prec={sm['precision']:.4f}  "
            f"rec={sm['recall']:.4f}  fpr={sm['false_positive_rate']:.4f}  "
            f"FP={sm['false_positives']}  FN={sm['false_negatives']}"
        )

    save_binary_verifier(
        model,
        output_path,
        verifier_name=name,
        accept_threshold=best_thr,
        extra_meta={
            "best_epoch": best_epoch,
            "best_val_fpr_at_0.5": best_fp_rate,
            "val_metrics_at_threshold": thr_metrics,
            "train_pos": int((y_train == 1).sum()),
            "train_neg": int((y_train == 0).sum()),
            "val_pos": int((y_val == 1).sum()),
            "val_neg": int((y_val == 0).sum()),
        },
    )
    print(f"Saved {name} verifier -> {output_path} (accept_threshold={best_thr:.2f})")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train Ahmed + Suspect2 + Suspect3 binary verifiers."
    )
    parser.add_argument(
        "--ahmed-dir",
        type=str,
        default="violator_gallery/Ahmed_clean_all_poses_v2",
    )
    parser.add_argument(
        "--suspect2-dir",
        type=str,
        default="violator_gallery/Suspect2_clean_all_poses",
    )
    parser.add_argument(
        "--suspect3-dir",
        type=str,
        default="violator_gallery/Suspect3_clean_all_poses",
    )
    parser.add_argument(
        "--stranger-dir",
        "--lfw-dir",
        type=str,
        default="violator_gallery/lfw-deepfunneled",
        dest="stranger_dir",
        help="Stranger/Unknown gallery (one subfolder per identity).",
    )
    parser.add_argument("--cache-dir", type=str, default="open_set_cache")
    parser.add_argument("--force-reembed", action="store_true")
    parser.add_argument("--force-reembed-ahmed", action="store_true")
    parser.add_argument(
        "--force-reembed-suspect2",
        action="store_true",
        help="Re-extract Suspect2 embeddings only.",
    )
    parser.add_argument(
        "--force-reembed-suspect3",
        action="store_true",
        help="Re-extract Suspect3 embeddings only.",
    )
    parser.add_argument(
        "--force-reembed-enrolled",
        action="store_true",
        help="Re-extract Ahmed + Suspect2 + Suspect3 (not strangers).",
    )
    parser.add_argument(
        "--force-reembed-strangers",
        action="store_true",
        help="Re-extract stranger gallery embeddings only.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lfw-val-identity-fraction", type=float, default=0.2)
    parser.add_argument("--suspect2-train-cap", type=int, default=0)
    parser.add_argument("--suspect3-train-cap", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lfw-max-per-identity", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-recall-for-threshold", type=float, default=0.85)
    parser.add_argument("--min-recall-for-checkpoint", type=float, default=0.88)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    device = "cuda" if (torch.cuda.is_available() and not args.no_gpu) else "cpu"
    print(f"Device: {device}")

    ahmed_path = resolve_gallery_dir(args.ahmed_dir, script_dir)
    suspect2_path = resolve_gallery_dir(args.suspect2_dir, script_dir)
    suspect3_path = resolve_gallery_dir(args.suspect3_dir, script_dir)
    stranger_path = resolve_gallery_dir(args.stranger_dir, script_dir)

    cache_dir = resolve_path(script_dir, args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Loading ArcFace + YuNet (for any uncached embeddings)...")
    app = build_face_analyzer(not args.no_gpu)

    reembed_enrolled = bool(args.force_reembed or args.force_reembed_enrolled)
    reembed_ahmed = bool(reembed_enrolled or args.force_reembed_ahmed)
    reembed_s2 = bool(reembed_enrolled or args.force_reembed_suspect2)
    reembed_s3 = bool(reembed_enrolled or args.force_reembed_suspect3)
    reembed_strangers = bool(args.force_reembed or args.force_reembed_strangers)
    reembed_all = bool(args.force_reembed)

    A = load_or_cache_gallery_embs(
        app, ahmed_path, cache_dir / "ahmed.npz", "Ahmed", reembed_ahmed
    )
    S = load_or_cache_gallery_embs(
        app,
        suspect2_path,
        cache_dir / "suspect2_clean_all_poses.npz",
        "Suspect2",
        reembed_all or reembed_s2,
    )
    S3 = load_or_cache_gallery_embs(
        app,
        suspect3_path,
        cache_dir / "suspect3_clean_all_poses.npz",
        "Suspect3",
        reembed_s3,
    )
    stranger_cache = cache_dir / "lfw_violator_gallery.npz"
    L_all, L_ident = load_or_cache_lfw_embs(
        app,
        stranger_path,
        stranger_cache,
        reembed_all or reembed_strangers,
        max_per_identity=args.lfw_max_per_identity,
    )
    L_train, L_val = split_lfw_embeddings_by_identity(
        L_all, L_ident, args.lfw_val_identity_fraction, args.seed + 1
    )
    print(
        f"Stranger gallery: {len(L_all)} embeddings "
        f"(train={len(L_train)}, val={len(L_val)}, identities disjoint)"
    )

    A_tr, A_va = random_split_embeddings(A, args.val_fraction, args.seed + 2)
    S_tr, S_va = random_split_embeddings(S, args.val_fraction, args.seed + 3)
    S3_tr, S3_va = random_split_embeddings(S3, args.val_fraction, args.seed + 4)

    if args.suspect2_train_cap > 0:
        S_tr = sample_rows(S_tr, min(args.suspect2_train_cap, len(S_tr)), rng)

    # --- Ahmed verifier ---
    X_ah_tr, y_ah_tr = build_balanced_train_set(A_tr, [S_tr, S3_tr, L_train], rng)
    X_ah_va = np.concatenate([A_va, S_va, S3_va, L_val], axis=0)
    y_ah_va = np.concatenate(
        [
            np.ones(len(A_va), dtype=np.int64),
            np.zeros(len(S_va) + len(S3_va) + len(L_val), dtype=np.int64),
        ]
    )
    train_one_verifier(
        name="Ahmed",
        X_train=X_ah_tr,
        y_train=y_ah_tr,
        X_val=X_ah_va,
        y_val=y_ah_va,
        output_path=script_dir / "ahmed_verifier.pt",
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        min_recall_for_thr=args.min_recall_for_threshold,
        min_recall_for_checkpoint=args.min_recall_for_checkpoint,
    )

    s_pos_cap = len(A_tr) if args.suspect2_train_cap <= 0 else args.suspect2_train_cap
    S_tr_pos = sample_rows(S_tr, min(s_pos_cap, len(S_tr)), rng)
    X_s2_tr, y_s2_tr = build_balanced_train_set(S_tr_pos, [A_tr, S3_tr, L_train], rng)
    X_s2_va = np.concatenate([S_va, A_va, S3_va, L_val], axis=0)
    y_s2_va = np.concatenate(
        [
            np.ones(len(S_va), dtype=np.int64),
            np.zeros(len(A_va) + len(S3_va) + len(L_val), dtype=np.int64),
        ]
    )
    train_one_verifier(
        name="Suspect2",
        X_train=X_s2_tr,
        y_train=y_s2_tr,
        X_val=X_s2_va,
        y_val=y_s2_va,
        output_path=script_dir / "suspect2_verifier.pt",
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        min_recall_for_thr=args.min_recall_for_threshold,
        min_recall_for_checkpoint=args.min_recall_for_checkpoint,
    )

    s3_pos_cap = len(A_tr) if args.suspect3_train_cap <= 0 else args.suspect3_train_cap
    S3_tr_pos = sample_rows(S3_tr, min(s3_pos_cap, len(S3_tr)), rng)
    X_s3_tr, y_s3_tr = build_balanced_train_set(S3_tr_pos, [A_tr, S_tr, L_train], rng)
    X_s3_va = np.concatenate([S3_va, A_va, S_va, L_val], axis=0)
    y_s3_va = np.concatenate(
        [
            np.ones(len(S3_va), dtype=np.int64),
            np.zeros(len(A_va) + len(S_va) + len(L_val), dtype=np.int64),
        ]
    )
    train_one_verifier(
        name="Suspect3",
        X_train=X_s3_tr,
        y_train=y_s3_tr,
        X_val=X_s3_va,
        y_val=y_s3_va,
        output_path=script_dir / "suspect3_verifier.pt",
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        min_recall_for_thr=args.min_recall_for_threshold,
        min_recall_for_checkpoint=args.min_recall_for_checkpoint,
    )

    print("\nAll verifiers trained.")


if __name__ == "__main__":
    main()
