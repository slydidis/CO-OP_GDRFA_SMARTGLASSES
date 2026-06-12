"""
Train the open-set face classifier (Ahmed / Suspect2 / Unknown) on top of
frozen ArcFace embeddings.

Pipeline:
  1. Extract embeddings for Ahmed gallery (label 0)
  2. Extract embeddings for Suspect2 gallery (label 1)
  3. Sample ~N strangers from a celebrity photo folder, extract embeddings,
     drop any that are extremely close to Ahmed/Suspect2 (label 2)
  4. Train a tiny MLP with class-balanced cross-entropy
  5. Save best checkpoint to --output-model

Example:
  python train_open_set_classifier.py ^
    --unknown-dir "W:\CO-OP_GDRFA_SMARTGLASSES\Face Dataset\Faces\Faces" ^
    --unknown-sample-size 1500 ^
    --output-model open_set_classifier.pt
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from face_gallery_match_core import (
    build_face_analyzer,
    collect_image_paths,
    resolve_gallery_dir,
)
from open_set_classifier import OpenSetClassifier, save_classifier


def _embed_one_image(app, image_path: Path, single_face_required: bool) -> np.ndarray | None:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = app.get(rgb)
    if not faces:
        return None
    if single_face_required and len(faces) != 1:
        return None
    if len(faces) == 1:
        face = faces[0]
    else:
        face = max(
            faces,
            key=lambda f: max(1.0, f.bbox[2] - f.bbox[0])
            * max(1.0, f.bbox[3] - f.bbox[1]),
        )
    return np.asarray(face.normed_embedding, dtype=np.float32)


def extract_embeddings_from_folder(
    app,
    folder: Path,
    label: str,
    single_face_required: bool = True,
    progress_every: int = 200,
) -> np.ndarray:
    paths = collect_image_paths(folder)
    if not paths:
        raise SystemExit(f"[{label}] no images found in {folder}")
    embs: List[np.ndarray] = []
    skipped = 0
    for i, p in enumerate(paths, start=1):
        e = _embed_one_image(app, p, single_face_required=single_face_required)
        if e is None:
            skipped += 1
            continue
        embs.append(e)
        if i % progress_every == 0:
            print(f"  [{label}] {i}/{len(paths)} ({len(embs)} kept, {skipped} skipped)")
    print(f"  [{label}] total {len(embs)} kept / {skipped} skipped (of {len(paths)})")
    if not embs:
        raise SystemExit(f"[{label}] zero usable embeddings in {folder}")
    return np.stack(embs, axis=0).astype(np.float32)


def _identity_key_from_celebrity_filename(stem: str) -> str:
    if "_" not in stem:
        return stem
    return stem.rsplit("_", 1)[0]


def sample_stranger_paths(
    folder: Path, n_target: int, seed: int = 42
) -> Tuple[List[Path], int]:
    """
    Round-robin sample stranger images across identities for diversity.

    The celebrity dataset filenames look like 'Akshay Kumar_0.jpg' so we
    group by the prefix before the last underscore.
    """
    paths = collect_image_paths(folder)
    if not paths:
        raise SystemExit(f"No stranger images found in {folder}")
    groups: dict[str, List[Path]] = defaultdict(list)
    for p in paths:
        ident = _identity_key_from_celebrity_filename(p.stem)
        groups[ident].append(p)

    rng = random.Random(seed)
    identities = list(groups.keys())
    rng.shuffle(identities)
    for ident in identities:
        rng.shuffle(groups[ident])

    selected: List[Path] = []
    cursor = {ident: 0 for ident in identities}
    while len(selected) < n_target:
        progressed = False
        for ident in identities:
            if len(selected) >= n_target:
                break
            idx = cursor[ident]
            if idx < len(groups[ident]):
                selected.append(groups[ident][idx])
                cursor[ident] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected, len(identities)


def extract_embeddings_for_paths(
    app,
    paths: List[Path],
    label: str,
    single_face_required: bool = True,
    progress_every: int = 200,
) -> np.ndarray:
    embs: List[np.ndarray] = []
    skipped = 0
    for i, p in enumerate(paths, start=1):
        e = _embed_one_image(app, p, single_face_required=single_face_required)
        if e is None:
            skipped += 1
            continue
        embs.append(e)
        if i % progress_every == 0:
            print(f"  [{label}] {i}/{len(paths)} ({len(embs)} kept, {skipped} skipped)")
    print(f"  [{label}] total {len(embs)} kept / {skipped} skipped (of {len(paths)})")
    if not embs:
        raise SystemExit(f"[{label}] zero usable embeddings")
    return np.stack(embs, axis=0).astype(np.float32)


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Train Ahmed / Suspect2 / Unknown open-set classifier on ArcFace embeddings."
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
        "--unknown-dir",
        type=str,
        required=True,
        help="Folder of stranger photos used as the Unknown class.",
    )
    parser.add_argument("--unknown-sample-size", type=int, default=1500)
    parser.add_argument("--output-model", type=str, default="open_set_classifier.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.85,
        help=(
            "Drop a stranger embedding only if max cosine vs Ahmed/Suspect2 "
            ">= this. 0.85+ is the 'definitely same person' band; anything "
            "lower would discard legitimate distinct strangers (default: 0.85)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="open_set_cache",
        help="Where to cache extracted embeddings (.npz). Set to '' to disable cache.",
    )
    parser.add_argument(
        "--force-reembed",
        action="store_true",
        help="Ignore embedding cache and re-extract embeddings from images.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ahmed_path = resolve_gallery_dir(args.ahmed_dir, script_dir)
    suspect2_path = resolve_gallery_dir(args.suspect2_dir, script_dir)
    unknown_path = Path(args.unknown_dir)
    if not unknown_path.is_absolute():
        unknown_path = script_dir / unknown_path
    unknown_path = unknown_path.resolve()

    for label, p in (
        ("Ahmed", ahmed_path),
        ("Suspect2", suspect2_path),
        ("Unknown", unknown_path),
    ):
        if not p.is_dir():
            raise SystemExit(f"[{label}] folder not found: {p}")

    cache_dir: Path | None = None
    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
        if not cache_dir.is_absolute():
            cache_dir = script_dir / cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Embedding cache dir: {cache_dir}")

    app = None

    def _ensure_app():
        nonlocal app
        if app is None:
            print("Loading ArcFace + YuNet (first run may download models)...")
            app = build_face_analyzer(not args.no_gpu)
        return app

    def _load_or_extract_folder(folder: Path, label: str, cache_name: str) -> np.ndarray:
        cache_file = cache_dir / f"{cache_name}.npz" if cache_dir else None
        if (
            cache_file is not None
            and cache_file.is_file()
            and not args.force_reembed
        ):
            with np.load(cache_file) as data:
                arr = data["embs"].astype(np.float32)
            print(f"\n[{label}] loaded {len(arr)} embeddings from cache: {cache_file}")
            return arr
        print(f"\nExtracting {label} embeddings from {folder}")
        arr = extract_embeddings_from_folder(_ensure_app(), folder, label)
        if cache_file is not None:
            np.savez_compressed(cache_file, embs=arr)
            print(f"  cached -> {cache_file}")
        return arr

    A = _load_or_extract_folder(ahmed_path, "Ahmed", "ahmed")
    # Cache key tied to merged gallery; Ahmed cache key "ahmed" unchanged.
    S = _load_or_extract_folder(suspect2_path, "Suspect2", "suspect2_clean_all_poses")

    unknown_cache_name = f"unknown_{args.unknown_sample_size}_seed{args.seed}"
    unknown_cache_file = cache_dir / f"{unknown_cache_name}.npz" if cache_dir else None
    if (
        unknown_cache_file is not None
        and unknown_cache_file.is_file()
        and not args.force_reembed
    ):
        with np.load(unknown_cache_file) as data:
            U = data["embs"].astype(np.float32)
        print(f"\n[Unknown] loaded {len(U)} embeddings from cache: {unknown_cache_file}")
    else:
        print(
            f"\nSampling up to {args.unknown_sample_size} stranger photos from {unknown_path}"
        )
        stranger_paths, n_identities = sample_stranger_paths(
            unknown_path, args.unknown_sample_size, seed=args.seed
        )
        print(
            f"  Stranger identities available: {n_identities}, "
            f"sampled paths: {len(stranger_paths)}"
        )
        print("Extracting stranger embeddings (single-face only)...")
        U = extract_embeddings_for_paths(_ensure_app(), stranger_paths, "Unknown")
        if unknown_cache_file is not None:
            np.savez_compressed(unknown_cache_file, embs=U)
            print(f"  cached -> {unknown_cache_file}")

    sim_a = (U @ A.T).max(axis=1)
    sim_s = (U @ S.T).max(axis=1)
    p_a = np.percentile(sim_a, [50, 90, 99, 100])
    p_s = np.percentile(sim_s, [50, 90, 99, 100])
    print(
        f"\nStranger max-cos vs Ahmed:    p50={p_a[0]:.3f} p90={p_a[1]:.3f} "
        f"p99={p_a[2]:.3f} max={p_a[3]:.3f}"
    )
    print(
        f"Stranger max-cos vs Suspect2: p50={p_s[0]:.3f} p90={p_s[1]:.3f} "
        f"p99={p_s[2]:.3f} max={p_s[3]:.3f}"
    )
    keep_mask = (sim_a < args.dedup_threshold) & (sim_s < args.dedup_threshold)
    dropped = int((~keep_mask).sum())
    print(
        f"Dedup vs galleries (max-cos >= {args.dedup_threshold} drops): "
        f"{dropped} dropped / kept {int(keep_mask.sum())}"
    )
    U = U[keep_mask]

    X = np.concatenate([A, S, U], axis=0)
    y = np.concatenate(
        [
            np.full(len(A), 0, dtype=np.int64),
            np.full(len(S), 1, dtype=np.int64),
            np.full(len(U), 2, dtype=np.int64),
        ]
    )
    label_names = ["Ahmed", "Suspect2", "Unknown"]
    print(
        f"\nDataset built: Ahmed={len(A)}  Suspect2={len(S)}  Unknown={len(U)}  total={len(X)}"
    )

    rng = np.random.default_rng(args.seed)
    train_idx_list: List[np.ndarray] = []
    val_idx_list: List[np.ndarray] = []
    for cls in range(3):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(0.2 * len(idxs))))
        val_idx_list.append(idxs[:n_val])
        train_idx_list.append(idxs[n_val:])
    train_idx = np.concatenate(train_idx_list)
    val_idx = np.concatenate(val_idx_list)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    print(
        f"Train: {len(X_train)} samples per-class={np.bincount(y_train, minlength=3).tolist()}  |  "
        f"Val: {len(X_val)} samples per-class={np.bincount(y_val, minlength=3).tolist()}"
    )

    class_count = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weight = class_count.sum() / (3.0 * np.clip(class_count, 1.0, None))
    print(
        f"Class weights (inverse frequency): "
        f"Ahmed={class_weight[0]:.3f}  Suspect2={class_weight[1]:.3f}  "
        f"Unknown={class_weight[2]:.3f}"
    )

    device = "cuda" if (torch.cuda.is_available() and not args.no_gpu) else "cpu"
    print(f"Training device: {device}")

    model = OpenSetClassifier(num_classes=3).to(device)
    Xt_train = torch.from_numpy(X_train).to(device)
    yt_train = torch.from_numpy(y_train).to(device)
    Xt_val = torch.from_numpy(X_val).to(device)
    yt_val = torch.from_numpy(y_val).to(device)
    weights_t = torch.tensor(class_weight, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights_t)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_val_acc = 0.0
    best_min_class_acc = 0.0
    output_path = script_dir / args.output_model if not Path(args.output_model).is_absolute() else Path(args.output_model)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt_train), device=device)
        losses: List[float] = []
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb, yb = Xt_train[idx], yt_train[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_logits = model(Xt_val)
            val_pred = val_logits.argmax(dim=1)
            val_acc = (val_pred == yt_val).float().mean().item()
            per_cls_acc = []
            for cls in range(3):
                mask = yt_val == cls
                if mask.sum().item() == 0:
                    per_cls_acc.append(float("nan"))
                else:
                    per_cls_acc.append((val_pred[mask] == cls).float().mean().item())
        min_cls_acc = float(np.nanmin(per_cls_acc))

        improved = (min_cls_acc > best_min_class_acc) or (
            min_cls_acc == best_min_class_acc and val_acc > best_val_acc
        )
        if improved:
            best_val_acc = val_acc
            best_min_class_acc = min_cls_acc
            save_classifier(
                model,
                label_names,
                output_path,
                extra_meta={
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "per_class_val_acc": per_cls_acc,
                    "ahmed_n": len(A),
                    "suspect2_n": len(S),
                    "unknown_n": len(U),
                    "dedup_threshold": args.dedup_threshold,
                },
            )

        print(
            f"Epoch {epoch:3d} loss={np.mean(losses):.4f} val_acc={val_acc:.4f} "
            f"per_cls=[A={per_cls_acc[0]:.3f} S={per_cls_acc[1]:.3f} U={per_cls_acc[2]:.3f}] "
            f"min_cls={min_cls_acc:.3f}{' *' if improved else ''}"
        )

    print(
        f"\nDone. Best val_acc={best_val_acc:.4f}  best min-class acc={best_min_class_acc:.4f}"
    )
    print(f"Saved best checkpoint to: {output_path}")


if __name__ == "__main__":
    main()
