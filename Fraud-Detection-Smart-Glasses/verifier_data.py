"""
Embedding extraction, LFW identity grouping, and balanced binary dataset builders
for Ahmed / Suspect2 / Suspect3 verifiers. Reuses open_set_cache for gallery embeddings.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from face_gallery_match_core import collect_image_paths, resolve_gallery_dir

# Shared with train_open_set_classifier (same ArcFace pipeline).
from train_open_set_classifier import (
    _embed_one_image,
    extract_embeddings_for_paths,
    extract_embeddings_from_folder,
)


def collect_lfw_paths_by_identity(lfw_root: Path) -> Dict[str, List[Path]]:
    """Each subfolder under lfw_root is one identity."""
    if not lfw_root.is_dir():
        raise FileNotFoundError(f"LFW root not found: {lfw_root}")
    groups: Dict[str, List[Path]] = {}
    for ident_dir in sorted(lfw_root.iterdir()):
        if not ident_dir.is_dir():
            continue
        paths = collect_image_paths(ident_dir)
        if paths:
            groups[ident_dir.name] = paths
    if not groups:
        raise RuntimeError(f"No identity folders with images under {lfw_root}")
    return groups


def split_lfw_identities(
    groups: Dict[str, List[Path]],
    val_fraction: float,
    seed: int,
) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """Identity-disjoint train / val split (no person in both sets)."""
    rng = random.Random(seed)
    ids = list(groups.keys())
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val_ids = set(ids[:n_val])
    train_g = {k: v for k, v in groups.items() if k not in val_ids}
    val_g = {k: v for k, v in groups.items() if k in val_ids}
    return train_g, val_g


def flatten_group_paths(groups: Dict[str, List[Path]]) -> List[Path]:
    out: List[Path] = []
    for paths in groups.values():
        out.extend(paths)
    return out


def random_split_embeddings(
    embs: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(embs)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(round(n * val_fraction)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return embs[train_idx], embs[val_idx]


def sample_rows(embs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(embs) <= n:
        return embs
    idx = rng.choice(len(embs), size=n, replace=False)
    return embs[idx]


def build_balanced_train_set(
    pos_embs: np.ndarray,
    neg_parts: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Balanced binary train set: count(pos) == count(neg).
    Negatives are drawn equally from each array in neg_parts.
    """
    n_pos = len(pos_embs)
    if n_pos == 0:
        raise ValueError("No positive embeddings")
    n_neg = n_pos
    k = len(neg_parts)
    if k == 0:
        raise ValueError("No negative parts")
    per = n_neg // k
    rem = n_neg - per * k
    neg_chunks: List[np.ndarray] = []
    for i, part in enumerate(neg_parts):
        take = per + (1 if i < rem else 0)
        if take <= 0:
            continue
        neg_chunks.append(sample_rows(part, take, rng))
    neg = np.concatenate(neg_chunks, axis=0) if neg_chunks else np.zeros((0, pos_embs.shape[1]))
    X = np.concatenate([pos_embs, neg], axis=0)
    y = np.concatenate(
        [np.ones(len(pos_embs), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)]
    )
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def load_or_cache_gallery_embs(
    app,
    folder: Path,
    cache_file: Path | None,
    label: str,
    force_reembed: bool,
) -> np.ndarray:
    if cache_file is not None and cache_file.is_file() and not force_reembed:
        with np.load(cache_file) as data:
            arr = data["embs"].astype(np.float32)
        print(f"[{label}] loaded {len(arr)} embeddings from cache: {cache_file}")
        return arr
    print(f"[{label}] extracting embeddings from {folder}")
    arr = extract_embeddings_from_folder(app, folder, label)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, embs=arr)
        print(f"  cached -> {cache_file}")
    return arr


def load_or_cache_lfw_embs(
    app,
    lfw_root: Path,
    cache_file: Path | None,
    force_reembed: bool,
    progress_every: int = 500,
    max_per_identity: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (embeddings, identity_index_per_row) for identity-level val split.
    """
    if cache_file is not None and cache_file.is_file() and not force_reembed:
        with np.load(cache_file) as data:
            embs = data["embs"].astype(np.float32)
            ident_idx = data["ident_idx"].astype(np.int64)
        print(f"[LFW] loaded {len(embs)} embeddings from cache: {cache_file}")
        return embs, ident_idx

    groups = collect_lfw_paths_by_identity(lfw_root)
    ident_names = sorted(groups.keys())
    name_to_i = {n: i for i, n in enumerate(ident_names)}
    path_ident_pairs: List[Tuple[Path, int]] = []
    for name in ident_names:
        paths = groups[name]
        if max_per_identity > 0 and len(paths) > max_per_identity:
            paths = paths[:max_per_identity]
        ident_i = name_to_i[name]
        for p in paths:
            path_ident_pairs.append((p, ident_i))

    print(
        f"[LFW] extracting {len(path_ident_pairs)} images from {len(ident_names)} identities..."
    )
    embs_list: List[np.ndarray] = []
    ident_idx_list: List[int] = []
    skipped = 0
    for i, (p, ident_i) in enumerate(path_ident_pairs, start=1):
        e = _embed_one_image(app, p, single_face_required=True)
        if e is None:
            skipped += 1
            continue
        embs_list.append(e)
        ident_idx_list.append(ident_i)
        if i % progress_every == 0:
            print(
                f"  [LFW] {i}/{len(path_ident_pairs)} "
                f"({len(embs_list)} kept, {skipped} skipped)"
            )
    print(
        f"  [LFW] total {len(embs_list)} kept / {skipped} skipped "
        f"(of {len(path_ident_pairs)})"
    )
    if not embs_list:
        raise RuntimeError("No LFW embeddings extracted")
    embs = np.stack(embs_list, axis=0).astype(np.float32)
    ident_idx = np.array(ident_idx_list, dtype=np.int64)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, embs=embs, ident_idx=ident_idx)
        print(f"  cached -> {cache_file}")
    return embs, ident_idx


def split_lfw_embeddings_by_identity(
    embs: np.ndarray,
    ident_idx: np.ndarray,
    val_identity_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    unique = sorted(set(int(i) for i in ident_idx))
    rng.shuffle(unique)
    n_val_id = max(1, int(round(len(unique) * val_identity_fraction)))
    val_ids = set(unique[:n_val_id])
    val_mask = np.array([int(i) in val_ids for i in ident_idx], dtype=bool)
    return embs[~val_mask], embs[val_mask]


def resolve_path(script_dir: Path, path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = script_dir / p
    return p.resolve()
