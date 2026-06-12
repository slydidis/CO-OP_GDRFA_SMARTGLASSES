"""
Evaluate Ahmed / Suspect2 / Suspect3 binary verifiers on galleries and LFW.

Reports accepted identity or Unknown using strict per-verifier thresholds.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from binary_verifier import load_binary_verifier, predict_yes_probabilities_batch
from face_gallery_match_core import build_face_analyzer, resolve_gallery_dir
from verifier_data import (
    load_or_cache_gallery_embs,
    load_or_cache_lfw_embs,
    resolve_path,
)
from verifier_decision import IDENTITIES, decide_verifier_identity


def evaluate_split(
    embs: np.ndarray,
    ahmed_model,
    suspect2_model,
    suspect3_model,
    ahmed_thr: float,
    suspect2_thr: float,
    suspect3_thr: float,
    device: str,
    use_global_threshold: float | None,
) -> Counter:
    ah_yes = predict_yes_probabilities_batch(ahmed_model, embs, device=device)
    s2_yes = predict_yes_probabilities_batch(suspect2_model, embs, device=device)
    s3_yes = predict_yes_probabilities_batch(suspect3_model, embs, device=device)
    counts: Counter = Counter()
    for a, s2, s3 in zip(ah_yes, s2_yes, s3_yes):
        if use_global_threshold is not None:
            label, _ = decide_verifier_identity(
                float(a), float(s2), float(s3), use_global_threshold
            )
        else:
            label, _ = decide_verifier_identity(
                float(a),
                float(s2),
                float(s3),
                0.0,
                ahmed_threshold=ahmed_thr,
                suspect2_threshold=suspect2_thr,
                suspect3_threshold=suspect3_thr,
            )
        counts[label] += 1
    return counts


def print_counts(title: str, counts: Counter, total: int) -> None:
    print(f"\n--- {title} ({total} faces) ---")
    for key in (*IDENTITIES, "Unknown"):
        n = counts.get(key, 0)
        pct = 100.0 * n / max(total, 1)
        print(f"  {key}: {n} ({pct:.1f}%)")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Test binary verifiers on Ahmed/Suspect2/Suspect3/LFW."
    )
    parser.add_argument("--ahmed-dir", type=str, default="violator_gallery/Ahmed_clean_all_poses_v2")
    parser.add_argument("--suspect2-dir", type=str, default="violator_gallery/Suspect2_clean_all_poses")
    parser.add_argument("--suspect3-dir", type=str, default="violator_gallery/Suspect3_clean_all_poses")
    parser.add_argument(
        "--stranger-dir",
        "--lfw-dir",
        type=str,
        default="violator_gallery/lfw-deepfunneled",
        dest="stranger_dir",
    )
    parser.add_argument("--ahmed-verifier", type=str, default="ahmed_verifier.pt")
    parser.add_argument("--suspect2-verifier", type=str, default="suspect2_verifier.pt")
    parser.add_argument("--suspect3-verifier", type=str, default="suspect3_verifier.pt")
    parser.add_argument("--cache-dir", type=str, default="open_set_cache")
    parser.add_argument("--lfw-max", type=int, default=3000)
    parser.add_argument("--known-accept-threshold", type=float, default=None)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    device = "cuda" if (torch.cuda.is_available() and not args.no_gpu) else "cpu"
    ahmed_v, ah_thr, _ = load_binary_verifier(script_dir / args.ahmed_verifier, device=device)
    s2_v, s2_thr, _ = load_binary_verifier(script_dir / args.suspect2_verifier, device=device)
    s3_v, s3_thr, _ = load_binary_verifier(script_dir / args.suspect3_verifier, device=device)
    print(
        f"Loaded verifiers: Ahmed thr={ah_thr:.2f}, "
        f"Suspect2 thr={s2_thr:.2f}, Suspect3 thr={s3_thr:.2f}"
    )

    cache_dir = resolve_path(script_dir, args.cache_dir)
    app = build_face_analyzer(not args.no_gpu)

    ahmed_path = resolve_gallery_dir(args.ahmed_dir, script_dir)
    suspect2_path = resolve_gallery_dir(args.suspect2_dir, script_dir)
    suspect3_path = resolve_gallery_dir(args.suspect3_dir, script_dir)
    stranger_path = resolve_gallery_dir(args.stranger_dir, script_dir)

    A = load_or_cache_gallery_embs(app, ahmed_path, cache_dir / "ahmed.npz", "Ahmed", False)
    S = load_or_cache_gallery_embs(
        app, suspect2_path, cache_dir / "suspect2_clean_all_poses.npz", "Suspect2", False
    )
    S3 = load_or_cache_gallery_embs(
        app, suspect3_path, cache_dir / "suspect3_clean_all_poses.npz", "Suspect3", False
    )
    L, _ = load_or_cache_lfw_embs(
        app, stranger_path, cache_dir / "lfw_violator_gallery.npz", False
    )
    if args.lfw_max > 0 and len(L) > args.lfw_max:
        rng = np.random.default_rng(42)
        L = L[rng.choice(len(L), size=args.lfw_max, replace=False)]

    ov = args.known_accept_threshold
    ev = lambda embs, title, expect: print_counts(
        title,
        evaluate_split(embs, ahmed_v, s2_v, s3_v, ah_thr, s2_thr, s3_thr, device, ov),
        len(embs),
    )

    ev(A, "Ahmed gallery (expect mostly Ahmed)", "Ahmed")
    ev(S, "Suspect2 gallery (expect mostly Suspect2)", "Suspect2")
    ev(S3, "Suspect3 gallery (expect mostly Suspect3)", "Suspect3")
    ev(L, "Stranger gallery (expect mostly Unknown)", "Unknown")


if __name__ == "__main__":
    main()
