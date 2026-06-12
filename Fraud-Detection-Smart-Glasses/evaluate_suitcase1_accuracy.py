"""
Accuracy on Dataset/Suitcase1 only (ground truth = abandoned / red flag).

Reports:
  - ResNet bag classifier: fraction predicted as "abandoned"
  - COCO Faster R-CNN rule: fraction with detector red_flag == 1
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Tuple

from evaluate_abandoned_bag_detector import (
    iter_images,
    load_model as load_detector,
    predict_red_flag,
)
from predict_bag_image import get_transform, load_model as load_classifier, predict_with_model


def resolve_suitcase1_dir(dataset_root: str) -> str:
    folder = os.path.join(dataset_root, "Suitcase1")
    if os.path.isdir(folder):
        return os.path.abspath(folder)
    fds = os.path.dirname(os.path.abspath(__file__))
    alt = os.path.join(fds, dataset_root, "Suitcase1")
    if os.path.isdir(alt):
        return os.path.abspath(alt)
    raise FileNotFoundError(
        f"Suitcase1 folder not found at:\n  {folder}\n  {alt}"
    )


def run_classifier_on_folder(
    paths: List[str],
    progress_every: int,
) -> Tuple[int, int, List[str]]:
    """Ground truth: abandoned. Correct if predicted class is 'abandoned'."""
    model, classes = load_classifier()
    transform = get_transform()
    correct = 0
    wrong_paths: List[str] = []
    for i, p in enumerate(paths, start=1):
        red_flag, pred_class, conf = predict_with_model(model, classes, transform, p)
        ok = pred_class == "abandoned"
        if ok:
            correct += 1
        else:
            wrong_paths.append(f"{p} -> {pred_class} (conf={conf:.3f})")
        if progress_every > 0 and i % progress_every == 0:
            print(f"  classifier: {i}/{len(paths)} images...")
    return correct, len(paths), wrong_paths


def run_detector_on_folder(
    paths: List[str],
    score_threshold: float,
    near_threshold_frac: float,
    max_detections: int,
    progress_every: int,
) -> Tuple[int, int, int, List[str]]:
    """
    Ground truth: abandoned (red_flag 1). Correct if predict_red_flag returns 1.
    Returns: correct, total, no_bag_count, wrong_paths_descriptions
    """
    model, categories = load_detector()
    correct = 0
    no_bag = 0
    wrong_notes: List[str] = []
    for i, p in enumerate(paths, start=1):
        pred, suitcase_missing = predict_red_flag(
            model=model,
            categories=categories,
            image_path=p,
            score_threshold=score_threshold,
            near_threshold_frac=near_threshold_frac,
            max_detections=max_detections,
        )
        if suitcase_missing:
            no_bag += 1
        if pred == 1:
            correct += 1
        else:
            miss = "no bag detected" if suitcase_missing else "attended rule"
            wrong_notes.append(f"{os.path.basename(p)}: pred safe ({miss})")
        if progress_every > 0 and i % progress_every == 0:
            print(f"  detector: {i}/{len(paths)} images...")
    return correct, len(paths), no_bag, wrong_notes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Accuracy metrics on Dataset/Suitcase1 images only (abandoned ground truth)."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="Dataset",
        help="Folder that contains Suitcase1 (default: Dataset).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max images to use (0 = all).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=40,
        help="Print progress every N images (0 = quiet).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.3,
        help="Detector score threshold (default: 0.3).",
    )
    parser.add_argument(
        "--near-threshold-frac",
        type=float,
        default=0.2,
        help="Detector person-near-bag threshold (default: 0.2).",
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=50,
        help="Max detections per image for detector (default: 50).",
    )
    parser.add_argument(
        "--show-mistakes",
        type=int,
        default=15,
        help="Print up to this many classifier mistakes (0 = none).",
    )
    args = parser.parse_args()

    suitcase1_dir = resolve_suitcase1_dir(args.dataset_root)
    paths = iter_images(suitcase1_dir)
    if args.limit > 0:
        paths = paths[: args.limit]

    if not paths:
        raise FileNotFoundError(f"No images under: {suitcase1_dir}")

    print("=" * 64)
    print("Suitcase1-only evaluation (all images treated as abandoned / red flag)")
    print("=" * 64)
    print(f"Folder: {suitcase1_dir}")
    print(f"Images: {len(paths)}")
    print()

    t0 = time.time()
    print("1) ResNet bag classifier (bag_attendance_resnet18.pth)...")
    c_ok, c_tot, c_wrong = run_classifier_on_folder(
        paths, args.progress_every
    )
    c_acc = c_ok / c_tot if c_tot else 0.0
    print(f"   Accuracy: {c_acc:.4f}  ({100.0 * c_acc:.2f}%)")
    print(f"   Correct abandoned predictions: {c_ok} / {c_tot}")
    if args.show_mistakes > 0 and c_wrong:
        print(f"   Mistakes (predicted attended), showing up to {args.show_mistakes}:")
        for line in c_wrong[: args.show_mistakes]:
            print(f"     - {line}")
        if len(c_wrong) > args.show_mistakes:
            print(f"     ... and {len(c_wrong) - args.show_mistakes} more")
    print()

    print("2) COCO detector + attendance rule (same as evaluate_abandoned_bag_detector)...")
    d_ok, d_tot, d_nobag, d_wrong = run_detector_on_folder(
        paths,
        args.score_threshold,
        args.near_threshold_frac,
        args.max_detections,
        args.progress_every,
    )
    d_acc = d_ok / d_tot if d_tot else 0.0
    print(f"   Accuracy: {d_acc:.4f}  ({100.0 * d_acc:.2f}%)")
    print(f"   Correct red_flag=1: {d_ok} / {d_tot}")
    print(f"   Images with no bag detected above threshold: {d_nobag}")
    if d_wrong and args.show_mistakes > 0:
        print(f"   Sample misses (up to {args.show_mistakes}):")
        for line in d_wrong[: args.show_mistakes]:
            print(f"     - {line}")
    print()
    print(f"Done in {time.time() - t0:.1f}s")
    print("=" * 64)


if __name__ == "__main__":
    main()
