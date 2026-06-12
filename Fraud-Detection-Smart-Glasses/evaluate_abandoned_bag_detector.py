import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_BAG_LABELS = ("suitcase", "backpack", "handbag")
ATTEND_MAX_GAP_FRAC = 0.2


@dataclass
class EvalStats:
    tp: int = 0  # predicted abandoned, actually abandoned
    tn: int = 0  # predicted attended, actually attended
    fp: int = 0  # predicted abandoned, actually attended
    fn: int = 0  # predicted attended, actually abandoned
    no_suitcase_detected: int = 0
    total: int = 0

    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    def precision(self) -> float:
        denom = (self.tp + self.fp)
        return self.tp / denom if denom else 0.0

    def recall(self) -> float:
        denom = (self.tp + self.fn)
        return self.tp / denom if denom else 0.0


def iter_images(folder: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths: List[str] = []
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f.lower())[1] in exts:
                paths.append(os.path.join(root, f))
    paths.sort()
    return paths


def load_model():
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    model.to(DEVICE)
    model.eval()
    categories = weights.meta["categories"]
    return model, categories


def compute_center(box: torch.Tensor) -> Tuple[float, float]:
    x1, y1, x2, y2 = box.tolist()
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def rect_gap_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    ax1, ay1, ax2, ay2 = a.tolist()
    bx1, by1, bx2, by2 = b.tolist()

    dx = max(0.0, max(bx1 - ax2, ax1 - bx2))
    dy = max(0.0, max(by1 - ay2, ay1 - by2))
    return (dx * dx + dy * dy) ** 0.5


def is_person_near_bag(
    bag_box: torch.Tensor,
    person_box: torch.Tensor,
    near_threshold_frac: float,
) -> bool:
    x1, y1, x2, y2 = bag_box.tolist()
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    threshold = near_threshold_frac * max(bw, bh)
    return rect_gap_distance(bag_box, person_box) <= threshold


def predict_red_flag(
    model,
    categories: List[str],
    image_path: str,
    score_threshold: float,
    near_threshold_frac: float,
    max_detections: int,
) -> Tuple[int, int]:
    person_idx = categories.index("person")
    bag_indices: List[int] = []
    for name in DEFAULT_BAG_LABELS:
        if name in categories:
            bag_indices.append(categories.index(name))
    if not bag_indices:
        raise RuntimeError(
            f"COCO categories missing all bag labels: {DEFAULT_BAG_LABELS}"
        )

    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    input_tensor = transforms.ToTensor()(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)[0]

    boxes = outputs["boxes"][:max_detections]
    labels = outputs["labels"][:max_detections]
    scores = outputs["scores"][:max_detections]

    person_boxes: List[torch.Tensor] = []
    bag_boxes: List[torch.Tensor] = []

    for box, label, score in zip(boxes, labels, scores):
        if score.item() < score_threshold:
            continue
        if label.item() == person_idx:
            person_boxes.append(box)
        elif label.item() in bag_indices:
            bag_boxes.append(box)

    if not bag_boxes:
        return 0, 1  # predict safe, bag_missing=1

    red_flag = 0
    for bag_box in bag_boxes:
        attended = False
        for pbox in person_boxes:
            if is_person_near_bag(bag_box, pbox, near_threshold_frac):
                attended = True
                break
        if not attended:
            red_flag = 1
            break

    return red_flag, 0


def evaluate_dataset(
    dataset_root: str,
    score_threshold: float,
    near_threshold_frac: float,
    max_detections: int,
    limit_per_class: int,
    progress_every: int,
) -> EvalStats:
    abandoned_dir = os.path.join(dataset_root, "Suitcase1")
    attended_dir = os.path.join(dataset_root, "People_with_suitcases")

    if not os.path.isdir(abandoned_dir) or not os.path.isdir(attended_dir):
        raise FileNotFoundError(
            f"Expected folders:\n- {abandoned_dir}\n- {attended_dir}\n"
        )

    model, categories = load_model()

    stats = EvalStats()
    start_time = time.time()

    class_to_expected: Dict[str, int] = {
        abandoned_dir: 1,
        attended_dir: 0,
    }

    for folder, expected in class_to_expected.items():
        image_paths = iter_images(folder)
        if limit_per_class > 0:
            image_paths = image_paths[:limit_per_class]

        print(f"Evaluating folder: {folder} (expected red_flag={expected}) | images={len(image_paths)}")

        for p in image_paths:
            pred, suitcase_missing = predict_red_flag(
                model=model,
                categories=categories,
                image_path=p,
                score_threshold=score_threshold,
                near_threshold_frac=near_threshold_frac,
                max_detections=max_detections,
            )

            stats.total += 1
            if suitcase_missing:
                stats.no_suitcase_detected += 1

            if pred == 1 and expected == 1:
                stats.tp += 1
            elif pred == 0 and expected == 0:
                stats.tn += 1
            elif pred == 1 and expected == 0:
                stats.fp += 1
            elif pred == 0 and expected == 1:
                stats.fn += 1

            if progress_every > 0 and stats.total % progress_every == 0:
                elapsed = time.time() - start_time
                ips = stats.total / elapsed if elapsed > 0 else 0.0
                print(
                    f"Progress: {stats.total} images | "
                    f"acc={stats.accuracy():.4f} | "
                    f"no_bag={stats.no_suitcase_detected} | "
                    f"{ips:.2f} img/s"
                )

    return stats


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate abandoned-bag detector accuracy on your labeled folders.\n"
            "Expected labels:\n"
            "- Dataset/Suitcase1 = abandoned (red_flag=1)\n"
            "- Dataset/People_with_suitcases = attended (red_flag=0)"
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="Dataset",
        help="Path to Dataset folder (default: Dataset).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.3,
        help="Detection score threshold (default: 0.3).",
    )
    parser.add_argument(
        "--near-threshold-frac",
        type=float,
        default=ATTEND_MAX_GAP_FRAC,
        help=(
            "How close a person must be to a suitcase to count as attended "
            f"(default: {ATTEND_MAX_GAP_FRAC}, lower=stricter)."
        ),
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=50,
        help="Max detections per image to consider (default: 50).",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=0,
        help="Optional limit per class for quick tests (0 = no limit).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print progress every N images (default: 25, 0 disables).",
    )
    args = parser.parse_args()

    stats = evaluate_dataset(
        dataset_root=args.dataset_root,
        score_threshold=args.score_threshold,
        near_threshold_frac=args.near_threshold_frac,
        max_detections=args.max_detections,
        limit_per_class=args.limit_per_class,
        progress_every=args.progress_every,
    )

    print("=== Evaluation results ===")
    print(f"Total images: {stats.total}")
    print(f"Confusion matrix counts: TP={stats.tp} TN={stats.tn} FP={stats.fp} FN={stats.fn}")
    print(f"Accuracy:  {stats.accuracy():.4f}")
    print(f"Precision: {stats.precision():.4f}   (for red_flag=1)")
    print(f"Recall:    {stats.recall():.4f}   (for red_flag=1)")
    print(
        f"No bag detected (labels={','.join(DEFAULT_BAG_LABELS)}) over threshold: "
        f"{stats.no_suitcase_detected} / {stats.total}"
    )


if __name__ == "__main__":
    main()

