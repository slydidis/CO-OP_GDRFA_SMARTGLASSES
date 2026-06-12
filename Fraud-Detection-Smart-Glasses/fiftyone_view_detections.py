"""
Open the FiftyOne App on local images with COCO Faster R-CNN detections
(person + bag boxes). Bag boxes are tagged attended vs abandoned using the
same rules as detect_abandoned_bag_coco.py.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Optional, Tuple

import fiftyone as fo
import torch
from PIL import Image
from torchvision import transforms

from detect_abandoned_bag_coco import (
    ATTEND_MAX_GAP_FRAC,
    DEFAULT_BAG_LABELS,
    MAX_DETECTIONS,
    SCORE_THRESHOLD,
    classify_bags_attendance,
    load_model,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images_in_folder(folder: str) -> List[str]:
    paths: List[str] = []
    if not os.path.isdir(folder):
        return paths
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.splitext(name.lower())[1] in IMAGE_EXTS:
            paths.append(os.path.abspath(path))
    return paths


def gather_samples(
    dataset_root: str,
    folders: Optional[List[str]],
    limit_per_folder: int,
) -> List[Tuple[str, str]]:
    """(filepath, short_tag e.g. People_with_suitcases)."""
    if folders:
        rels = folders
    else:
        rels = ["People_with_suitcases", "Suitcase1"]

    out: List[Tuple[str, str]] = []
    for rel in rels:
        folder = os.path.join(dataset_root, rel)
        imgs = iter_images_in_folder(folder)
        if limit_per_folder > 0:
            imgs = imgs[:limit_per_folder]
        for p in imgs:
            out.append((p, rel))
    return out


def pixel_box_to_fo_bbox(
    x1: float, y1: float, x2: float, y2: float, w: int, h: int
) -> List[float]:
    """FiftyOne: relative [x, y, width, height] in [0, 1]."""
    return [
        x1 / w,
        y1 / h,
        max((x2 - x1) / w, 1e-6),
        max((y2 - y1) / h, 1e-6),
    ]


def build_detections_for_image(
    image_path: str,
    model: torch.nn.Module,
    categories: List[str],
) -> Tuple[fo.Detections, int]:
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    tensor = transforms.ToTensor()(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)[0]

    boxes = outputs["boxes"][:MAX_DETECTIONS]
    labels = outputs["labels"][:MAX_DETECTIONS]
    scores = outputs["scores"][:MAX_DETECTIONS]

    person_idx = categories.index("person")
    bag_indices: List[int] = []
    for name in DEFAULT_BAG_LABELS:
        if name in categories:
            bag_indices.append(categories.index(name))

    red_flag, bag_results = classify_bags_attendance(
        boxes,
        labels,
        scores,
        person_idx,
        bag_indices,
        (h, w, 3),
        SCORE_THRESHOLD,
        ATTEND_MAX_GAP_FRAC,
    )
    bag_map = dict(bag_results)

    det_list: List[fo.Detection] = []
    for box, label, score in zip(boxes, labels, scores):
        if score.item() < SCORE_THRESHOLD:
            continue
        li = label.item()
        x1, y1, x2, y2 = box.tolist()
        bb = pixel_box_to_fo_bbox(x1, y1, x2, y2, w, h)
        sc = float(score.item())

        if li == person_idx:
            det_list.append(
                fo.Detection(label="person", bounding_box=bb, confidence=sc)
            )
        elif li in bag_indices:
            key = tuple(box.int().tolist())
            attended = bag_map.get(key, False)
            coco_name = categories[li]
            tag = "attended" if attended else "abandoned"
            det_list.append(
                fo.Detection(
                    label=f"{coco_name} ({tag})",
                    bounding_box=bb,
                    confidence=sc,
                )
            )

    return fo.Detections(detections=det_list), red_flag


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Launch FiftyOne App with COCO detections (person + bags) on your images."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="Dataset",
        help="Root folder containing class subfolders (default: Dataset).",
    )
    parser.add_argument(
        "--folders",
        nargs="*",
        default=None,
        help=(
            "Subfolder names under dataset-root to include "
            "(default: People_with_suitcases Suitcase1)."
        ),
    )
    parser.add_argument(
        "--limit-per-folder",
        type=int,
        default=25,
        help="Max images per folder (default: 25; use 0 for all).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="bags_coco_fiftyone_view",
        help="FiftyOne dataset name (replaced if it already exists).",
    )
    args = parser.parse_args()

    limit = args.limit_per_folder if args.limit_per_folder > 0 else 10**9
    pairs = gather_samples(args.dataset_root, args.folders, limit)
    if not pairs:
        roots = args.folders or ["People_with_suitcases", "Suitcase1"]
        raise FileNotFoundError(
            f"No images found under {args.dataset_root} / {roots}. "
            "Check paths and image extensions."
        )

    print(f"Loading Faster R-CNN (first run may download weights)...")
    model, categories = load_model()

    if args.name in fo.list_datasets():
        fo.delete_dataset(args.name)

    dataset = fo.Dataset(args.name)
    print(f"Building FiftyOne dataset '{args.name}' with {len(pairs)} samples...")

    for filepath, folder_tag in pairs:
        dets, red_flag = build_detections_for_image(filepath, model, categories)
        sample = fo.Sample(filepath=filepath)
        sample["ground_truth_folder"] = fo.Classification(label=folder_tag)
        # Field name "detections" is picked up by the App as the default label layer.
        sample["detections"] = dets
        sample["detector_red_flag"] = red_flag
        dataset.add_sample(sample)

    dataset.compute_metadata()
    dataset.save()

    print(
        "Opening FiftyOne App in your browser. Detections are in field 'detections' "
        "(person + bag boxes; bags tagged attended/abandoned)."
    )
    session = fo.launch_app(dataset)
    session.wait()


if __name__ == "__main__":
    main()
