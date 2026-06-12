import argparse
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCORE_THRESHOLD = 0.3
MAX_DETECTIONS = 50
DISPLAY_MAX_WIDTH = 1100
DEFAULT_BAG_LABELS = ("suitcase", "backpack", "handbag")
ATTEND_MAX_GAP_FRAC = 0.2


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
    """
    Distance between two axis-aligned boxes (0 if they overlap).
    Uses the minimum gap between rectangles.
    """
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
    """
    Bag-focused attendance rule:
    A bag is attended if its rectangle is within a small pixel gap
    from any person rectangle. This works better than center-based tests
    because people stand above/next-to the suitcase on the floor.
    """
    x1, y1, x2, y2 = bag_box.tolist()
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    threshold = near_threshold_frac * max(bw, bh)
    return rect_gap_distance(bag_box, person_box) <= threshold


def classify_bags_attendance(
    boxes,
    labels,
    scores,
    person_idx: int,
    bag_indices: List[int],
    image_shape,
    score_threshold: float,
    near_threshold_frac: float,
) -> Tuple[int, List[Tuple[Tuple[int, int, int, int], bool]]]:
    h, w = image_shape[:2]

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
        return 0, []

    results: List[Tuple[Tuple[int, int, int, int], bool]] = []
    red_flag = 0

    for bag_box in bag_boxes:
        is_attended = False
        for person_box in person_boxes:
            if is_person_near_bag(bag_box, person_box, near_threshold_frac):
                is_attended = True
                break

        x1, y1, x2, y2 = bag_box.int().tolist()
        results.append(((x1, y1, x2, y2), is_attended))

        if not is_attended:
            red_flag = 1

    return red_flag, results


def draw_raw_coco_detections(
    image_bgr,
    boxes,
    labels,
    scores,
    categories: List[str],
    person_idx: int,
    bag_indices: List[int],
    score_threshold: float,
) -> None:
    """Draw every person / bag COCO box so you always see what the detector found."""
    for box, label, score in zip(boxes, labels, scores):
        if score.item() < score_threshold:
            continue
        li = label.item()
        if li != person_idx and li not in bag_indices:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        name = categories[li]
        sc = float(score.item())
        if li == person_idx:
            color = (255, 178, 0)  # BGR: person
            tag = f"{name} {sc:.2f}"
        else:
            color = (255, 0, 255)  # BGR: raw bag
            tag = f"{name} {sc:.2f}"
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image_bgr,
            tag,
            (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_results(
    image_bgr,
    bag_results: List[Tuple[Tuple[int, int, int, int], bool]],
    red_flag: int,
):
    for (x1, y1, x2, y2), is_attended in bag_results:
        color = (0, 255, 0) if is_attended else (0, 0, 255)
        label = "attended" if is_attended else "abandoned"
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            image_bgr,
            label,
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    flag_text = f"RED FLAG: {red_flag}"
    flag_color = (0, 0, 255) if red_flag == 1 else (0, 255, 0)
    cv2.putText(
        image_bgr,
        flag_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        flag_color,
        2,
        cv2.LINE_AA,
    )

def resize_for_display(image_bgr):
    h, w = image_bgr.shape[:2]
    if w <= DISPLAY_MAX_WIDTH:
        return image_bgr
    scale = DISPLAY_MAX_WIDTH / float(w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def show_detection_preview(image_bgr, source_image_path: str) -> None:
    """
    Try cv2.imshow; if OpenCV was built without GUI (e.g. opencv-python-headless),
    save a JPEG next to the source file and open it with the default viewer on Windows.
    """
    display = resize_for_display(image_bgr)
    try:
        cv2.imshow("Abandoned bag detection", display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    except cv2.error:
        pass

    src_dir = os.path.dirname(os.path.abspath(source_image_path))
    base = os.path.splitext(os.path.basename(source_image_path))[0]
    out_path = os.path.join(src_dir, f"{base}_bag_detection_preview.jpg")
    if not cv2.imwrite(out_path, display):
        out_path = os.path.join(
            os.environ.get("TEMP", os.getcwd()),
            f"{base}_bag_detection_preview.jpg",
        )
        cv2.imwrite(out_path, display)

    print(
        "\nOpenCV has no GUI in this Python (common with opencv-python-headless). "
        "Saved preview image to:"
    )
    print(f"  {out_path}")
    print(
        "Tip: for live windows, run: pip uninstall opencv-python-headless -y && pip install opencv-python"
    )
    if os.name == "nt":
        os.startfile(out_path)  # type: ignore[attr-defined]


def load_pil_rgb_and_bgr(image_path: str) -> Tuple[Image.Image, np.ndarray]:
    """
    Same pixels for model and drawing. Applies EXIF orientation so boxes line up
    (cv2.imread alone does not).
    """
    pil = Image.open(image_path).convert("RGB")
    try:
        pil = ImageOps.exif_transpose(pil)
    except Exception:
        pass
    rgb = np.asarray(pil)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return pil, bgr


def run_on_image(
    image_path: str,
    score_threshold: Optional[float] = None,
    near_threshold_frac: Optional[float] = None,
):
    thr = float(SCORE_THRESHOLD if score_threshold is None else score_threshold)
    near_thr = float(
        ATTEND_MAX_GAP_FRAC if near_threshold_frac is None else near_threshold_frac
    )
    model, categories = load_model()

    person_idx = categories.index("person")

    bag_indices: List[int] = []
    for name in DEFAULT_BAG_LABELS:
        if name in categories:
            bag_indices.append(categories.index(name))
    if not bag_indices:
        raise RuntimeError(
            f"COCO categories missing all bag labels: {DEFAULT_BAG_LABELS}"
        )

    pil_rgb, image_bgr = load_pil_rgb_and_bgr(image_path)
    input_tensor = transforms.ToTensor()(pil_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)[0]

    boxes = outputs["boxes"][:MAX_DETECTIONS]
    labels = outputs["labels"][:MAX_DETECTIONS]
    scores = outputs["scores"][:MAX_DETECTIONS]

    person_count = 0
    bag_count = 0
    for label, score in zip(labels, scores):
        if score.item() < thr:
            continue
        if label.item() == person_idx:
            person_count += 1
        elif label.item() in bag_indices:
            bag_count += 1

    red_flag, bag_results = classify_bags_attendance(
        boxes,
        labels,
        scores,
        person_idx,
        bag_indices,
        image_bgr.shape,
        thr,
        near_thr,
    )

    print(
        f"Detections over threshold={thr}, near_threshold_frac={near_thr}: "
        f"persons={person_count}, bags={bag_count} "
        f"(labels={','.join(DEFAULT_BAG_LABELS)})"
    )
    if bag_count == 0:
        print(
            "Warning: no bag class detected above threshold — only raw COCO boxes "
            "(if any persons) will be drawn; try --score-threshold 0.15"
        )
    print(f"Binary output (red flag): {red_flag}")
    for idx, ((x1, y1, x2, y2), is_attended) in enumerate(bag_results, start=1):
        state = "attended" if is_attended else "abandoned"
        print(f"Bag {idx}: {state}, box=({x1}, {y1}, {x2}, {y2})")

    draw_raw_coco_detections(
        image_bgr,
        boxes,
        labels,
        scores,
        categories,
        person_idx,
        bag_indices,
        thr,
    )
    draw_results(image_bgr, bag_results, red_flag)
    show_detection_preview(image_bgr, image_path)


def resolve_image_path(raw_path: str) -> str:
    """
    Normalize path. If the file is missing under <workspace>/Dataset/..., try
    <workspace>/Fraud-Detection-Smart-Glasses/Dataset/... (common mistake).
    """
    path = os.path.normpath(
        os.path.abspath(os.path.expandvars(os.path.expanduser(raw_path.strip().strip('"'))))
    )
    if os.path.isfile(path):
        return path

    fds_root = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(fds_root)
    dataset_at_workspace = os.path.join(workspace_root, "Dataset")
    prefix = dataset_at_workspace + os.sep
    if path.lower().startswith(prefix.lower()):
        rel = os.path.relpath(path, dataset_at_workspace)
        alt = os.path.join(fds_root, "Dataset", rel)
        if os.path.isfile(alt):
            print(f"Using image under project folder:\n  {alt}")
            return alt

    raise FileNotFoundError(
        f"Image not found:\n  {path}\n\n"
        f"If your pictures live in the repo, they are usually here:\n"
        f"  {os.path.join(fds_root, 'Dataset', 'suitcase', '<filename>')}\n"
        f"Example:\n"
        f'  python detect_abandoned_bag_coco.py "{os.path.join(fds_root, "Dataset", "suitcase", "Suitcase1.jpg")}"'
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Detect suitcases and persons using a pre-trained COCO model "
            "and decide if any bag is abandoned (no person nearby)."
        )
    )
    parser.add_argument("image_path", type=str, help="Path to the image.")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=SCORE_THRESHOLD,
        help=f"Min detection confidence (default: {SCORE_THRESHOLD}). Lower to draw more boxes.",
    )
    parser.add_argument(
        "--near-threshold-frac",
        type=float,
        default=ATTEND_MAX_GAP_FRAC,
        help=(
            "How close a person must be to a bag to count as attended "
            f"(default: {ATTEND_MAX_GAP_FRAC}). Lower = stricter."
        ),
    )
    args = parser.parse_args()

    run_on_image(
        resolve_image_path(args.image_path),
        args.score_threshold,
        args.near_threshold_frac,
    )


if __name__ == "__main__":
    main()

