import argparse
import os
from typing import List, Optional, Tuple

import cv2
import torch
from PIL import Image
from torchvision import models, transforms


MODEL_PATH = "bag_attendance_resnet18.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model() -> Tuple[torch.nn.Module, list]:
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model file '{MODEL_PATH}' not found. "
            "Run train_bag_classifier.py first."
        )

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(in_features, 256),
        torch.nn.ReLU(inplace=True),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(256, 2),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    classes = checkpoint.get("classes", ["attended", "abandoned"])
    return model, classes


def get_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def predict_with_model(
    model: torch.nn.Module,
    classes: list,
    transform,
    image_path: str,
) -> Tuple[int, str, float]:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file '{image_path}' not found.")

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    pred_class = classes[pred_idx.item()]
    red_flag = 1 if pred_class == "abandoned" else 0
    return red_flag, pred_class, conf.item()


def predict_image(image_path: str) -> Tuple[int, str, float]:
    model, classes = load_model()
    transform = get_transform()
    return predict_with_model(model, classes, transform, image_path)


def _list_images(folder: str, limit: int) -> List[str]:
    if not os.path.isdir(folder):
        return []
    out: List[str] = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.splitext(name.lower())[1] in IMAGE_EXTS:
            out.append(path)
        if len(out) >= limit:
            break
    return out


def draw_classifier_overlay(
    bgr,
    pred_class: str,
    confidence: float,
    red_flag: int,
    subtitle: Optional[str] = None,
):
    """Green band = attended (safe); red band = abandoned (red flag)."""
    h, w = bgr.shape[:2]
    band_h = 56
    color = (0, 200, 0) if red_flag == 0 else (0, 0, 255)
    banner = bgr.copy()
    cv2.rectangle(banner, (0, 0), (w, band_h), color, thickness=-1)
    line1 = f"{pred_class.upper()}  conf={confidence:.2f}  RED_FLAG={red_flag}"
    line2 = (
        "GREEN = attended (People_with_suitcases)"
        if red_flag == 0
        else "RED = abandoned / alert (Suitcase1)"
    )
    cv2.putText(
        banner,
        line1,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        line2,
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out = banner
    if subtitle:
        y0 = h + 4
        pad = 28
        canvas = cv2.copyMakeBorder(
            out, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40)
        )
        cv2.putText(
            canvas,
            subtitle,
            (10, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        out = canvas
    return out


def resize_for_display(bgr, max_w: int = 1100):
    h, w = bgr.shape[:2]
    if w <= max_w:
        return bgr
    scale = max_w / float(w)
    return cv2.resize(
        bgr,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


def show_prediction(image_path: str, model, classes, transform) -> None:
    red_flag, pred_class, conf = predict_with_model(
        model, classes, transform, image_path
    )
    print(f"{image_path}")
    print(f"  Predicted: {pred_class} (confidence {conf:.3f}), red_flag={red_flag}")

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"OpenCV could not read: {image_path}")

    folder_hint = os.path.basename(os.path.dirname(image_path))
    sub = f"Folder: {folder_hint} (training label hint)"
    vis = draw_classifier_overlay(bgr, pred_class, conf, red_flag, subtitle=sub)
    cv2.imshow("Bag classifier (ResNet18)", resize_for_display(vis))
    print("  Press any key in the image window to close, or wait if stacked with demo.")
    cv2.waitKey(0)


def run_demo(dataset_root: str, per_class: int, model, classes, transform) -> None:
    attended_dir = os.path.join(dataset_root, "People_with_suitcases")
    abandoned_dir = os.path.join(dataset_root, "Suitcase1")
    sequence: List[Tuple[str, str]] = []
    for p in _list_images(attended_dir, per_class):
        sequence.append((p, "expected: attended (green)"))
    for p in _list_images(abandoned_dir, per_class):
        sequence.append((p, "expected: abandoned / red flag"))

    if not sequence:
        raise FileNotFoundError(
            f"No images found under {attended_dir} or {abandoned_dir}"
        )

    print(f"Demo: {len(sequence)} images (q or Esc to quit early).")
    for path, hint in sequence:
        red_flag, pred_class, conf = predict_with_model(
            model, classes, transform, path
        )
        print(f"\n{path}\n  {hint}\n  -> {pred_class} conf={conf:.3f} red_flag={red_flag}")

        bgr = cv2.imread(path)
        if bgr is None:
            continue
        vis = draw_classifier_overlay(
            bgr, pred_class, conf, red_flag, subtitle=f"{hint} | {os.path.basename(path)}"
        )
        cv2.imshow("Bag classifier (ResNet18) demo", resize_for_display(vis))
        key = cv2.waitKey(0) & 0xFF
        if key in (27, ord("q")):
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the trained bag classifier on image(s). "
            "Use --show for one image, or --demo to step through sample dataset folders."
        )
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Path to a single image (omit if using --demo).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open a window with green/red banner for a single image.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Show predictions on sample images from Dataset/People_with_suitcases and Dataset/Suitcase1.",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="Dataset",
        help="Root folder for --demo (default: Dataset).",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=6,
        help="Max images per folder to show in --demo (default: 6).",
    )
    args = parser.parse_args()

    if args.demo:
        model, classes = load_model()
        transform = get_transform()
        run_demo(args.dataset_root, args.per_class, model, classes, transform)
        return

    if not args.image_path:
        parser.error("Provide image_path or use --demo.")

    if args.show:
        model, classes = load_model()
        transform = get_transform()
        show_prediction(args.image_path, model, classes, transform)
        cv2.destroyAllWindows()
    else:
        red_flag, pred_class, confidence = predict_image(args.image_path)
        print(f"Predicted class: {pred_class} (confidence {confidence:.3f})")
        print(f"Binary output (red flag): {red_flag}")


if __name__ == "__main__":
    main()
