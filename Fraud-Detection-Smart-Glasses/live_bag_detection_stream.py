import argparse
import time
from typing import List, Union

import cv2
import torch

from detect_abandoned_bag_coco import (
    ATTEND_MAX_GAP_FRAC,
    DEFAULT_BAG_LABELS,
    MAX_DETECTIONS,
    SCORE_THRESHOLD,
    classify_bags_attendance,
    draw_raw_coco_detections,
    draw_results,
    load_model,
)


def parse_source(value: str) -> Union[int, str]:
    # "0" -> webcam index 0, otherwise treat as URL/path
    try:
        return int(value)
    except ValueError:
        return value


def _backend_flag(name: str) -> int:
    n = name.lower()
    if n == "msmf":
        return cv2.CAP_MSMF
    if n == "dshow":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Live abandoned-bag detection from webcam or network stream. "
            "Red flag=1 if any detected bag is not near a person."
        )
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help=(
            "Video source: webcam index like 0/1 or stream URL "
            "(rtsp/http/webrtc bridge). Default: 0"
        ),
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=SCORE_THRESHOLD,
        help=f"Detection confidence threshold (default: {SCORE_THRESHOLD}).",
    )
    parser.add_argument(
        "--near-threshold-frac",
        type=float,
        default=ATTEND_MAX_GAP_FRAC,
        help=(
            "How close person must be to bag to count as attended "
            f"(default: {ATTEND_MAX_GAP_FRAC}, lower=stricter)."
        ),
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=1,
        help="Run inference every Nth frame (default: 1). Increase for better FPS.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=960,
        help="Requested capture width (default: 960).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=540,
        help="Requested capture height (default: 540).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "msmf", "dshow"],
        default="auto",
        help="Capture backend (default: auto). For Camo, try --backend msmf.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=1.5,
        help="Drop frames for this many seconds before inference (default: 1.5).",
    )
    args = parser.parse_args()

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source, _backend_flag(args.backend))
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open source: {args.source}. "
            "If using iPhone stream, verify URL/app/network first."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    model, categories = load_model()
    person_idx = categories.index("person")
    bag_indices: List[int] = [
        categories.index(name) for name in DEFAULT_BAG_LABELS if name in categories
    ]
    if not bag_indices:
        raise RuntimeError(f"COCO categories missing bag labels: {DEFAULT_BAG_LABELS}")

    frame_idx = 0
    last_overlay = None

    print("Live started. Press 'q' to quit.")
    print(
        f"source={args.source} score_threshold={args.score_threshold} "
        f"near_threshold_frac={args.near_threshold_frac} skip_frames={args.skip_frames} "
        f"backend={args.backend}"
    )

    # Some virtual cameras (Camo/DroidCam) need warmup to avoid gray/blank first frames
    warmup_until = time.time() + max(0.0, float(args.warmup_seconds))
    while time.time() < warmup_until:
        ok, _ = cap.read()
        if not ok:
            break

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        frame_idx += 1
        run_infer = (frame_idx % max(1, args.skip_frames)) == 0 or last_overlay is None

        if run_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            tensor = tensor.unsqueeze(0).to(
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )

            with torch.no_grad():
                outputs = model(tensor)[0]

            boxes = outputs["boxes"][:MAX_DETECTIONS]
            labels = outputs["labels"][:MAX_DETECTIONS]
            scores = outputs["scores"][:MAX_DETECTIONS]

            red_flag, bag_results = classify_bags_attendance(
                boxes,
                labels,
                scores,
                person_idx,
                bag_indices,
                frame.shape,
                float(args.score_threshold),
                float(args.near_threshold_frac),
            )

            overlay = frame.copy()
            draw_raw_coco_detections(
                overlay,
                boxes,
                labels,
                scores,
                categories,
                person_idx,
                bag_indices,
                float(args.score_threshold),
            )
            draw_results(overlay, bag_results, red_flag)
            cv2.putText(
                overlay,
                "Press q to quit",
                (10, overlay.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            last_overlay = overlay

        cv2.imshow("Live Abandoned Bag Detection", last_overlay if last_overlay is not None else frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
