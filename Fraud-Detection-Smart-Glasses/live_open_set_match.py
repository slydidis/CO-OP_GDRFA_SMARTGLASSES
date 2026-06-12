"""
Live webcam: open-set face identification using a trained classifier on
ArcFace embeddings (Ahmed / Suspect2 / Unknown).

Instead of comparing cosine similarity against galleries and applying margin
thresholds (live_multi_identity_match.py), this script:

  1. Extracts the ArcFace embedding for each detected face.
  2. Feeds it through the trained MLP (open_set_classifier.pt).
  3. Smooths the per-class probabilities with EMA over time.
  4. Sticky-latches a known identity ONLY when:
       - argmax is a known class (not Unknown),
       - that class's probability >= --commit-threshold,
       - margin over runner-up >= --commit-margin,
       - face proximity is OK (FAR allowed only with --latch-allow-far),
       - the conditions hold for --latch-stable-frames consecutive frames.
  5. Doubt monitoring: once latched, if Unknown prob or another class beats
     the latched class by --doubt-margin for --doubt-seconds, a small
     "RE-VERIFY" badge appears (label is never flipped automatically).

Example:
  conda activate smartglasses-gpu
  cd Fraud-Detection-Smart-Glasses
  python live_open_set_match.py ^
    --classifier-path open_set_classifier.pt ^
    --camo-virtual-cam --backend msmf
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

import torch

from face_gallery_match_core import (
    build_face_analyzer,
    draw_face_hud,
    face_screen_fraction,
    proximity_band,
    threat_tier,
)
from live_face_gallery_match import (
    _bbox_iou,
    _frame_ok,
    _same_face_track,
    list_camera_indices,
    open_camera_resolving_camo,
    parse_source,
)
from live_multi_identity_match import (
    _draw_identity_breakdown,
    _draw_reverify_badge,
    identity_color_palette,
)
from open_set_classifier import load_classifier


UNKNOWN_LABEL = "Unknown"


def _resolve_classifier_path(path_str: str, script_dir: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = script_dir / p
    return p.resolve()


def _new_track(track_id: int, num_classes: int) -> Dict:
    return {
        "id": track_id,
        "probs_smooth": np.zeros(num_classes, dtype=np.float32),
        "ema_initialized": False,
        "candidate_idx": None,
        "latch_streak": 0,
        "latched_idx": None,
        "latched_since": None,
        "watch_since": None,
        "doubt_since": None,
        "last_seen_time": time.time(),
        "matched_this_frame": False,
        "bbox": None,
    }


def _draw_probability_breakdown(overlay, bbox, probs_smooth, label_names) -> None:
    """Per-class softmax probabilities below an Unknown face card."""
    x1, y1 = int(bbox[0]), int(bbox[1])
    x2, y2 = int(bbox[2]), int(bbox[3])
    h, w = overlay.shape[:2]
    text_lines = [
        f"{label_names[i]}: {float(probs_smooth[i]) * 100:.1f}%"
        for i in range(len(label_names))
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    pad = 4
    line_h = 16
    box_w = 0
    for line in text_lines:
        (tw, _), _ = cv2.getTextSize(line, font, scale, thickness)
        box_w = max(box_w, tw)
    box_w += pad * 2
    box_h = line_h * len(text_lines) + pad * 2
    bx = max(0, min(x1, w - box_w))
    by = y2 + 6
    if by + box_h > h:
        by = max(0, y1 - 6 - box_h)
    cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (40, 40, 40), -1)
    cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (180, 180, 180), 1)
    for i, line in enumerate(text_lines):
        cv2.putText(
            overlay,
            line,
            (bx + pad, by + pad + line_h - 4 + i * line_h),
            font,
            scale,
            (240, 240, 240),
            thickness,
            cv2.LINE_AA,
        )


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description=(
            "Open-set live face match driven by a trained MLP classifier on "
            "ArcFace embeddings (Ahmed / Suspect2 / Unknown)."
        )
    )
    parser.add_argument(
        "--classifier-path",
        type=str,
        default="open_set_classifier.pt",
        help="Path to trained classifier checkpoint (default: open_set_classifier.pt).",
    )
    parser.add_argument(
        "--commit-threshold",
        type=float,
        default=0.80,
        help="Min smoothed probability of a known class required to start latching (default: 0.80).",
    )
    parser.add_argument(
        "--commit-margin",
        type=float,
        default=0.20,
        help="Required gap between winning known class prob and runner-up (default: 0.20).",
    )
    parser.add_argument(
        "--latch-stable-frames",
        type=int,
        default=8,
        help="Consecutive frames meeting all commit conditions before lock-in (default: 8).",
    )
    parser.add_argument(
        "--latch-allow-far",
        action="store_true",
        help="Allow latching when face is FAR (default: only MID/NEAR may latch).",
    )
    parser.add_argument(
        "--track-timeout-seconds",
        type=float,
        default=2.5,
        help="Seconds a face track may go unseen before being dropped (default: 2.5).",
    )
    parser.add_argument(
        "--doubt-margin",
        type=float,
        default=0.20,
        help=(
            "If another class beats the latched class by this much in smoothed "
            "probability, raise doubt (default: 0.20)."
        ),
    )
    parser.add_argument(
        "--doubt-seconds",
        type=float,
        default=4.0,
        help="Seconds of doubt before HUD shows RE-VERIFY badge (label never flips) (default: 4.0).",
    )
    parser.add_argument(
        "--prob-ema-alpha",
        type=float,
        default=0.45,
        help="EMA smoothing for per-class probabilities in [0,1] (default: 0.45).",
    )
    parser.add_argument(
        "--unknown-watch-threshold",
        type=float,
        default=0.60,
        help=(
            "Unknown face turns yellow after a known class's smoothed prob "
            "stays above this without committing (default: 0.60)."
        ),
    )
    parser.add_argument(
        "--unknown-watch-seconds",
        type=float,
        default=7.0,
        help="Seconds Unknown must stay above watch threshold to go yellow (default: 7.0).",
    )
    parser.add_argument(
        "--near-frac",
        type=float,
        default=0.14,
        help="Face box / frame max-side >= this => NEAR (default: 0.14).",
    )
    parser.add_argument(
        "--far-frac",
        type=float,
        default=0.055,
        help="Below this => FAR (default: 0.055).",
    )
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--camera-probe-max", type=int, default=10)
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument(
        "--backend", type=str, choices=["auto", "msmf", "dshow"], default="auto"
    )
    parser.add_argument("--warmup-seconds", type=float, default=1.5)
    parser.add_argument("--camera-start-timeout", type=float, default=12.0)
    parser.add_argument("--no-camera-fallback", action="store_true")
    parser.add_argument("--camo-virtual-cam", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    if args.list_cameras:
        list_camera_indices(args.backend, max(1, int(args.camera_probe_max)))
        return

    try:
        import onnxruntime  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Missing dependency. Install with: pip install onnxruntime\n"
            f"Import error: {e}"
        ) from e

    classifier_path = _resolve_classifier_path(args.classifier_path, script_dir)
    if not classifier_path.is_file():
        raise SystemExit(
            f"Classifier checkpoint not found: {classifier_path}\n"
            "Train it first with: python train_open_set_classifier.py --unknown-dir <strangers_folder>"
        )

    device = "cuda" if (torch.cuda.is_available() and not args.no_gpu) else "cpu"
    print(f"Loading classifier from {classifier_path} (device={device})...")
    classifier, label_names = load_classifier(classifier_path, device=device)
    classifier.eval()
    print(f"  classes: {label_names}")

    if UNKNOWN_LABEL not in label_names:
        raise SystemExit(
            f"Classifier must contain an '{UNKNOWN_LABEL}' class; got {label_names}"
        )
    unknown_idx = label_names.index(UNKNOWN_LABEL)
    known_indices = [i for i, n in enumerate(label_names) if n != UNKNOWN_LABEL]
    known_label_indices_pretty = [label_names[i] for i in known_indices]
    print(f"  known identities (for latching): {known_label_indices_pretty}")
    print(f"  unknown class index: {unknown_idx}")

    print("Loading face ONNX models (first run may download buffalo_l + YuNet)...")
    app = build_face_analyzer(not args.no_gpu)

    palettes_full = identity_color_palette(len(label_names))

    source = parse_source(args.source)
    print("Waiting for camera (Windows may take several seconds)...")
    cap, backend_used, source_used = open_camera_resolving_camo(
        source,
        bool(args.camo_virtual_cam),
        args.backend,
        int(args.width),
        int(args.height),
        float(args.camera_start_timeout),
        allow_fallback=not args.no_camera_fallback,
    )
    args.backend = backend_used
    args.actual_source = source_used

    warmup_until = time.time() + max(0.0, float(args.warmup_seconds))
    while time.time() < warmup_until:
        ok, _ = cap.read()
        if not _frame_ok(ok, _):
            time.sleep(0.02)

    print("Open-set live match (classifier + sticky latch). Press 'q' to quit.")
    print(
        f"source={args.actual_source} backend={args.backend} "
        f"camo_virtual={args.camo_virtual_cam} "
        f"classes={label_names} "
        f"commit_thr={args.commit_threshold} commit_margin={args.commit_margin} "
        f"latch_stable={args.latch_stable_frames} latch_allow_far={args.latch_allow_far} "
        f"track_timeout={args.track_timeout_seconds} "
        f"doubt_margin={args.doubt_margin} doubt_secs={args.doubt_seconds} "
        f"ema={args.prob_ema_alpha} "
        f"watch_thr={args.unknown_watch_threshold} watch_secs={args.unknown_watch_seconds} "
        f"near_frac={args.near_frac} far_frac={args.far_frac} skip={args.skip_frames}"
    )

    try:
        _run_capture_loop(
            cap,
            app,
            classifier,
            label_names,
            known_indices,
            unknown_idx,
            palettes_full,
            device,
            args,
        )
    finally:
        cap.release()
        cv2.destroyAllWindows()


@torch.no_grad()
def _classify_batch(
    classifier, embeddings: List[np.ndarray], device: str
) -> np.ndarray:
    """List of (512,) -> (N, K) softmax probabilities."""
    if not embeddings:
        return np.zeros((0, 0), dtype=np.float32)
    x = torch.from_numpy(np.stack(embeddings, axis=0).astype(np.float32)).to(device)
    logits = classifier(x)
    probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
    return probs


def _run_capture_loop(
    cap,
    app,
    classifier,
    label_names: List[str],
    known_indices: List[int],
    unknown_idx: int,
    palettes_full: List[Dict[str, Tuple[int, int, int]]],
    device: str,
    args,
) -> None:
    frame_idx = 0
    fail_streak = 0
    alpha = float(np.clip(args.prob_ema_alpha, 0.0, 1.0))
    commit_thr = float(args.commit_threshold)
    commit_margin = float(args.commit_margin)
    latch_stable = max(1, int(args.latch_stable_frames))
    latch_allow_far = bool(args.latch_allow_far)
    track_timeout = max(0.1, float(args.track_timeout_seconds))
    doubt_margin = max(0.0, float(args.doubt_margin))
    doubt_secs = max(0.0, float(args.doubt_seconds))
    watch_thr = float(args.unknown_watch_threshold)
    watch_secs = max(0.0, float(args.unknown_watch_seconds))
    num_classes = len(label_names)

    tracks: List[Dict] = []
    next_track_id = 1
    last_faces_to_draw: List[Dict] = []

    while True:
        ok, frame = cap.read()
        if not _frame_ok(ok, frame):
            fail_streak += 1
            if fail_streak >= 45:
                print("Camera stopped delivering frames. Exiting.")
                break
            time.sleep(0.02)
            continue
        fail_streak = 0

        frame_idx += 1
        run_infer = (frame_idx % max(1, args.skip_frames)) == 0
        overlay = frame.copy()
        fh, fw = frame.shape[:2]
        now = time.time()

        if run_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = app.get(rgb)
            for t in tracks:
                t["matched_this_frame"] = False

            face_embs = [
                np.asarray(f.normed_embedding, dtype=np.float32) for f in faces
            ]
            probs_batch = _classify_batch(classifier, face_embs, device)

            face_states: List[Dict] = []
            for face_i, face in enumerate(faces):
                bbox = np.asarray(face.bbox, dtype=np.float32)
                probs = probs_batch[face_i]

                best_track = None
                best_iou = 0.0
                for t in tracks:
                    if t.get("matched_this_frame"):
                        continue
                    prev_bbox = t.get("bbox")
                    if prev_bbox is None:
                        continue
                    if not _same_face_track(prev_bbox, bbox, fw, fh):
                        continue
                    iou = _bbox_iou(prev_bbox, bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_track = t

                if best_track is None:
                    best_track = _new_track(next_track_id, num_classes)
                    next_track_id += 1
                    tracks.append(best_track)

                best_track["matched_this_frame"] = True
                best_track["bbox"] = bbox.copy()
                best_track["last_seen_time"] = now

                if not best_track["ema_initialized"]:
                    best_track["probs_smooth"] = probs.copy()
                    best_track["ema_initialized"] = True
                else:
                    best_track["probs_smooth"] = (
                        alpha * probs + (1 - alpha) * best_track["probs_smooth"]
                    )

                ps = best_track["probs_smooth"]

                order = np.argsort(-ps)
                top_idx = int(order[0])
                runner_idx = int(order[1]) if num_classes > 1 else top_idx
                top_val = float(ps[top_idx])
                runner_val = float(ps[runner_idx])
                margin = top_val - runner_val

                prox = proximity_band(
                    face_screen_fraction(bbox, (fh, fw)),
                    args.near_frac,
                    args.far_frac,
                )
                prox_ok_for_latch = latch_allow_far or prox in ("MID", "NEAR")

                top_is_known = top_idx != unknown_idx

                if best_track["latched_idx"] is None:
                    cond = (
                        top_is_known
                        and top_val >= commit_thr
                        and margin >= commit_margin
                        and prox_ok_for_latch
                    )
                    if cond:
                        if best_track["candidate_idx"] == top_idx:
                            best_track["latch_streak"] += 1
                        else:
                            best_track["candidate_idx"] = top_idx
                            best_track["latch_streak"] = 1
                        if best_track["latch_streak"] >= latch_stable:
                            best_track["latched_idx"] = top_idx
                            best_track["latched_since"] = now
                            best_track["doubt_since"] = None
                    else:
                        best_track["latch_streak"] = 0
                        best_track["candidate_idx"] = None
                else:
                    ci = best_track["latched_idx"]
                    others_max = float(
                        max(ps[i] for i in range(num_classes) if i != ci)
                    )
                    if (others_max - float(ps[ci])) >= doubt_margin:
                        if best_track.get("doubt_since") is None:
                            best_track["doubt_since"] = now
                    else:
                        best_track["doubt_since"] = None

                if best_track["latched_idx"] is None and top_is_known and top_val >= watch_thr:
                    if best_track.get("watch_since") is None:
                        best_track["watch_since"] = now
                else:
                    best_track["watch_since"] = None

                face_states.append(
                    {
                        "track": best_track,
                        "bbox": bbox,
                        "probs_smooth": ps,
                        "top_idx": top_idx,
                        "top_val": top_val,
                        "margin": margin,
                        "proximity": prox,
                    }
                )

            tracks = [
                t
                for t in tracks
                if (now - float(t.get("last_seen_time", 0.0))) <= track_timeout
            ]

            last_faces_to_draw = []
            for state in face_states:
                tr = state["track"]
                ci = tr["latched_idx"]
                if ci is not None:
                    name = label_names[ci]
                    pal = palettes_full[ci]
                    color = pal.get(state["proximity"], pal["MID"])
                    level, detail, _ = threat_tier(True, state["proximity"])
                    similarity_shown = float(state["probs_smooth"][ci])
                    doubt_since = tr.get("doubt_since")
                    show_reverify = (
                        doubt_since is not None
                        and (now - float(doubt_since)) >= doubt_secs
                    )
                    confirming = None
                else:
                    name = UNKNOWN_LABEL
                    color = (255, 255, 255)
                    level, detail = "NONE", ""
                    if state["top_idx"] != unknown_idx:
                        similarity_shown = state["top_val"]
                    else:
                        known_max = max(
                            float(state["probs_smooth"][i]) for i in known_indices
                        ) if known_indices else 0.0
                        similarity_shown = known_max
                    show_reverify = False
                    if (
                        tr.get("watch_since") is not None
                        and (now - float(tr["watch_since"])) >= watch_secs
                    ):
                        color = (0, 220, 255)
                    if tr["candidate_idx"] is not None and tr["latch_streak"] > 0:
                        confirming = (
                            min(tr["latch_streak"], latch_stable),
                            latch_stable,
                        )
                    else:
                        confirming = None
                last_faces_to_draw.append(
                    {
                        **state,
                        "identity": name,
                        "similarity": similarity_shown,
                        "threat_level": level,
                        "threat_detail": detail,
                        "tier_bgr": color,
                        "confirmed": ci is not None,
                        "confirming": confirming,
                        "show_reverify": show_reverify,
                    }
                )

        if last_faces_to_draw:
            last_faces_to_draw.sort(key=lambda s: s["confirmed"])
            for state in last_faces_to_draw:
                draw_face_hud(
                    overlay,
                    state["bbox"],
                    state["identity"],
                    state["similarity"],
                    commit_thr,
                    state["proximity"],
                    state["threat_level"],
                    state["threat_detail"],
                    state["tier_bgr"],
                    enrolled_confirmed=state["confirmed"],
                    confirming=None if state["confirmed"] else state["confirming"],
                    compact=not state["confirmed"],
                    box_override_bgr=state["tier_bgr"] if not state["confirmed"] else None,
                )
                if not state["confirmed"]:
                    _draw_probability_breakdown(
                        overlay, state["bbox"], state["probs_smooth"], label_names
                    )
                elif state.get("show_reverify"):
                    _draw_reverify_badge(overlay, state["bbox"])
        else:
            cv2.putText(
                overlay,
                "No face",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                2,
                cv2.LINE_AA,
            )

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

        cv2.imshow("Open-Set Face Match", overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        print("Error:", e)
        traceback.print_exc()
        try:
            input("Press Enter to exit...")
        except EOFError:
            pass
        raise SystemExit(1) from e
