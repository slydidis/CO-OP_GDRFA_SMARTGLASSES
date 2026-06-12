"""
Live webcam: three-binary-verifier open-set identification (Ahmed / Suspect2 / Suspect3 / Unknown).

Conflict rules: if two or more verifiers score high or scores are within margin, label stays
Unknown (no winner-takes-all). Strangers trained from violator_gallery/lfw-deepfunneled.

Uses a multi-state confirmation machine (not winner-takes-all):
  UNKNOWN → CANDIDATE_* → CONFIRMED_* ↔ REVERIFY

Example:
  python live_verifier_match.py --camo-virtual-cam --backend msmf
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from binary_verifier import load_binary_verifier, predict_yes_probabilities_batch
from face_gallery_match_core import (
    _blend_rect_bgr,
    _put_text_line,
    build_face_analyzer,
    face_screen_fraction,
    proximity_band,
    threat_tier,
)
from live_face_gallery_match import (
    _bbox_iou,
    _frame_ok,
    _same_face_track,
    configure_camera_max_resolution,
    list_camera_indices,
    open_camera_resolving_camo,
    parse_source,
)
from live_multi_identity_match import _draw_reverify_badge
from verifier_state_machine import (
    VerifierStateConfig,
    hud_from_verifier_state,
    new_verifier_track_state,
    update_verifier_track_state,
)

UNKNOWN_LABEL = "Unknown"
NAME_TO_IDX = {"Ahmed": 0, "Suspect2": 1, "Suspect3": 2}
DISPLAY_NAME = {"Ahmed": "Ahmed", "Suspect2": "John", "Suspect3": "Ali"}
# Enrolled proximity colors (BGR): close=red, medium=orange, far=yellow
ENROLLED_TIER_BGR = {
    "NEAR": (0, 0, 255),
    "MID": (0, 140, 255),
    "FAR": (0, 255, 255),
}
STRANGER_BOX_BGR = (0, 255, 0)
WINDOW_TITLE = "Verifier Open-Set Match"


def _resolve_path(path_str: str, script_dir: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = script_dir / p
    return p.resolve()


def _new_track(track_id: int) -> Dict:
    return {
        "id": track_id,
        "ahmed_yes_smooth": 0.0,
        "suspect2_yes_smooth": 0.0,
        "suspect3_yes_smooth": 0.0,
        "ema_initialized": False,
        "last_seen_time": time.time(),
        "matched_this_frame": False,
        "bbox": None,
        **new_verifier_track_state(),
    }


def _tier_bgr(proximity: str) -> Tuple[int, int, int]:
    return ENROLLED_TIER_BGR.get(proximity, ENROLLED_TIER_BGR["MID"])


def _draw_stranger_box(frame: np.ndarray, bbox) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), STRANGER_BOX_BGR, 2)


def _draw_confirmed_suspect_hud(
    frame: np.ndarray,
    bbox,
    suspect_display: str,
    similarity: float,
    threat_level: str,
    tier_bgr: Tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), tier_bgr, 2)

    conf_pct = max(0.0, min(100.0, float(similarity) * 100.0))
    lines = [
        f"Suspect: {suspect_display}",
        f"Confidence score: {conf_pct:.1f}%",
        f"Threat level: {threat_level}",
    ]
    font_scale = 0.58
    line_h = 22
    pad = 10
    max_w = (
        max(int(cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)[0][0]) for s in lines)
        + pad * 2
    )
    panel_h = line_h * len(lines) + pad * 2
    px = max(8, x1)
    py = y1 - panel_h - 8 if (y1 - panel_h - 8) > 8 else min(h - panel_h - 8, y2 + 8)
    max_w = min(max(max_w, 220), w - px - 8)
    _blend_rect_bgr(frame, px, py, max_w, panel_h, (24, 24, 28), 0.72)
    cv2.rectangle(frame, (px, py), (px + max_w, py + panel_h), tier_bgr, 1, cv2.LINE_AA)
    y_text = py + pad + 16
    for line in lines:
        _put_text_line(frame, line, (px + pad, y_text), font_scale, (245, 245, 248), 1)
        y_text += line_h


def _build_state_config(args) -> VerifierStateConfig:
    return VerifierStateConfig(
        fast_high=float(args.fast_high),
        fast_confirm_frames=max(1, int(args.fast_confirm_frames)),
        clear_margin=float(args.clear_margin),
        slow_low=float(args.slow_low),
        slow_high=float(args.slow_high),
        slow_confirm_seconds=float(args.slow_confirm_seconds),
        keep_min=float(args.keep_min),
        reverify_below=float(args.reverify_below),
        reverify_seconds=float(args.reverify_seconds),
        conflict_high=float(args.conflict_high),
        collapse_below=float(args.collapse_below),
        collapse_seconds=float(args.collapse_seconds),
        takeover_high=float(args.takeover_high),
        takeover_seconds=float(args.takeover_seconds),
        instability_delta=float(args.instability_delta),
        instability_frames=max(1, int(args.instability_frames)),
    )


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Live three-verifier open-set match with multi-state confirmation."
    )
    parser.add_argument("--ahmed-verifier", type=str, default="ahmed_verifier.pt")
    parser.add_argument("--suspect2-verifier", type=str, default="suspect2_verifier.pt")
    parser.add_argument("--suspect3-verifier", type=str, default="suspect3_verifier.pt")
    parser.add_argument("--fast-high", type=float, default=0.90)
    parser.add_argument("--fast-confirm-frames", type=int, default=4)
    parser.add_argument("--slow-low", type=float, default=0.87)
    parser.add_argument("--slow-high", type=float, default=0.90)
    parser.add_argument("--slow-confirm-seconds", type=float, default=2.5)
    parser.add_argument("--clear-margin", type=float, default=0.08)
    parser.add_argument("--keep-min", type=float, default=0.86)
    parser.add_argument("--reverify-below", type=float, default=0.85)
    parser.add_argument("--reverify-seconds", type=float, default=6.0)
    parser.add_argument("--conflict-high", type=float, default=0.90)
    parser.add_argument("--collapse-below", type=float, default=0.75)
    parser.add_argument("--collapse-seconds", type=float, default=2.0)
    parser.add_argument("--takeover-high", type=float, default=0.90)
    parser.add_argument("--takeover-seconds", type=float, default=6.0)
    parser.add_argument("--instability-delta", type=float, default=0.14)
    parser.add_argument("--instability-frames", type=int, default=4)
    parser.add_argument("--latch-allow-far", action="store_true")
    parser.add_argument("--track-timeout-seconds", type=float, default=2.5)
    parser.add_argument("--yes-ema-alpha", type=float, default=0.45)
    parser.add_argument(
        "--near-frac",
        type=float,
        default=0.14,
        help="Face box / frame >= this => NEAR / red / HIGH (default: 0.14).",
    )
    parser.add_argument(
        "--far-frac",
        type=float,
        default=0.09,
        help="Face box / frame <= this => FAR / yellow / LOW (default: 0.09).",
    )
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--camera-probe-max", type=int, default=10)
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument(
        "--width",
        type=int,
        default=0,
        help="Capture width (0 = use highest camera resolution).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=0,
        help="Capture height (0 = use highest camera resolution).",
    )
    parser.add_argument("--backend", type=str, choices=["auto", "msmf", "dshow"], default="auto")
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
        raise SystemExit(f"Missing onnxruntime: {e}") from e

    device = "cuda" if (torch.cuda.is_available() and not args.no_gpu) else "cpu"
    if device == "cuda":
        print(f"PyTorch CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("PyTorch: CPU (use smartglasses-gpu env and omit --no-gpu for RTX 4060)")

    import onnxruntime as ort

    ort_providers = ort.get_available_providers()
    print(f"ONNX Runtime {ort.__version__}: {ort_providers}")
    if not args.no_gpu and "CUDAExecutionProvider" not in ort_providers:
        print(
            "Tip: pip install onnxruntime-gpu in smartglasses-gpu for ArcFace/YuNet on NVIDIA "
            "(CPU onnxruntime only uses GPU for PyTorch verifiers)."
        )

    ahmed_v, ah_thr, _ = load_binary_verifier(
        _resolve_path(args.ahmed_verifier, script_dir), device=device
    )
    s2_v, s2_thr, _ = load_binary_verifier(
        _resolve_path(args.suspect2_verifier, script_dir), device=device
    )
    s3_v, s3_thr, _ = load_binary_verifier(
        _resolve_path(args.suspect3_verifier, script_dir), device=device
    )
    state_cfg = _build_state_config(args)

    print(
        f"Verifier checkpoints: Ahmed thr={ah_thr:.2f}  "
        f"Suspect2 thr={s2_thr:.2f}  Suspect3 thr={s3_thr:.2f}"
    )
    print(
        f"State machine: fast>={state_cfg.fast_high} ({state_cfg.fast_confirm_frames}f) "
        f"slow=[{state_cfg.slow_low},{state_cfg.slow_high}) {state_cfg.slow_confirm_seconds}s "
        f"keep>={state_cfg.keep_min} reverify<{state_cfg.reverify_below} for {state_cfg.reverify_seconds}s"
    )

    print("Loading face ONNX models...")
    app = build_face_analyzer(not args.no_gpu)
    print(f"Face pipeline: {app.runtime_summary()}")
    source = parse_source(args.source)
    use_max_res = int(args.width) <= 0 or int(args.height) <= 0
    open_w = 1920 if use_max_res else int(args.width)
    open_h = 1080 if use_max_res else int(args.height)
    cap, backend_used, source_used = open_camera_resolving_camo(
        source,
        bool(args.camo_virtual_cam),
        args.backend,
        open_w,
        open_h,
        float(args.camera_start_timeout),
        allow_fallback=not args.no_camera_fallback,
    )
    args.backend = backend_used
    args.actual_source = source_used
    if use_max_res:
        cam_w, cam_h = configure_camera_max_resolution(cap)
        print(f"Camera resolution (max): {cam_w}x{cam_h}")
    else:
        cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera resolution: {cam_w}x{cam_h}")

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    warmup_until = time.time() + max(0.0, float(args.warmup_seconds))
    while time.time() < warmup_until:
        ok, _ = cap.read()
        if not _frame_ok(ok, _):
            time.sleep(0.02)

    print("Three-verifier live match (multi-state). Press 'q' to quit.")
    print(
        f"source={args.actual_source} backend={args.backend} camo={args.camo_virtual_cam}"
    )

    try:
        _run_loop(cap, app, ahmed_v, s2_v, s3_v, device, args, state_cfg)
    finally:
        cap.release()
        cv2.destroyAllWindows()


@torch.no_grad()
def _yes_batch(
    ahmed_v, s2_v, s3_v, embeddings: List[np.ndarray], device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not embeddings:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    stack = np.stack(embeddings, axis=0).astype(np.float32)
    return (
        predict_yes_probabilities_batch(ahmed_v, stack, device=device),
        predict_yes_probabilities_batch(s2_v, stack, device=device),
        predict_yes_probabilities_batch(s3_v, stack, device=device),
    )


def _run_loop(cap, app, ahmed_v, s2_v, s3_v, device, args, state_cfg: VerifierStateConfig) -> None:
    alpha = float(np.clip(args.yes_ema_alpha, 0.0, 1.0))
    latch_allow_far = bool(args.latch_allow_far)
    track_timeout = max(0.1, float(args.track_timeout_seconds))

    tracks: List[Dict] = []
    next_id = 1
    last_draw: List[Dict] = []
    frame_idx = 0
    fail_streak = 0
    window_sized = False

    while True:
        ok, frame = cap.read()
        if not _frame_ok(ok, frame):
            fail_streak += 1
            if fail_streak >= 45:
                break
            time.sleep(0.02)
            continue
        fail_streak = 0
        frame_idx += 1
        run_infer = (frame_idx % max(1, args.skip_frames)) == 0
        overlay = frame.copy()
        fh, fw = frame.shape[:2]
        if not window_sized:
            cv2.resizeWindow(WINDOW_TITLE, fw, fh)
            window_sized = True
        now = time.time()

        if run_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = app.get(rgb)
            for t in tracks:
                t["matched_this_frame"] = False

            embs = [np.asarray(f.normed_embedding, dtype=np.float32) for f in faces]
            ah_batch, s2_batch, s3_batch = _yes_batch(ahmed_v, s2_v, s3_v, embs, device)
            states: List[Dict] = []

            for i, face in enumerate(faces):
                bbox = np.asarray(face.bbox, dtype=np.float32)
                best_track: Optional[Dict] = None
                best_iou = 0.0
                for t in tracks:
                    if t.get("matched_this_frame"):
                        continue
                    pb = t.get("bbox")
                    if pb is None or not _same_face_track(pb, bbox, fw, fh):
                        continue
                    iou = _bbox_iou(pb, bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_track = t

                if best_track is None:
                    best_track = _new_track(next_id)
                    next_id += 1
                    tracks.append(best_track)

                best_track["matched_this_frame"] = True
                best_track["bbox"] = bbox.copy()
                best_track["last_seen_time"] = now

                ay = float(ah_batch[i])
                sy = float(s2_batch[i])
                s3y = float(s3_batch[i])
                if not best_track["ema_initialized"]:
                    best_track["ahmed_yes_smooth"] = ay
                    best_track["suspect2_yes_smooth"] = sy
                    best_track["suspect3_yes_smooth"] = s3y
                    best_track["ema_initialized"] = True
                else:
                    best_track["ahmed_yes_smooth"] = (
                        alpha * ay + (1 - alpha) * best_track["ahmed_yes_smooth"]
                    )
                    best_track["suspect2_yes_smooth"] = (
                        alpha * sy + (1 - alpha) * best_track["suspect2_yes_smooth"]
                    )
                    best_track["suspect3_yes_smooth"] = (
                        alpha * s3y + (1 - alpha) * best_track["suspect3_yes_smooth"]
                    )

                ay_s = float(best_track["ahmed_yes_smooth"])
                sy_s = float(best_track["suspect2_yes_smooth"])
                s3y_s = float(best_track["suspect3_yes_smooth"])

                prox = proximity_band(
                    face_screen_fraction(bbox, (fh, fw)),
                    args.near_frac,
                    args.far_frac,
                )
                prox_ok = latch_allow_far or prox in ("MID", "NEAR")
                confirmed_state = str(best_track.get("state", "UNKNOWN")).startswith("CONFIRMED")
                prox_ok_for_confirm = (
                    prox_ok or confirmed_state or best_track.get("state") == "REVERIFY"
                )

                update_verifier_track_state(
                    best_track,
                    ay_s,
                    sy_s,
                    s3y_s,
                    now,
                    state_cfg,
                    prox_ok_for_new_confirm=prox_ok_for_confirm,
                )

                hud = hud_from_verifier_state(
                    best_track, ay_s, sy_s, s3y_s, state_cfg, now=now
                )
                states.append(
                    {
                        "track": best_track,
                        "bbox": bbox,
                        "ahmed_yes": ay_s,
                        "suspect2_yes": sy_s,
                        "suspect3_yes": s3y_s,
                        "proximity": prox,
                        **hud,
                    }
                )

            tracks = [
                t
                for t in tracks
                if (now - float(t.get("last_seen_time", 0.0))) <= track_timeout
            ]

            last_draw = []
            for st in states:
                name = st["identity"]
                confirmed = st["confirmed"]
                if confirmed and name in DISPLAY_NAME:
                    level, detail, _ = threat_tier(True, st["proximity"])
                    tier = _tier_bgr(st["proximity"])
                else:
                    level, detail = "NONE", ""
                    tier = STRANGER_BOX_BGR

                last_draw.append(
                    {
                        **st,
                        "threat_level": level,
                        "threat_detail": detail,
                        "tier_bgr": tier,
                    }
                )

        if last_draw:
            last_draw.sort(key=lambda s: s["confirmed"])
            for st in last_draw:
                name = st["identity"]
                if st["confirmed"] and name in DISPLAY_NAME:
                    _draw_confirmed_suspect_hud(
                        overlay,
                        st["bbox"],
                        DISPLAY_NAME[name],
                        st["similarity"],
                        st["threat_level"],
                        st["tier_bgr"],
                    )
                    if st.get("show_reverify"):
                        _draw_reverify_badge(overlay, st["bbox"])
                else:
                    _draw_stranger_box(overlay, st["bbox"])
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
            "Press q to quit | verifier state machine",
            (10, overlay.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_TITLE, overlay)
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
