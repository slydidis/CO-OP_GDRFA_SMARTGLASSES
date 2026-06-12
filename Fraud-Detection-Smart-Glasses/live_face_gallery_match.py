"""
Live webcam/stream: match largest face to a single enrolled gallery folder (v1: e.g. Ahmed).

Does not modify the abandoned-bag pipeline. Requires: onnxruntime, opencv-python
with FaceDetectorYN (YuNet). First run downloads YuNet + ArcFace ONNX weights.

Example (built-in webcam):
  conda activate smartglasses-gpu
  cd Fraud-Detection-Smart-Glasses
  python verify_face_gallery_setup.py --gallery-dir violator_gallery/Ahmed
  python live_face_gallery_match.py --gallery-dir violator_gallery/Ahmed --identity-name Ahmed

Camo Studio using the *laptop* as the device: Camo exposes a *virtual* camera (often
index 1). Raw UVC is often index 0. Use:
  python live_face_gallery_match.py ... --camo-virtual-cam --identity-name Ahmed
Or list devices: python live_face_gallery_match.py --list-cameras --backend dshow
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np


def _opencv_set_quiet() -> None:
    """MSMF logs hundreds of WARN lines when grab fails; hide below ERROR."""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except (AttributeError, TypeError):
        try:
            cv2.setLogLevel(2)
        except (AttributeError, TypeError):
            pass


_opencv_set_quiet()

from face_gallery_match_core import (
    build_face_analyzer,
    cosine_similarity,
    draw_face_hud,
    enroll_identity_embeddings_from_folder,
    enroll_identity_from_folder,
    face_screen_fraction,
    proximity_band,
    resolve_gallery_dir,
    threat_tier,
)


def parse_source(value: str) -> Union[int, str]:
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


def _is_mostly_blank_frame(frame: np.ndarray) -> bool:
    """DShow sometimes 'opens' Camo's virtual device but returns black frames; keep trying MSMF."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return True
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    m = float(np.mean(gray))
    mx = float(np.max(gray))
    return m < 3.0 and mx < 20


def _frame_ok(ok: bool, frame) -> bool:
    if not (ok and frame is not None and getattr(frame, "size", 0) > 0):
        return False
    return not _is_mostly_blank_frame(frame)


def _wait_for_first_frame(cap: cv2.VideoCapture, timeout_sec: float) -> bool:
    """MSMF/DShow often need several reads before a valid frame appears."""
    deadline = time.time() + max(0.5, float(timeout_sec))
    while time.time() < deadline:
        ok, frame = cap.read()
        if _frame_ok(ok, frame):
            return True
        time.sleep(0.05)
    return False


def _windows_webcam_backend_order(preferred: str, camo_virtual_output: bool) -> List[str]:
    """
    Order of backends to try for a camera *index* on Windows.
    Never use 'auto' (CAP_ANY) here: it often picks MSMF, which fails on many
    laptop cams with grabFrame -1072875772 and spams the console.

    Camo's *virtual* camera often works with MSMF; DShow may open but return black frames.
    """
    p = preferred.lower()
    if p == "auto":
        return ["msmf", "dshow"] if camo_virtual_output else ["dshow", "msmf"]
    rest = [b for b in ("msmf", "dshow") if b != p]
    return [p] + rest


def open_camera_with_fallback(
    source: Union[int, str],
    preferred_backend: str,
    width: int,
    height: int,
    frame_timeout: float,
    allow_fallback: bool,
    *,
    camo_virtual_output: bool = False,
) -> Tuple[cv2.VideoCapture, str]:
    """
    Open a camera index or URL. On Windows, retry other backends if the first
    cannot deliver frames (common for laptop webcams vs Camo).
    """
    if isinstance(source, str):
        cap = cv2.VideoCapture(source, _backend_flag(preferred_backend))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open stream/URL: {source!r}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not _wait_for_first_frame(cap, frame_timeout):
            cap.release()
            raise RuntimeError(f"No frames from stream: {source!r}")
        return cap, preferred_backend

    if sys.platform == "win32":
        if allow_fallback:
            backends = _windows_webcam_backend_order(preferred_backend, camo_virtual_output)
        else:
            if preferred_backend.lower() == "auto":
                backends = ["msmf" if camo_virtual_output else "dshow"]
            else:
                backends = [preferred_backend]
    else:
        b = preferred_backend if preferred_backend.lower() != "auto" else "auto"
        backends = [b]

    last_detail = ""
    for b in backends:
        print(f"Trying laptop/webcam: index {source}, backend {b!r} ...")
        cap = cv2.VideoCapture(source, _backend_flag(b))
        if not cap.isOpened():
            last_detail = f"backend {b!r}: device did not open"
            print(f"  {last_detail}")
            try:
                cap.release()
            except Exception:
                pass
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if _wait_for_first_frame(cap, frame_timeout):
            ok, test = cap.read()
            if _frame_ok(ok, test):
                print(f"Camera OK using backend {b!r}, index {source}.")
                return cap, b
        last_detail = f"backend {b!r}: opened but no usable (non-blank) frames in {frame_timeout}s"
        print(f"  {last_detail}")
        cap.release()

    raise RuntimeError(
        f"Laptop/webcam index {source} failed ({last_detail}). "
        "Close other apps using the camera, check Windows Settings > Privacy > Camera, "
        "then try: python live_face_gallery_match.py --list-cameras --backend dshow"
    )


def configure_camera_max_resolution(cap: cv2.VideoCapture) -> Tuple[int, int]:
    """Try common resolutions (large first) and keep the largest frame size delivered."""
    if not cap.isOpened():
        return 0, 0
    best_w, best_h = 0, 0
    for req_w, req_h in (
        (3840, 2160),
        (2560, 1440),
        (1920, 1080),
        (1280, 720),
        (640, 480),
    ):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_h))
        for _ in range(4):
            ok, frame = cap.read()
            if not _frame_ok(ok, frame):
                continue
            h, w = frame.shape[:2]
            if w * h >= best_w * best_h:
                best_w, best_h = w, h
            break
    if best_w > 0 and best_h > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(best_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(best_h))
    return best_w, best_h


def _camera_index_try_order(camo_virtual: bool, source: Union[int, str]) -> List[Union[int, str]]:
    """When Camo runs with laptop UVC as input, OpenCV should use Camo's virtual device first."""
    if isinstance(source, str):
        return [source]
    if not camo_virtual or sys.platform != "win32":
        return [source]
    idx = int(source)
    candidates = [1, 0, idx]
    out: List[int] = []
    seen: set[int] = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def open_camera_resolving_camo(
    source: Union[int, str],
    camo_virtual: bool,
    preferred_backend: str,
    width: int,
    height: int,
    frame_timeout: float,
    allow_fallback: bool,
) -> Tuple[cv2.VideoCapture, str, Union[int, str]]:
    """
    Try camera indices in order (for Camo: virtual 1 before raw UVC 0).
    Returns (cap, backend_used, source_used).
    """
    indices = _camera_index_try_order(camo_virtual, source)
    last_err: RuntimeError | None = None
    for idx in indices:
        try:
            cap, backend_used = open_camera_with_fallback(
                idx,
                preferred_backend,
                width,
                height,
                frame_timeout,
                allow_fallback,
                camo_virtual_output=camo_virtual,
            )
            return cap, backend_used, idx
        except RuntimeError as e:
            last_err = e
            if len(indices) > 1:
                print(f"Camera index {idx} did not work, trying next...")
    if last_err is None:
        raise RuntimeError("No camera candidates")
    raise last_err


def list_camera_indices(backend: str, max_index: int) -> None:
    """Print which camera indices open and return a frame (for Camo vs built-in)."""
    flag = _backend_flag(backend)
    print(f"Probing indices 0..{max_index - 1} with backend={backend!r} ...")
    print("(Close other apps using the camera if every index fails.)\n")
    any_ok = False
    for i in range(max_index):
        cap = cv2.VideoCapture(i, flag)
        if not cap.isOpened():
            print(f"  [{i}] could not open")
            try:
                cap.release()
            except Exception:
                pass
            continue
        ok, frame = cap.read()
        rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if _frame_ok(ok, frame):
            any_ok = True
            fw, fh = frame.shape[1], frame.shape[0]
            print(f"  [{i}] OK  captured {fw}x{fh}  (device reports {rw}x{rh})")
        else:
            print(f"  [{i}] opened but no usable frame (blank or read failed)")
    print()
    if not any_ok:
        print("No camera returned a frame. Try: --backend dshow or --backend msmf")
    else:
        print("Use the index you want with: --source N --backend", backend)


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description=(
            "Live face match against one enrolled gallery folder (HUD + proximity heuristic)."
        )
    )
    parser.add_argument(
        "--gallery-dir",
        type=str,
        default="violator_gallery/Ahmed",
        help="Folder with enrollment images for one identity (default: violator_gallery/Ahmed).",
    )
    parser.add_argument(
        "--identity-name",
        type=str,
        default="Ahmed",
        help="Display name for HUD (default: Ahmed).",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.58,
        help=(
            "Cosine similarity to call a frame 'above threshold' (default: 0.58, stricter than 0.45). "
            "Lower if real you rarely reaches HIGH; raise if strangers still match."
        ),
    )
    parser.add_argument(
        "--match-enter-threshold",
        type=float,
        default=None,
        help=(
            "Optional stricter threshold required to ENTER confirmed state. "
            "If omitted, uses --match-threshold."
        ),
    )
    parser.add_argument(
        "--match-stay-threshold",
        type=float,
        default=None,
        help=(
            "Optional lower threshold to STAY confirmed once matched. "
            "If omitted, uses --match-threshold."
        ),
    )
    parser.add_argument(
        "--match-stable-frames",
        type=int,
        default=10,
        help=(
            "Consecutive above-threshold inference frames required before treating face as enrolled "
            "ID (default: 10). Reduces random people briefly scoring as you."
        ),
    )
    parser.add_argument(
        "--unmatch-stable-frames",
        type=int,
        default=10,
        help=(
            "Consecutive below-threshold frames required to leave confirmed state "
            "(default: 10). Helps avoid flicker when similarity briefly dips."
        ),
    )
    parser.add_argument(
        "--similarity-ema-alpha",
        type=float,
        default=0.35,
        help=(
            "EMA smoothing factor for similarity in [0,1] (default: 0.35). "
            "Lower values smooth more but react slower."
        ),
    )
    parser.add_argument(
        "--topk-consistency-k",
        type=int,
        default=6,
        help=(
            "Use top-K gallery similarities as a consistency check (default: 6). "
            "Higher blocks accidental one-image matches."
        ),
    )
    parser.add_argument(
        "--topk-enter-threshold",
        type=float,
        default=0.53,
        help=(
            "Minimum smoothed top-K mean similarity to ENTER confirmed state (default: 0.53)."
        ),
    )
    parser.add_argument(
        "--topk-stay-threshold",
        type=float,
        default=0.50,
        help=(
            "Minimum smoothed top-K mean similarity to STAY confirmed state (default: 0.50)."
        ),
    )
    parser.add_argument(
        "--multi-face-margin",
        type=float,
        default=0.05,
        help=(
            "When multiple faces pass Ahmed thresholds, require the best face to beat "
            "the second best by this similarity margin (default: 0.05)."
        ),
    )
    parser.add_argument(
        "--unknown-watch-threshold",
        type=float,
        default=0.75,
        help="Unknown face turns yellow after staying above this similarity (default: 0.75).",
    )
    parser.add_argument(
        "--unknown-watch-seconds",
        type=float,
        default=7.0,
        help="Seconds an Unknown face must stay above watch threshold before yellow (default: 7.0).",
    )
    parser.add_argument(
        "--near-frac",
        type=float,
        default=0.14,
        help="Face box max side / frame max side >= this => NEAR (default: 0.14).",
    )
    parser.add_argument(
        "--far-frac",
        type=float,
        default=0.055,
        help="Below this => FAR (default: 0.055).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help=(
            "Camera index (0=often built-in laptop cam) or stream URL. "
            "Camo is usually another index — use --list-cameras (default: 0)."
        ),
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe indices 0..N-1 and exit (no models loaded). Use with --backend msmf for Camo.",
    )
    parser.add_argument(
        "--camera-probe-max",
        type=int,
        default=10,
        help="Max index (exclusive) for --list-cameras (default: 10).",
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=1,
        help="Run face model every Nth frame (default: 1).",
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
        help="Capture backend (default: auto). Camo on Windows: prefer msmf, else dshow.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=1.5,
        help="Drop frames before inference (default: 1.5).",
    )
    parser.add_argument(
        "--camera-start-timeout",
        type=float,
        default=12.0,
        help="Seconds to wait for first valid frame after open (default: 12).",
    )
    parser.add_argument(
        "--no-camera-fallback",
        action="store_true",
        help="Do not try other Windows backends if the first fails (default: try dshow/msmf/auto).",
    )
    parser.add_argument(
        "--camo-virtual-cam",
        action="store_true",
        help=(
            "Windows + Camo Studio (laptop UVC as Camo input): try camera index 1 then 0 "
            "so we open Camo's virtual output instead of the raw webcam (v1 default path)."
        ),
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Force CPU for onnxruntime (face embedding).",
    )
    args = parser.parse_args()

    if args.list_cameras:
        list_camera_indices(args.backend, max(1, int(args.camera_probe_max)))
        return

    try:
        import onnxruntime  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Missing dependency. Install with:\n"
            "  pip install onnxruntime\n"
            "Optional GPU: pip install onnxruntime-gpu\n"
            f"Import error: {e}"
        ) from e

    gallery_path = resolve_gallery_dir(args.gallery_dir, script_dir)
    use_gpu = not args.no_gpu

    print("Loading face ONNX models (first run may download ~300MB buffalo_l.zip + YuNet)...")
    app = build_face_analyzer(use_gpu)
    emb, _, _ = enroll_identity_from_folder(app, gallery_path)
    gallery_embs, n_used, warns = enroll_identity_embeddings_from_folder(app, gallery_path)
    for w in warns:
        print(f"Enrollment: {w}")
    if emb is None or not gallery_embs:
        raise SystemExit(
            f"No usable embeddings from {gallery_path}. "
            "Add clear frontal face images (jpg/png) and retry."
        )
    print(
        f"Enrolled '{args.identity_name}' from {n_used} face(s) in {gallery_path} "
        "(per-image matching enabled)"
    )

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

    print("Live face gallery match. Press 'q' to quit.")
    print(
        f"source={args.actual_source} backend={args.backend} "
        f"camo_virtual={args.camo_virtual_cam} "
        f"gallery={gallery_path} match_threshold={args.match_threshold} "
        f"match_enter_threshold={args.match_enter_threshold} "
        f"match_stay_threshold={args.match_stay_threshold} "
        f"match_stable_frames={args.match_stable_frames} "
        f"unmatch_stable_frames={args.unmatch_stable_frames} "
        f"similarity_ema_alpha={args.similarity_ema_alpha} "
        f"topk_consistency_k={args.topk_consistency_k} "
        f"topk_enter_threshold={args.topk_enter_threshold} "
        f"topk_stay_threshold={args.topk_stay_threshold} "
        f"multi_face_margin={args.multi_face_margin} "
        f"unknown_watch_threshold={args.unknown_watch_threshold} "
        f"unknown_watch_seconds={args.unknown_watch_seconds} "
        f"near_frac={args.near_frac} far_frac={args.far_frac} skip_frames={args.skip_frames}"
    )

    try:
        _run_capture_loop(cap, app, emb, gallery_embs, args)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + bb - inter + 1e-6
    return inter / union


def _bbox_center_jump_norm(a: np.ndarray, b: np.ndarray, fw: int, fh: int) -> float:
    acx = 0.5 * (float(a[0]) + float(a[2]))
    acy = 0.5 * (float(a[1]) + float(a[3]))
    bcx = 0.5 * (float(b[0]) + float(b[2]))
    bcy = 0.5 * (float(b[1]) + float(b[3]))
    dist = float(np.hypot(acx - bcx, acy - bcy))
    diag = float(np.hypot(float(fw), float(fh))) + 1e-6
    return dist / diag


def _same_face_track(prev: np.ndarray, curr: np.ndarray, fw: int, fh: int) -> bool:
    """Same physical face in the video vs handoff to a different person / new dominant face."""
    iou = _bbox_iou(prev, curr)
    jump = _bbox_center_jump_norm(prev, curr, fw, fh)
    return iou >= 0.28 and jump <= 0.14


def _run_capture_loop(cap, app, emb, gallery_embs, args) -> None:
    frame_idx = 0
    fail_streak = 0
    stable_need_enter = max(1, int(args.match_stable_frames))
    stable_need_unmatch = max(1, int(args.unmatch_stable_frames))
    alpha = float(np.clip(args.similarity_ema_alpha, 0.0, 1.0))
    enter_thr = float(args.match_enter_threshold) if args.match_enter_threshold is not None else float(args.match_threshold)
    stay_thr = float(args.match_stay_threshold) if args.match_stay_threshold is not None else float(args.match_threshold)
    topk_k = max(1, int(args.topk_consistency_k))
    topk_enter_thr = float(args.topk_enter_threshold)
    topk_stay_thr = float(args.topk_stay_threshold)
    margin = max(0.0, float(args.multi_face_margin))
    watch_thr = float(args.unknown_watch_threshold)
    watch_seconds = max(0.0, float(args.unknown_watch_seconds))
    if topk_stay_thr > topk_enter_thr:
        topk_stay_thr = topk_enter_thr
    if stay_thr > enter_thr:
        stay_thr = enter_thr

    tracks: List[dict] = []
    next_track_id = 1
    last_faces_to_draw: List[dict] = []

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

        if run_infer:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = app.get(rgb)
            for track in tracks:
                track["matched_this_frame"] = False

            face_states: List[dict] = []
            for face in faces:
                bbox = np.asarray(face.bbox, dtype=np.float32)
                best_track = None
                best_iou = 0.0
                for track in tracks:
                    if track.get("matched_this_frame"):
                        continue
                    if not _same_face_track(track["bbox"], bbox, fw, fh):
                        continue
                    iou = _bbox_iou(track["bbox"], bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_track = track

                if best_track is None:
                    best_track = {
                        "id": next_track_id,
                        "sim_smooth": 0.0,
                        "topk_smooth": 0.0,
                        "match_streak": 0,
                        "unmatch_streak": 0,
                        "confirmed": False,
                        "watch_since": None,
                    }
                    next_track_id += 1
                    tracks.append(best_track)

                best_track["matched_this_frame"] = True
                best_track["bbox"] = bbox.copy()

                q = np.asarray(face.normed_embedding, dtype=np.float32)
                sims = np.array([cosine_similarity(q, g) for g in gallery_embs], dtype=np.float32)
                sim = float(np.max(sims))
                k = min(topk_k, int(sims.shape[0]))
                top_idx = np.argpartition(sims, -k)[-k:]
                topk_mean = float(np.mean(sims[top_idx]))

                if best_track["sim_smooth"] == 0.0:
                    best_track["sim_smooth"] = sim
                    best_track["topk_smooth"] = topk_mean
                else:
                    best_track["sim_smooth"] = (alpha * sim) + ((1.0 - alpha) * best_track["sim_smooth"])
                    best_track["topk_smooth"] = (alpha * topk_mean) + ((1.0 - alpha) * best_track["topk_smooth"])

                if best_track["confirmed"]:
                    if best_track["sim_smooth"] >= stay_thr and best_track["topk_smooth"] >= topk_stay_thr:
                        best_track["unmatch_streak"] = 0
                    else:
                        best_track["unmatch_streak"] += 1
                    if best_track["unmatch_streak"] >= stable_need_unmatch:
                        best_track["confirmed"] = False
                        best_track["match_streak"] = 0
                else:
                    if best_track["sim_smooth"] >= enter_thr and best_track["topk_smooth"] >= topk_enter_thr:
                        best_track["match_streak"] += 1
                    else:
                        best_track["match_streak"] = 0
                    if best_track["match_streak"] >= stable_need_enter:
                        best_track["confirmed"] = True
                        best_track["unmatch_streak"] = 0

                if best_track["confirmed"]:
                    best_track["match_streak"] = stable_need_enter

                if best_track["sim_smooth"] >= watch_thr:
                    if best_track.get("watch_since") is None:
                        best_track["watch_since"] = time.time()
                else:
                    best_track["watch_since"] = None

                prox = proximity_band(face_screen_fraction(bbox, (fh, fw)), args.near_frac, args.far_frac)
                face_states.append(
                    {
                        "track": best_track,
                        "bbox": bbox,
                        "similarity": best_track["sim_smooth"],
                        "topk": best_track["topk_smooth"],
                        "proximity": prox,
                    }
                )

            tracks = [t for t in tracks if t.get("matched_this_frame")]
            confirmed = [
                s for s in face_states
                if s["track"]["confirmed"] and s["topk"] >= topk_enter_thr
            ]
            confirmed.sort(key=lambda s: (s["similarity"], s["topk"]), reverse=True)

            ahmed_track_id = None
            if confirmed:
                if len(confirmed) == 1 or (confirmed[0]["similarity"] - confirmed[1]["similarity"]) >= margin:
                    ahmed_track_id = confirmed[0]["track"]["id"]

            last_faces_to_draw = []
            for state in face_states:
                is_ahmed = state["track"]["id"] == ahmed_track_id
                level, detail, color = threat_tier(is_ahmed, state["proximity"])
                watching = (
                    not is_ahmed
                    and state["track"].get("watch_since") is not None
                    and (time.time() - float(state["track"]["watch_since"])) >= watch_seconds
                )
                if watching:
                    color = (0, 220, 255)
                confirming = None
                if not is_ahmed and stable_need_enter > 1 and state["track"]["match_streak"] > 0:
                    confirming = (min(state["track"]["match_streak"], stable_need_enter), stable_need_enter)
                last_faces_to_draw.append(
                    {
                        **state,
                        "identity": args.identity_name if is_ahmed else "Unknown",
                        "threat_level": level,
                        "threat_detail": detail,
                        "tier_bgr": color,
                        "confirmed": is_ahmed,
                        "confirming": confirming,
                        "watching": watching,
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
                    enter_thr,
                    state["proximity"],
                    state["threat_level"],
                    state["threat_detail"],
                    state["tier_bgr"],
                    enrolled_confirmed=state["confirmed"],
                    confirming=None if not state["confirmed"] else state["confirming"],
                    compact=not state["confirmed"],
                    box_override_bgr=state["tier_bgr"] if not state["confirmed"] else None,
                )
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

        cv2.imshow("Face Gallery Match", overlay)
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
