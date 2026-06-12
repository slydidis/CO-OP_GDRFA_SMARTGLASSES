"""
Live webcam: match every detected face against N enrolled galleries (e.g. Ahmed + Suspect2).
Each face gets its own identity decision with strict inter-identity margin so the
system does not flip "Ahmed" and "Suspect2" labels.

The single-identity script (live_face_gallery_match.py) is left untouched.

Example:
  conda activate smartglasses-gpu
  cd Fraud-Detection-Smart-Glasses
  python live_multi_identity_match.py ^
    --galleries "Ahmed:violator_gallery/Ahmed_best_final,Suspect2:violator_gallery/Suspect2_best_final" ^
    --camo-virtual-cam --backend msmf
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from face_gallery_match_core import (
    build_face_analyzer,
    cosine_similarity,
    draw_face_hud,
    enroll_identity_embeddings_from_folder,
    face_screen_fraction,
    proximity_band,
    resolve_gallery_dir,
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


IdentitySpec = Tuple[str, Path]


def parse_galleries(value: str, script_dir: Path) -> List[IdentitySpec]:
    """
    Parse `--galleries "Ahmed:violator_gallery/Ahmed_best_final,Suspect2:violator_gallery/Suspect2_best_final"`.
    Returns list of (name, resolved_path).
    """
    if not value:
        raise SystemExit("--galleries cannot be empty.")
    specs: List[IdentitySpec] = []
    seen_names: set[str] = set()
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if ":" not in raw:
            raise SystemExit(
                f"--galleries item {raw!r} must be NAME:FOLDER (e.g. Ahmed:violator_gallery/Ahmed_best_final)"
            )
        name, folder = raw.split(":", 1)
        name = name.strip()
        folder = folder.strip()
        if not name or not folder:
            raise SystemExit(f"--galleries item {raw!r} has empty name or folder.")
        if name in seen_names:
            raise SystemExit(f"--galleries duplicate identity name: {name!r}")
        seen_names.add(name)
        specs.append((name, resolve_gallery_dir(folder, script_dir)))
    if not specs:
        raise SystemExit("--galleries did not yield any usable entries.")
    return specs


def identity_color_palette(num_identities: int) -> List[Dict[str, Tuple[int, int, int]]]:
    """
    Build a per-identity color set keyed by proximity tier. Different identities use
    different hue families so swapped labels are visually obvious on screen.
    """
    palettes: List[Dict[str, Tuple[int, int, int]]] = [
        {  # identity 0: green/orange/red (Ahmed default)
            "FAR": (80, 200, 80),
            "MID": (0, 165, 255),
            "NEAR": (40, 40, 220),
        },
        {  # identity 1: teal/blue/magenta (Suspect2 default)
            "FAR": (200, 200, 80),
            "MID": (220, 120, 40),
            "NEAR": (220, 40, 220),
        },
        {  # identity 2: pink/purple/red fallback
            "FAR": (180, 100, 200),
            "MID": (160, 60, 200),
            "NEAR": (60, 30, 220),
        },
    ]
    out: List[Dict[str, Tuple[int, int, int]]] = []
    for i in range(num_identities):
        out.append(palettes[i % len(palettes)])
    return out


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description=(
            "Live multi-identity face match against N enrolled gallery folders "
            "(per-face decision with inter-identity margin, HUD + proximity)."
        )
    )
    parser.add_argument(
        "--galleries",
        type=str,
        default=(
            "Ahmed:violator_gallery/Ahmed_best_final,"
            "Suspect2:violator_gallery/Suspect2_best_final"
        ),
        help=(
            "Comma-separated NAME:FOLDER pairs. "
            'Example: "Ahmed:violator_gallery/Ahmed_best_final,Suspect2:violator_gallery/Suspect2_best_final"'
        ),
    )
    parser.add_argument(
        "--latch-enter-threshold",
        type=float,
        default=0.62,
        help="Strict per-identity smoothed cosine to start latching (default: 0.62).",
    )
    parser.add_argument(
        "--topk-consistency-k",
        type=int,
        default=6,
        help="K for top-K mean consistency check per identity (default: 6).",
    )
    parser.add_argument(
        "--latch-topk-threshold",
        type=float,
        default=0.55,
        help="Top-K mean per identity required to start latching (default: 0.55).",
    )
    parser.add_argument(
        "--latch-margin",
        type=float,
        default=0.10,
        help=(
            "Smoothed-similarity gap between winning identity and runner-up "
            "required to latch (default: 0.10)."
        ),
    )
    parser.add_argument(
        "--latch-stable-frames",
        type=int,
        default=12,
        help="Consecutive frames meeting all latch conditions before lock-in (default: 12).",
    )
    parser.add_argument(
        "--latch-allow-far",
        action="store_true",
        help="Allow latching when the face is in FAR proximity (default: only MID/NEAR may latch).",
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
        default=0.05,
        help="If runner-up beats latched identity by this much, raise doubt (default: 0.05).",
    )
    parser.add_argument(
        "--doubt-seconds",
        type=float,
        default=4.0,
        help="Seconds of doubt before HUD shows Re-verify badge (label is never flipped) (default: 4.0).",
    )
    parser.add_argument(
        "--similarity-ema-alpha",
        type=float,
        default=0.4,
        help="EMA smoothing for per-identity similarity in [0,1] (default: 0.4).",
    )
    parser.add_argument(
        "--unknown-watch-threshold",
        type=float,
        default=0.75,
        help="Unknown face turns yellow after staying above this (default: 0.75).",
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

    print("Loading face ONNX models (first run may download buffalo_l + YuNet)...")
    app = build_face_analyzer(not args.no_gpu)

    identity_specs = parse_galleries(args.galleries, script_dir)
    galleries: List[Dict] = []
    for name, path in identity_specs:
        gallery_embs, n_used, warns = enroll_identity_embeddings_from_folder(app, path)
        for w in warns:
            print(f"[{name}] Enrollment: {w}")
        if not gallery_embs:
            raise SystemExit(
                f"No usable embeddings for identity '{name}' in {path}. "
                "Add clear single-face images and retry."
            )
        embs = np.stack(gallery_embs, axis=0).astype(np.float32)
        galleries.append({"name": name, "path": path, "embs": embs, "n_used": n_used})
        print(f"Enrolled identity '{name}': {n_used} face embeddings from {path}")

    palettes = identity_color_palette(len(galleries))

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

    print("Live multi-identity match (strict sticky latch). Press 'q' to quit.")
    print(
        f"source={args.actual_source} backend={args.backend} "
        f"camo_virtual={args.camo_virtual_cam} "
        f"identities={[g['name'] for g in galleries]} "
        f"latch_enter={args.latch_enter_threshold} "
        f"topk_k={args.topk_consistency_k} latch_topk={args.latch_topk_threshold} "
        f"latch_margin={args.latch_margin} latch_stable={args.latch_stable_frames} "
        f"latch_allow_far={args.latch_allow_far} "
        f"track_timeout={args.track_timeout_seconds} "
        f"doubt_margin={args.doubt_margin} doubt_secs={args.doubt_seconds} "
        f"ema={args.similarity_ema_alpha} "
        f"watch_thr={args.unknown_watch_threshold} watch_secs={args.unknown_watch_seconds} "
        f"near_frac={args.near_frac} far_frac={args.far_frac} skip={args.skip_frames}"
    )

    try:
        _run_capture_loop(cap, app, galleries, palettes, args)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _score_query_per_identity(
    q: np.ndarray, galleries: List[Dict], topk_k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (best_sim_per_identity, topk_mean_per_identity) for one face embedding."""
    n = len(galleries)
    best = np.zeros(n, dtype=np.float32)
    topk = np.zeros(n, dtype=np.float32)
    for i, g in enumerate(galleries):
        sims = g["embs"] @ q
        best[i] = float(np.max(sims))
        k = min(topk_k, int(sims.shape[0]))
        top_idx = np.argpartition(sims, -k)[-k:]
        topk[i] = float(np.mean(sims[top_idx]))
    return best, topk


def _new_track(track_id: int, num_identities: int) -> Dict:
    return {
        "id": track_id,
        "sim_smooth": np.zeros(num_identities, dtype=np.float32),
        "topk_smooth": np.zeros(num_identities, dtype=np.float32),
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


def _draw_identity_breakdown(overlay, bbox, sim_smooth, names) -> None:
    """Draw per-identity scores below an Unknown face card so the user sees why."""
    x1, y1 = int(bbox[0]), int(bbox[1])
    x2, y2 = int(bbox[2]), int(bbox[3])
    h, w = overlay.shape[:2]
    text_lines = [f"{names[i]}: {float(sim_smooth[i]) * 100:.1f}%" for i in range(len(names))]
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


def _draw_reverify_badge(overlay, bbox) -> None:
    """Small Re-verify badge on a latched face when doubt persists."""
    x1, y1 = int(bbox[0]), int(bbox[1])
    text = "RE-VERIFY"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    bw, bh = tw + pad * 2, th + pad * 2
    bx = x1
    by = max(0, y1 - bh - 4)
    cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 165, 255), -1)
    cv2.putText(
        overlay,
        text,
        (bx + pad, by + bh - pad - 1),
        font,
        scale,
        (20, 20, 20),
        thickness,
        cv2.LINE_AA,
    )


def _run_capture_loop(cap, app, galleries: List[Dict], palettes, args) -> None:
    frame_idx = 0
    fail_streak = 0
    alpha = float(np.clip(args.similarity_ema_alpha, 0.0, 1.0))
    latch_enter = float(args.latch_enter_threshold)
    latch_topk = float(args.latch_topk_threshold)
    latch_margin = max(0.0, float(args.latch_margin))
    latch_stable = max(1, int(args.latch_stable_frames))
    latch_allow_far = bool(args.latch_allow_far)
    track_timeout = max(0.1, float(args.track_timeout_seconds))
    doubt_margin = max(0.0, float(args.doubt_margin))
    doubt_secs = max(0.0, float(args.doubt_seconds))
    topk_k = max(1, int(args.topk_consistency_k))
    watch_thr = float(args.unknown_watch_threshold)
    watch_secs = max(0.0, float(args.unknown_watch_seconds))
    n_id = len(galleries)
    id_names = [g["name"] for g in galleries]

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

            face_states: List[Dict] = []

            for face in faces:
                bbox = np.asarray(face.bbox, dtype=np.float32)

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
                    best_track = _new_track(next_track_id, n_id)
                    next_track_id += 1
                    tracks.append(best_track)

                best_track["matched_this_frame"] = True
                best_track["bbox"] = bbox.copy()
                best_track["last_seen_time"] = now

                q = np.asarray(face.normed_embedding, dtype=np.float32)
                sims_per_id, topk_per_id = _score_query_per_identity(q, galleries, topk_k)

                if not best_track["ema_initialized"]:
                    best_track["sim_smooth"] = sims_per_id.copy()
                    best_track["topk_smooth"] = topk_per_id.copy()
                    best_track["ema_initialized"] = True
                else:
                    best_track["sim_smooth"] = alpha * sims_per_id + (1 - alpha) * best_track["sim_smooth"]
                    best_track["topk_smooth"] = alpha * topk_per_id + (1 - alpha) * best_track["topk_smooth"]

                sim_sm = best_track["sim_smooth"]
                tk_sm = best_track["topk_smooth"]

                order = np.argsort(-sim_sm)
                top_idx = int(order[0])
                top_val = float(sim_sm[top_idx])
                runner_val = float(sim_sm[order[1]]) if n_id > 1 else 0.0
                margin = top_val - runner_val

                prox = proximity_band(
                    face_screen_fraction(bbox, (fh, fw)), args.near_frac, args.far_frac
                )
                prox_ok_for_latch = latch_allow_far or prox in ("MID", "NEAR")

                if best_track["latched_idx"] is None:
                    cond = (
                        top_val >= latch_enter
                        and float(tk_sm[top_idx]) >= latch_topk
                        and margin >= latch_margin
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
                    other_best = float(sim_sm[order[0] if top_idx != ci else (order[1] if n_id > 1 else order[0])])
                    if top_idx != ci and (other_best - float(sim_sm[ci])) >= doubt_margin:
                        if best_track.get("doubt_since") is None:
                            best_track["doubt_since"] = now
                    else:
                        best_track["doubt_since"] = None

                if best_track["latched_idx"] is None and top_val >= watch_thr:
                    if best_track.get("watch_since") is None:
                        best_track["watch_since"] = now
                else:
                    best_track["watch_since"] = None

                face_states.append(
                    {
                        "track": best_track,
                        "bbox": bbox,
                        "sim_smooth": sim_sm,
                        "topk_smooth": tk_sm,
                        "top_idx": top_idx,
                        "top_val": top_val,
                        "margin": margin,
                        "proximity": prox,
                    }
                )

            tracks = [t for t in tracks if (now - float(t.get("last_seen_time", 0.0))) <= track_timeout]

            last_faces_to_draw = []
            for state in face_states:
                tr = state["track"]
                ci = tr["latched_idx"]
                if ci is not None:
                    name = id_names[ci]
                    pal = palettes[ci]
                    color = pal.get(state["proximity"], pal["MID"])
                    level, detail, _ = threat_tier(True, state["proximity"])
                    similarity_shown = float(state["sim_smooth"][ci])
                    doubt_since = tr.get("doubt_since")
                    show_reverify = (
                        doubt_since is not None and (now - float(doubt_since)) >= doubt_secs
                    )
                    confirming = None
                else:
                    name = "Unknown"
                    color = (255, 255, 255)
                    level, detail = "NONE", ""
                    similarity_shown = state["top_val"]
                    show_reverify = False
                    if (
                        tr.get("watch_since") is not None
                        and (now - float(tr["watch_since"])) >= watch_secs
                    ):
                        color = (0, 220, 255)
                    if tr["candidate_idx"] is not None and tr["latch_streak"] > 0:
                        confirming = (min(tr["latch_streak"], latch_stable), latch_stable)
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
                    latch_enter,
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
                    _draw_identity_breakdown(overlay, state["bbox"], state["sim_smooth"], id_names)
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

        cv2.imshow("Multi-Identity Face Match", overlay)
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
