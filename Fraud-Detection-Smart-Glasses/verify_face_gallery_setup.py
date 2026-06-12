"""
No camera, no GUI: verify onnxruntime + OpenCV YuNet + model download + gallery enrollment.

Run from this folder with the same conda env you use for the live script:

  conda activate smartglasses-gpu
  cd W:\\CO-OP_GDRFA_SMARTGLASSES\\Fraud-Detection-Smart-Glasses
  python verify_face_gallery_setup.py --gallery-dir violator_gallery/Ahmed

Exit code 0 = ready to run live_face_gallery_match.py; non-zero = fix the printed error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gallery-dir",
        type=str,
        default="violator_gallery/Ahmed",
        help="Enrollment image folder (default: violator_gallery/Ahmed).",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Force CPU for onnxruntime.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent

    print("Step 1/4: Python executable")
    print(" ", sys.executable)

    print("Step 2/4: Import onnxruntime, opencv, numpy ...")
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime as ort  # noqa: F401
    except ImportError as e:
        print("FAIL:", e)
        print("Fix: conda activate smartglasses-gpu && pip install onnxruntime opencv-python")
        return 1

    if not hasattr(cv2, "FaceDetectorYN"):
        print("FAIL: OpenCV build has no FaceDetectorYN (need opencv-python >= 4.5.4).")
        return 1

    print("Step 3/4: Load ONNX models (first run downloads; may take several minutes) ...")
    try:
        from face_gallery_match_core import (
            build_face_analyzer,
            default_model_dir,
            enroll_identity_from_folder,
            resolve_gallery_dir,
        )

        print("  model cache:", default_model_dir())
        app = build_face_analyzer(use_gpu=not args.no_gpu)
    except Exception as e:
        print("FAIL:", e)
        return 1

    print("Step 4/4: Enroll gallery ...")
    gallery = resolve_gallery_dir(args.gallery_dir, script_dir)
    print("  gallery path:", gallery)
    if not gallery.is_dir():
        print("FAIL: gallery folder does not exist. Create it and add jpg/png face photos.")
        return 1

    try:
        emb, n_used, warns = enroll_identity_from_folder(app, gallery)
    except Exception as e:
        print("FAIL:", e)
        return 1

    for w in warns:
        print("  warn:", w)
    if emb is None or n_used == 0:
        print("FAIL: no face embeddings from gallery images. Add clear frontal face photos.")
        return 1

    print("OK — enrolled", n_used, "face(s); embedding dim", emb.shape[0])
    print("Next: python live_face_gallery_match.py --gallery-dir", args.gallery_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
