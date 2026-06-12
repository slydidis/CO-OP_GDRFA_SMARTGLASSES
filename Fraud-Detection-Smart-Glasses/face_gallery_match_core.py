"""
Gallery face enrollment and matching using ONNX Runtime only (no insightface package).

- YuNet for detection + 5 landmarks (ORT CUDA when available, else OpenCV DNN CPU)
- w600k_r50 ArcFace ONNX (from official InsightFace buffalo_l release) for embeddings

First run downloads models into ~/.cache/smartglasses_face/ (configurable via env
SMARTGLASSES_FACE_MODEL_DIR). Avoids building insightface from source on Windows.
"""

from __future__ import annotations

import os
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_YUNET_STRIDES = (8, 16, 32)
_YUNET_DIVISOR = 32

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# YuNet (OpenCV Zoo); ArcFace from InsightFace buffalo_l pack (same weights as insightface pip)
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
BUFFALO_L_ZIP_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)
ARCFACE_ONNX_NAME = "w600k_r50.onnx"

# InsightFace ArcFace 112x112 template (left eye, right eye, nose, left mouth, right mouth)
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def default_model_dir() -> Path:
    env = os.environ.get("SMARTGLASSES_FACE_MODEL_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "smartglasses_face").resolve()


def resolve_gallery_dir(path_str: str, script_dir: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = script_dir / p
    return p.resolve()


def collect_image_paths(gallery_dir: Path) -> List[Path]:
    if not gallery_dir.is_dir():
        return []
    out: List[Path] = []
    for p in sorted(gallery_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
            out.append(p)
    return out


def largest_face(faces):
    if not faces:
        return None
    return max(
        faces,
        key=lambda f: max(1.0, f.bbox[2] - f.bbox[0]) * max(1.0, f.bbox[3] - f.bbox[1]),
    )


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    stale = dest.with_suffix(dest.suffix + ".download")
    if stale.is_file():
        try:
            stale.unlink()
        except OSError:
            pass
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
    print(f"Downloading {url} -> {dest.name} ...")
    try:
        urllib.request.urlretrieve(url, str(tmp))
        last_err: OSError | None = None
        for attempt in range(12):
            try:
                os.replace(str(tmp), str(dest))
                last_err = None
                break
            except OSError as e:
                last_err = e
                time.sleep(0.4 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp.is_file():
            try:
                tmp.unlink()
            except OSError:
                pass


def _ensure_yunet(model_dir: Path) -> Path:
    path = model_dir / "face_detection_yunet_2023mar.onnx"
    if not path.is_file():
        _download(YUNET_URL, path)
    return path


def _ensure_yunet_dynamic_onnx(static_path: Path) -> Path:
    """ORT-friendly YuNet with dynamic H/W (same weights as OpenCV zoo ONNX)."""
    dynamic_path = static_path.with_name("face_detection_yunet_2023mar_dynamic.onnx")
    if dynamic_path.is_file():
        return dynamic_path
    try:
        import onnx
    except ImportError:
        return static_path
    model = onnx.load(str(static_path))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[0].dim_param = "N"
    dims[2].dim_param = "H"
    dims[3].dim_param = "W"
    onnx.save(model, str(dynamic_path))
    return dynamic_path


def _pad_to_divisor(h: int, w: int) -> Tuple[int, int]:
    pad_w = ((w - 1) // _YUNET_DIVISOR + 1) * _YUNET_DIVISOR
    pad_h = ((h - 1) // _YUNET_DIVISOR + 1) * _YUNET_DIVISOR
    return pad_w, pad_h


def _yunet_postprocess(
    outputs: Dict[str, np.ndarray],
    *,
    pad_w: int,
    pad_h: int,
    score_threshold: float,
    nms_threshold: float,
    top_k: int,
) -> np.ndarray:
    """Decode YuNet heads to Nx15 rows (x,y,w,h, 5 landmarks, score)."""
    faces: List[np.ndarray] = []
    for stride in _YUNET_STRIDES:
        suffix = str(stride)
        cls_v = outputs[f"cls_{suffix}"].reshape(-1)
        obj_v = outputs[f"obj_{suffix}"].reshape(-1)
        bbox_v = outputs[f"bbox_{suffix}"].reshape(-1, 4)
        kps_v = outputs[f"kps_{suffix}"].reshape(-1, 10)
        cols = pad_w // stride
        rows = pad_h // stride
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                cls_score = float(cls_v[idx])
                cls_score = min(max(cls_score, 0.0), 1.0)
                obj_score = float(obj_v[idx])
                obj_score = min(max(obj_score, 0.0), 1.0)
                score = float(np.sqrt(cls_score * obj_score))
                if score < score_threshold:
                    continue
                cx = (c + float(bbox_v[idx, 0])) * stride
                cy = (r + float(bbox_v[idx, 1])) * stride
                bw = float(np.exp(bbox_v[idx, 2]) * stride)
                bh = float(np.exp(bbox_v[idx, 3]) * stride)
                row = np.zeros(15, dtype=np.float32)
                row[0] = cx - bw / 2.0
                row[1] = cy - bh / 2.0
                row[2] = bw
                row[3] = bh
                for n in range(5):
                    row[4 + 2 * n] = (float(kps_v[idx, 2 * n]) + c) * stride
                    row[4 + 2 * n + 1] = (float(kps_v[idx, 2 * n + 1]) + r) * stride
                row[14] = score
                faces.append(row)

    if not faces:
        return np.zeros((0, 15), dtype=np.float32)
    mat = np.stack(faces, axis=0)
    if mat.shape[0] <= 1:
        return mat

    boxes = [
        (int(mat[i, 0]), int(mat[i, 1]), int(mat[i, 2]), int(mat[i, 3]))
        for i in range(mat.shape[0])
    ]
    scores = [float(mat[i, 14]) for i in range(mat.shape[0])]
    keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold, top_k)
    if keep is None or len(keep) == 0:
        return np.zeros((0, 15), dtype=np.float32)
    if isinstance(keep, np.ndarray):
        keep = keep.flatten().tolist()
    return mat[np.array(keep, dtype=np.int64)]


def _yunet_outputs_from_forward(
    raw_outs: List[np.ndarray], output_metas
) -> Dict[str, np.ndarray]:
    return {meta.name: arr for meta, arr in zip(output_metas, raw_outs)}


class _YunetOrtDetector:
    """YuNet via ONNX Runtime (dynamic input); matches OpenCV FaceDetectorYN decode."""

    def __init__(
        self,
        model_path: Path,
        *,
        ort_providers: List[str],
        score_threshold: float,
        nms_threshold: float,
        top_k: int,
    ) -> None:
        import onnxruntime as ort

        self._score_threshold = float(score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._top_k = int(top_k)
        self._input_w = 0
        self._input_h = 0
        self._pad_w = 0
        self._pad_h = 0
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        self._sess = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=ort_providers
        )
        self._in_name = self._sess.get_inputs()[0].name
        self._out_metas = self._sess.get_outputs()
        self._providers = list(self._sess.get_providers())

    def set_input_size(self, width: int, height: int) -> None:
        self._input_w = int(width)
        self._input_h = int(height)
        self._pad_w, self._pad_h = _pad_to_divisor(self._input_h, self._input_w)

    def detect(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if w != self._input_w or h != self._input_h:
            self.set_input_size(w, h)
        pad = cv2.copyMakeBorder(
            bgr, 0, self._pad_h - h, 0, self._pad_w - w, cv2.BORDER_CONSTANT, value=0
        )
        blob = cv2.dnn.blobFromImage(pad)
        raw = self._sess.run(None, {self._in_name: blob})
        outs = _yunet_outputs_from_forward(raw, self._out_metas)
        return _yunet_postprocess(
            outs,
            pad_w=self._pad_w,
            pad_h=self._pad_h,
            score_threshold=self._score_threshold,
            nms_threshold=self._nms_threshold,
            top_k=self._top_k,
        )


class _YunetCvDnnDetector:
    """YuNet via OpenCV DNN (CPU); same decode as FaceDetectorYN."""

    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float,
        nms_threshold: float,
        top_k: int,
    ) -> None:
        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._score_threshold = float(score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._top_k = int(top_k)
        self._out_names = self._net.getUnconnectedOutLayersNames()
        self._input_w = 0
        self._input_h = 0
        self._pad_w = 0
        self._pad_h = 0

    def set_input_size(self, width: int, height: int) -> None:
        self._input_w = int(width)
        self._input_h = int(height)
        self._pad_w, self._pad_h = _pad_to_divisor(self._input_h, self._input_w)

    def detect(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if w != self._input_w or h != self._input_h:
            self.set_input_size(w, h)
        pad = cv2.copyMakeBorder(
            bgr, 0, self._pad_h - h, 0, self._pad_w - w, cv2.BORDER_CONSTANT, value=0
        )
        blob = cv2.dnn.blobFromImage(pad)
        self._net.setInput(blob)
        raw = self._net.forward(self._out_names)
        outs = {name: arr for name, arr in zip(self._out_names, raw)}
        return _yunet_postprocess(
            outs,
            pad_w=self._pad_w,
            pad_h=self._pad_h,
            score_threshold=self._score_threshold,
            nms_threshold=self._nms_threshold,
            top_k=self._top_k,
        )


def _ensure_arcface_onnx(model_dir: Path) -> Path:
    path = model_dir / ARCFACE_ONNX_NAME
    if path.is_file():
        return path
    model_dir.mkdir(parents=True, exist_ok=True)
    zip_path = model_dir / "buffalo_l.zip"
    if not zip_path.is_file():
        _download(BUFFALO_L_ZIP_URL, zip_path)
    print(f"Extracting {ARCFACE_ONNX_NAME} from buffalo_l.zip ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = next(
            (n for n in zf.namelist() if n.replace("\\", "/").endswith(ARCFACE_ONNX_NAME)),
            None,
        )
        if member is None:
            raise RuntimeError(
                f"Could not find {ARCFACE_ONNX_NAME} inside buffalo_l.zip. "
                "Try deleting buffalo_l.zip and retrying."
            )
        zf.extract(member, model_dir)
    candidates = [p for p in model_dir.rglob(ARCFACE_ONNX_NAME) if p.is_file()]
    if not candidates:
        raise RuntimeError(f"Extraction failed: no {ARCFACE_ONNX_NAME} under {model_dir}")
    extracted = min(candidates, key=lambda p: len(str(p)))
    if extracted.resolve() != path.resolve():
        path.parent.mkdir(parents=True, exist_ok=True)
        extracted.replace(path)
    if not path.is_file():
        raise RuntimeError(f"Failed to place {ARCFACE_ONNX_NAME} at {path}")
    return path


def _similarity_transform_from_5pts(
    src: np.ndarray, dst: np.ndarray
) -> Optional[np.ndarray]:
    """Returns 2x3 affine matrix (partial similarity) or None."""
    m, _ = cv2.estimateAffinePartial2D(
        src.reshape(-1, 1, 2),
        dst.reshape(-1, 1, 2),
        method=cv2.LMEDS,
    )
    if m is None or m.shape != (2, 3):
        return None
    return m


def _align_arcface(rgb: np.ndarray, landmarks_yunet_order: np.ndarray) -> Optional[np.ndarray]:
    """
    landmarks_yunet_order: (5,2) as YuNet: re, le, nt, rcm, lcm.
    """
    re, le, nt, rcm, lcm = landmarks_yunet_order
    src = np.array([le, re, nt, lcm, rcm], dtype=np.float32)
    m = _similarity_transform_from_5pts(src, ARCFACE_DST)
    if m is None:
        return None
    return cv2.warpAffine(
        rgb,
        m,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _arcface_preprocess_batch(aligned_bgr_list: List[np.ndarray]) -> np.ndarray:
    batch = np.stack(aligned_bgr_list, axis=0).astype(np.float32)
    batch = (batch - 127.5) / 128.0
    return np.transpose(batch, (0, 3, 1, 2))


class OnnxFaceAnalyzer:
    """Drop-in style similar to insightface FaceAnalysis.get(rgb) -> list of faces."""

    def __init__(
        self,
        *,
        use_gpu: bool,
        model_dir: Optional[Path] = None,
        det_score_threshold: float = 0.65,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        import onnxruntime as ort

        self._use_gpu_requested = bool(use_gpu)
        self._model_dir = model_dir or default_model_dir()
        yunet_static = _ensure_yunet(self._model_dir)
        yunet_path = _ensure_yunet_dynamic_onnx(yunet_static)
        arc_path = _ensure_arcface_onnx(self._model_dir)

        available = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in available:
            ort_providers: List[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            ort_providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        self._arc_sess = ort.InferenceSession(
            str(arc_path), sess_options=sess_opts, providers=ort_providers
        )
        self._arc_in_name = self._arc_sess.get_inputs()[0].name
        self._arc_out_name = self._arc_sess.get_outputs()[0].name
        self._arc_providers = list(self._arc_sess.get_providers())

        self._det_score_threshold = float(det_score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._top_k = int(top_k)
        self._det_backend = "opencv_dnn_cpu"
        self._det: object
        if yunet_path.name.endswith("_dynamic.onnx"):
            try:
                det = _YunetOrtDetector(
                    yunet_path,
                    ort_providers=ort_providers,
                    score_threshold=det_score_threshold,
                    nms_threshold=nms_threshold,
                    top_k=top_k,
                )
                self._det = det
                if "CUDAExecutionProvider" in det._providers:
                    self._det_backend = "yunet_ort_cuda"
                else:
                    self._det_backend = "yunet_ort_cpu"
            except Exception:
                self._det = _YunetCvDnnDetector(
                    yunet_static,
                    score_threshold=det_score_threshold,
                    nms_threshold=nms_threshold,
                    top_k=top_k,
                )
        else:
            self._det = _YunetCvDnnDetector(
                yunet_static,
                score_threshold=det_score_threshold,
                nms_threshold=nms_threshold,
                top_k=top_k,
            )

    def runtime_summary(self) -> str:
        arc = self._arc_providers[0] if self._arc_providers else "none"
        return (
            f"YuNet={self._det_backend}  ArcFace ORT={arc}  "
            f"gpu_requested={self._use_gpu_requested}"
        )

    def get(self, rgb: np.ndarray) -> List[SimpleNamespace]:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            return []
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self._det.set_input_size(w, h)
        faces = self._det.detect(bgr)
        if faces is None or faces.shape[0] == 0:
            return []

        rows: List[np.ndarray] = []
        landmarks: List[np.ndarray] = []
        for row in faces:
            score = float(row[14])
            if score < self._det_score_threshold:
                continue
            rows.append(row)
            landmarks.append(row[4:14].reshape(5, 2).astype(np.float32))

        if not rows:
            return []

        aligned_list: List[np.ndarray] = []
        keep_idx: List[int] = []
        for i, lm in enumerate(landmarks):
            aligned = _align_arcface(rgb, lm)
            if aligned is None:
                continue
            keep_idx.append(i)
            aligned_list.append(aligned)

        if not aligned_list:
            return []

        chw_batch = _arcface_preprocess_batch(aligned_list)
        emb_batch = self._arc_sess.run(
            [self._arc_out_name], {self._arc_in_name: chw_batch}
        )[0]
        norms = np.linalg.norm(emb_batch, axis=1, keepdims=True) + 1e-8
        emb_batch = (emb_batch / norms).astype(np.float32)

        out: List[SimpleNamespace] = []
        for j, i in enumerate(keep_idx):
            row = rows[i]
            x, y, bw, bh = row[0], row[1], row[2], row[3]
            x1, y1, x2, y2 = float(x), float(y), float(x + bw), float(y + bh)
            out.append(
                SimpleNamespace(
                    bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                    normed_embedding=emb_batch[j],
                )
            )
        return out


def build_face_analyzer(use_gpu: bool):
    return OnnxFaceAnalyzer(use_gpu=use_gpu)


def enroll_identity_embeddings_from_folder(
    app, folder: Path
) -> Tuple[List[np.ndarray], int, List[str]]:
    """
    Returns (normalized_embeddings, num_faces_used, warnings).
    """
    warnings: List[str] = []
    embs: List[np.ndarray] = []
    paths = collect_image_paths(folder)
    if not paths:
        warnings.append(f"No images in {folder}")
        return [], 0, warnings

    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            warnings.append(f"Unreadable image: {path.name}")
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = app.get(rgb)
        face = largest_face(faces)
        if face is None:
            warnings.append(f"No face in {path.name}")
            continue
        embs.append(np.asarray(face.normed_embedding, dtype=np.float32))
    return embs, len(embs), warnings


def enroll_identity_from_folder(app, folder: Path) -> Tuple[Optional[np.ndarray], int, List[str]]:
    """
    Returns (mean_normalized_embedding_or_None, num_faces_used, warnings).
    """
    embs, n_used, warnings = enroll_identity_embeddings_from_folder(app, folder)
    if not embs:
        return None, 0, warnings

    mean = np.mean(np.stack(embs, axis=0), axis=0)
    mean = mean / (float(np.linalg.norm(mean)) + 1e-8)
    return mean.astype(np.float32), n_used, warnings


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.reshape(-1), b.reshape(-1)))


def face_screen_fraction(bbox, frame_hw: Tuple[int, int]) -> float:
    """Heuristic proximity: larger face box relative to frame => likely closer."""
    h, w = frame_hw
    x1, y1, x2, y2 = bbox
    fh = max(float(y2 - y1), 1.0)
    fw = max(float(x2 - x1), 1.0)
    return max(fh / float(h), fw / float(w))


def proximity_band(
    frac: float,
    near_frac: float,
    far_frac: float,
) -> str:
    if frac >= near_frac:
        return "NEAR"
    if frac <= far_frac:
        return "FAR"
    return "MID"


def threat_tier(
    matched: bool,
    proximity: str,
) -> Tuple[str, str, Tuple[int, int, int]]:
    """
    Returns (threat_level, detail, BGR). ASCII only (OpenCV fonts lack Unicode).

    v1: "close / medium / far" is a heuristic from how large the face is in the frame,
    not real depth sensing. Matched = face embedding >= threshold vs enrolled gallery.
    """
    if not matched:
        return "NONE", "", (255, 255, 255)
    if proximity == "NEAR":
        return (
            "HIGH",
            "Enrolled ID matched + CLOSE (v1: large face in frame)",
            (0, 0, 255),
        )
    if proximity == "MID":
        return (
            "MEDIUM",
            "Enrolled ID matched + MEDIUM range (v1: face size)",
            (0, 140, 255),
        )
    return (
        "LOW",
        "Enrolled ID matched + FAR (v1: small face in frame)",
        (80, 200, 80),
    )


def _blend_rect_bgr(
    frame: np.ndarray, x: int, y: int, rw: int, rh: int, color: Tuple[int, int, int], alpha: float
) -> None:
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame.shape[1], x + rw), min(frame.shape[0], y + rh)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    solid = np.empty_like(roi)
    solid[:, :] = color
    blended = (alpha * solid.astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)).astype(np.uint8)
    frame[y1:y2, x1:x2] = blended


def _put_text_line(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float,
    fg: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
    x, y = org
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, font_scale, fg, thickness, cv2.LINE_AA)


def draw_face_hud(
    frame,
    bbox,
    identity_name: str,
    similarity: float,
    match_threshold: float,
    proximity: str,
    threat_level: str,
    threat_detail: str,
    tier_bgr: Tuple[int, int, int],
    *,
    enrolled_confirmed: bool = False,
    confirming: Optional[Tuple[int, int]] = None,
    compact: bool = False,
    box_override_bgr: Optional[Tuple[int, int, int]] = None,
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    if box_override_bgr is not None:
        box_color = box_override_bgr
    elif enrolled_confirmed:
        box_color = tier_bgr
    elif confirming is not None:
        box_color = (0, 220, 255)
    else:
        box_color = (180, 180, 180)
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    bar_h = 40

    # Cosine similarity in [~0,1] for normalized embeddings -> shown as "confidence" %
    sim_pct = max(0.0, min(100.0, similarity * 100.0))
    thr_pct = match_threshold * 100.0
    if compact:
        lines = [
            f"ID: {identity_name}",
            f"Similarity: {sim_pct:.1f}%",
            f"Threat level: {threat_level}",
        ]
        font_scale = 0.48
        line_h = 18
        pad = 7
        max_w = max(
            int(cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)[0][0]) for s in lines
        ) + pad * 2
        panel_h = line_h * len(lines) + pad * 2
        px = max(8, x1)
        py = max(bar_h + 8, y1 - panel_h - 8) if (y1 - panel_h - 8) > (bar_h + 8) else min(h - panel_h - 8, y2 + 8)
        max_w = min(max(max_w, 150), w - px - 8)
        _blend_rect_bgr(frame, px, py, max_w, panel_h, (24, 24, 28), 0.68)
        cv2.rectangle(frame, (px, py), (px + max_w, py + panel_h), box_color, 1, cv2.LINE_AA)
        y_text = py + pad + 13
        for line in lines:
            _put_text_line(frame, line, (px + pad, y_text), font_scale, (245, 245, 248), 1)
            y_text += line_h
        return

    prox_note = {
        "NEAR": "Large in frame (likely closer)",
        "MID": "Medium in frame",
        "FAR": "Small in frame (likely farther)",
    }.get(proximity, proximity)

    lines = [
        f"ID: {identity_name}",
        f"Similarity: {sim_pct:.1f}%   (minimum {thr_pct:.0f}%)",
        f"Range: {proximity}  -  {prox_note}",
    ]
    if confirming is not None:
        a, b = confirming
        lines.append(f"Confirming enrolled ID: {a}/{b} stable frames")
    if threat_detail:
        lines.append(f"Threat level: {threat_level}  -  {threat_detail}")
    else:
        lines.append(f"Threat level: {threat_level}")
    font_scale = 0.58
    line_h = int(22 * font_scale / 0.55) + 4
    pad = 10
    max_w = max(
        int(cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)[0][0]) for s in lines
    ) + pad * 2
    panel_h = line_h * len(lines) + pad * 2
    px = max(8, x1)
    py = max(bar_h + 8, y1 - panel_h - 8) if (y1 - panel_h - 8) > (bar_h + 8) else min(h - panel_h - 8, y2 + 8)
    max_w = min(max(max_w, 200), w - px - 8)

    _blend_rect_bgr(frame, px, py, max_w, panel_h, (24, 24, 28), 0.72)
    cv2.rectangle(frame, (px, py), (px + max_w, py + panel_h), (60, 60, 68), 1, cv2.LINE_AA)

    y_text = py + pad + int(18 * font_scale / 0.55)
    for line in lines:
        _put_text_line(frame, line, (px + pad, y_text), font_scale, (245, 245, 248), 1)
        y_text += line_h

    banner = f"Face ID  |  Threat: {threat_level}"
    _blend_rect_bgr(frame, 0, 0, w, bar_h, (18, 18, 22), 0.85)
    cv2.line(frame, (0, bar_h), (w, bar_h), tier_bgr, 2, cv2.LINE_AA)
    _put_text_line(frame, banner, (12, 28), 0.72, tier_bgr, 1)


