"""Batch gallery audit: centroid + NN counts at 87% and 90%."""
from pathlib import Path

import numpy as np

from face_gallery_match_core import build_face_analyzer, collect_image_paths, enroll_identity_embeddings_from_folder

FOLDERS = [
    Path(r"W:\CO-OP_GDRFA_SMARTGLASSES\Fraud-Detection-Smart-Glasses\violator_gallery\Suspect_3\Suspect3_Straight"),
    Path(r"W:\CO-OP_GDRFA_SMARTGLASSES\Fraud-Detection-Smart-Glasses\violator_gallery\Suspect_3\Suspect3_Right"),
    Path(r"W:\CO-OP_GDRFA_SMARTGLASSES\Fraud-Detection-Smart-Glasses\violator_gallery\Suspect_3\Suspect3_Left"),
]


def audit_folder(app, folder: Path) -> None:
    print(f"\n{'=' * 60}")
    print(f"Folder: {folder.name}  ({folder})")
    paths = collect_image_paths(folder)
    print(f"Image files: {len(paths)}")
    embs, _, warns = enroll_identity_embeddings_from_folder(app, folder)
    print(f"Embeddings: {len(embs)}  warnings: {len(warns)}")
    if len(embs) < 2:
        print("Too few embeddings for NN stats.")
        return
    E = np.stack(embs, axis=0).astype(np.float32)
    cent = E.mean(axis=0)
    cent = cent / (float(np.linalg.norm(cent)) + 1e-8)
    cs = E @ cent
    S = E @ E.T
    np.fill_diagonal(S, -1.0)
    nn = S.max(axis=1)

    print("--- Centroid cosine ---")
    print(f"  min / max / mean: {float(cs.min()):.4f}  {float(cs.max()):.4f}  {float(cs.mean()):.4f}")
    for thr in (0.90, 0.87):
        n = int((cs >= thr - 1e-6).sum())
        print(f"  >= {thr:.0%}: {n} / {len(cs)}")

    print("--- Nearest neighbor ---")
    print(f"  min / max / mean: {float(nn.min()):.4f}  {float(nn.max()):.4f}  {float(nn.mean()):.4f}")
    for thr in (0.90, 0.87):
        n = int((nn >= thr - 1e-6).sum())
        print(f"  >= {thr:.0%}: {n} / {len(nn)}")


def main() -> None:
    print("Loading face models...")
    app = build_face_analyzer(True)
    for folder in FOLDERS:
        if not folder.is_dir():
            print(f"MISSING: {folder}")
            continue
        audit_folder(app, folder)


if __name__ == "__main__":
    main()
