"""
Merge Suspect2 straight + right + left galleries into one folder (flat, unique names).
Does not modify source folders or any Ahmed data.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from face_gallery_match_core import collect_image_paths

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "violator_gallery" / "Suspect2_clean_all_poses"

SOURCES = [
    ("straight", SCRIPT_DIR / "violator_gallery" / "Suspect_2" / "Suspect2_straight_face"),
    ("right", SCRIPT_DIR / "violator_gallery" / "Suspect_2" / "Suspect2_Right_Side1"),
    ("left", SCRIPT_DIR / "violator_gallery" / "Suspect_2" / "Suspect2_Left_Side"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for tag, src in SOURCES:
        if not src.is_dir():
            raise SystemExit(f"Missing source folder: {src}")
        paths = collect_image_paths(src)
        print(f"{tag}: {len(paths)} images from {src.name}")
        for i, p in enumerate(paths, start=1):
            dest_name = f"{tag}_{p.stem}_{i:05d}{p.suffix.lower()}"
            dest = OUT_DIR / dest_name
            if not dest.is_file():
                shutil.copy2(p, dest)
            total += 1
    n_out = len(collect_image_paths(OUT_DIR))
    print(f"\nMerged gallery: {OUT_DIR}")
    print(f"Files written/checked: {total} | images in output: {n_out}")


if __name__ == "__main__":
    main()
