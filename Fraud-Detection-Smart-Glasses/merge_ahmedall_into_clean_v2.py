"""
Append AHMEDALL batches into Ahmed_clean_all_poses_v2 (flat, unique names).
Does not remove existing v2 images or modify source AHMEDALL folders.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from face_gallery_match_core import collect_image_paths

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "violator_gallery" / "Ahmed_clean_all_poses_v2"

SOURCES = [
    ("ahmedall_straight", SCRIPT_DIR / "violator_gallery" / "AHMEDALL" / "STRAITGHT"),
    ("ahmedall_tilt_left", SCRIPT_DIR / "violator_gallery" / "AHMEDALL" / "Tilt_Left"),
    ("ahmedall_tilt_right", SCRIPT_DIR / "violator_gallery" / "AHMEDALL" / "Tilt_Right"),
]


def main() -> None:
    if not OUT_DIR.is_dir():
        raise SystemExit(f"Target gallery must exist: {OUT_DIR}")
    before = len(collect_image_paths(OUT_DIR))
    print(f"Existing images in v2: {before}")

    added = 0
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
                added += 1

    after = len(collect_image_paths(OUT_DIR))
    print(f"\nTarget gallery: {OUT_DIR}")
    print(f"New files copied: {added} | total images now: {after} (was {before})")


if __name__ == "__main__":
    main()
