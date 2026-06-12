"""
Append *_Extra_Data_2 / *_Extra_Data2 galleries into clean_all_poses training folders.
Does not remove existing images or modify source folders.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from face_gallery_match_core import collect_image_paths

SCRIPT_DIR = Path(__file__).resolve().parent

MERGES = [
    (
        "extra2",
        SCRIPT_DIR / "violator_gallery" / "Ahmed_Extra_Data_2",
        SCRIPT_DIR / "violator_gallery" / "Ahmed_clean_all_poses_v2",
    ),
    (
        "extra2",
        SCRIPT_DIR / "violator_gallery" / "Suspect2_Extra_Data2",
        SCRIPT_DIR / "violator_gallery" / "Suspect2_clean_all_poses",
    ),
    (
        "extra2",
        SCRIPT_DIR / "violator_gallery" / "Suspect3_Extra_Data2",
        SCRIPT_DIR / "violator_gallery" / "Suspect3_clean_all_poses",
    ),
]


def merge_one(tag: str, src: Path, out_dir: Path) -> None:
    if not src.is_dir():
        raise SystemExit(f"Missing source folder: {src}")
    if not out_dir.is_dir():
        raise SystemExit(f"Target gallery must exist: {out_dir}")
    before = len(collect_image_paths(out_dir))
    paths = collect_image_paths(src)
    print(f"\n{out_dir.name} <- {src.name}: {len(paths)} source images (had {before})")
    added = 0
    for i, p in enumerate(paths, start=1):
        dest_name = f"{tag}_{p.stem}_{i:05d}{p.suffix.lower()}"
        dest = out_dir / dest_name
        if not dest.is_file():
            shutil.copy2(p, dest)
            added += 1
    after = len(collect_image_paths(out_dir))
    print(f"  copied {added} new | total now {after}")


def main() -> None:
    for tag, src, out in MERGES:
        merge_one(tag, src, out)
    print("\nAll Extra_Data round-2 galleries merged into clean training folders.")


if __name__ == "__main__":
    main()
