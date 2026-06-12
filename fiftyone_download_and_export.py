import argparse
import os

import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone import ViewField as F


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Download a public dataset with suitcase labels using FiftyOne, "
            "filter to images containing suitcases, and export images+labels."
        )
    )
    p.add_argument(
        "--dataset-name",
        default="open-images-v7",
        choices=["coco-2017", "open-images-v7"],
        help="Dataset zoo name (default: open-images-v7)",
    )
    p.add_argument(
        "--split",
        default="validation",
        choices=["validation", "train", "test"],
        help="Which split to download (default: validation)",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=5000,
        help="Max samples to download/load before filtering (default: 5000).",
    )
    p.add_argument(
        "--export-max",
        type=int,
        default=500,
        help="Max suitcase images to export after filtering (default: 500).",
    )
    p.add_argument(
        "--label-field",
        default="ground_truth",
        help="Detection label field name (default: ground_truth for COCO in FiftyOne).",
    )
    p.add_argument(
        "--require-label",
        default="Suitcase",
        help="Label that must be present (default: suitcase).",
    )
    p.add_argument(
        "--exclude-label",
        default="Person",
        help="Label that must be absent (default: person).",
    )
    p.add_argument(
        "--export-dir",
        default=os.path.join("Dataset_extra", "suitcase_only_no_people"),
        help="Where to export the filtered dataset (default: Dataset_extra/suitcase_only_no_people).",
    )
    p.add_argument(
        "--no-app",
        action="store_true",
        help="Don't launch the FiftyOne App (useful on headless systems).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    export_dir = os.path.abspath(args.export_dir)
    os.makedirs(export_dir, exist_ok=True)

    print(
        f"Loading dataset={args.dataset_name} split={args.split} "
        f"max_samples={args.max_samples}..."
    )

    if args.dataset_name == "open-images-v7":
        # Open Images uses "detections" by default in FiftyOne zoo
        dataset = foz.load_zoo_dataset(
            args.dataset_name,
            split=args.split,
            label_types=["detections"],
            max_samples=args.max_samples,
        )
    else:
        dataset = foz.load_zoo_dataset(
            args.dataset_name,
            split=args.split,
            label_types=["detections"],
            max_samples=args.max_samples,
        )

    field_schema = dataset.get_field_schema()
    if args.label_field not in field_schema:
        # Auto-fallback for common zoo datasets (e.g. COCO uses "ground_truth")
        if "ground_truth" in field_schema and args.dataset_name == "coco-2017":
            print(
                f"Label field '{args.label_field}' not found; falling back to 'ground_truth'."
            )
            args.label_field = "ground_truth"
        elif "detections" in field_schema:
            print(
                f"Label field '{args.label_field}' not found; falling back to 'detections'."
            )
            args.label_field = "detections"
        else:
            raise RuntimeError(
                f"Label field '{args.label_field}' not found in dataset. "
                f"Available fields: {list(field_schema.keys())}"
            )

    print(f"Total loaded images: {len(dataset)}")

    required = args.require_label
    excluded = args.exclude_label

    # Exclude any sample that has the excluded label (e.g. Person) based on the
    # original detections for the sample
    view = dataset.match(
        ~(F(f"{args.label_field}.detections").filter(F("label") == excluded).length() > 0)
    )

    # Now keep only required label boxes (e.g. Suitcase) and ensure at least one exists
    view = view.filter_labels(args.label_field, F("label") == required)
    view = view.match(F(f"{args.label_field}.detections").length() > 0)

    if args.export_max > 0:
        view = view.limit(args.export_max)

    print(
        f"Images containing '{required}' and NOT '{excluded}' (after limit): {len(view)}"
    )
    print(f"Exporting to: {export_dir}")

    view.export(
        export_dir=export_dir,
        dataset_type=fo.types.FiftyOneImageDetectionDataset,
        label_field=args.label_field,
    )

    print("Export complete.")

    if args.no_app:
        return

    print("Launching FiftyOne App (close it to exit)...")
    session = fo.launch_app(view)
    session.wait()


if __name__ == "__main__":
    main()

