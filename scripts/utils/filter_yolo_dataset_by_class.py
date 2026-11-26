from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_SOURCE = REPO_ROOT / "data" / "dataset_meta"
DEFAULT_DESTINATION = REPO_ROOT / "data" / "dataset_meta_no33"
DEFAULT_CLASS_ID = 3
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a filtered YOLO-like dataset with one class removed from all labels."
    )
    parser.add_argument(
        "--src",
        default=str(DEFAULT_SOURCE),
        help="Source dataset directory containing images/ and labels/",
    )
    parser.add_argument(
        "--dst",
        default=str(DEFAULT_DESTINATION),
        help="Destination dataset directory to create next to the source dataset",
    )
    parser.add_argument(
        "--remove-class-id",
        type=int,
        default=DEFAULT_CLASS_ID,
        help="Class id to remove from every label file",
    )
    parser.add_argument(
        "--clear-dst",
        action="store_true",
        help="Delete the destination dataset first if it already exists",
    )
    return parser.parse_args()


def validate_dataset(dataset_dir: Path) -> tuple[Path, Path]:
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Expected images/ and labels/ in {dataset_dir}")
    return images_dir, labels_dir


def copy_images(src_images: Path, dst_images: Path) -> int:
    copied = 0
    for image_path in src_images.iterdir():
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        shutil.copy2(image_path, dst_images / image_path.name)
        copied += 1
    return copied


def filter_label_files(src_labels: Path, dst_labels: Path, remove_class_id: int) -> tuple[int, int, int, int]:
    processed_files = 0
    kept_objects = 0
    removed_objects = 0
    empty_label_files = 0

    for label_path in sorted(src_labels.glob("*.txt")):
        processed_files += 1
        kept_lines: list[str] = []

        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if not parts:
                continue

            try:
                class_id = int(float(parts[0]))
            except ValueError as exc:
                raise ValueError(f"Malformed label line in {label_path}: {raw_line!r}") from exc

            if class_id == remove_class_id:
                removed_objects += 1
                continue

            kept_lines.append(line)
            kept_objects += 1

        output = "\n".join(kept_lines)
        if output:
            output += "\n"
        else:
            empty_label_files += 1

        (dst_labels / label_path.name).write_text(output, encoding="utf-8")

    return processed_files, kept_objects, removed_objects, empty_label_files


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)

    src_images, src_labels = validate_dataset(src)

    if dst.exists():
        if args.clear_dst:
            shutil.rmtree(dst)
        elif any(dst.iterdir()):
            raise FileExistsError(
                f"Destination already exists and is not empty: {dst}. Use --clear-dst to recreate it."
            )

    dst.mkdir(parents=True, exist_ok=True)
    dst_images = dst / "images"
    dst_labels = dst / "labels"
    dst_images.mkdir(exist_ok=True)
    dst_labels.mkdir(exist_ok=True)

    config_path = src / "data_config.yaml"
    if config_path.exists():
        shutil.copy2(config_path, dst / "data_config.yaml")

    copied_images = copy_images(src_images, dst_images)
    processed_files, kept_objects, removed_objects, empty_label_files = filter_label_files(
        src_labels=src_labels,
        dst_labels=dst_labels,
        remove_class_id=args.remove_class_id,
    )

    print(f"Source dataset: {src}")
    print(f"Destination dataset: {dst}")
    print(f"Removed class id: {args.remove_class_id}")
    print(f"Copied images: {copied_images}")
    print(f"Processed label files: {processed_files}")
    print(f"Removed objects: {removed_objects}")
    print(f"Remaining objects: {kept_objects}")
    print(f"Empty label files after filtering: {empty_label_files}")


if __name__ == "__main__":
    main()
