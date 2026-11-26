from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_SOURCE = REPO_ROOT / "data" / "dataset_meta_no33"
DEFAULT_DESTINATION = REPO_ROOT / "data" / "dataset_meta_no33_merged_11_22"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
DEFAULT_MAPPING = {1: 1, 2: 1}


def parse_mapping(values: list[str]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for item in values:
        if ":" not in item:
            raise ValueError(f"Invalid mapping '{item}'. Expected SRC:DST.")
        src_text, dst_text = item.split(":", 1)
        mapping[int(src_text)] = int(dst_text)
    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a new YOLO-like dataset with remapped class ids."
    )
    parser.add_argument("--src", default=str(DEFAULT_SOURCE), help="Source dataset with images/ and labels/")
    parser.add_argument("--dst", default=str(DEFAULT_DESTINATION), help="Destination dataset to create")
    parser.add_argument(
        "--map",
        nargs="+",
        default=[f"{src}:{dst}" for src, dst in DEFAULT_MAPPING.items()],
        help="Class id remapping in SRC:DST format. Example: --map 1:1 2:1",
    )
    parser.add_argument(
        "--clear-dst",
        action="store_true",
        help="Delete destination dataset first if it already exists",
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


def remap_label_files(src_labels: Path, dst_labels: Path, mapping: dict[int, int]) -> tuple[int, int, int]:
    processed_files = 0
    remapped_objects = 0
    total_objects = 0

    for label_path in sorted(src_labels.glob("*.txt")):
        processed_files += 1
        output_lines: list[str] = []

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

            new_class_id = mapping.get(class_id, class_id)
            if new_class_id != class_id:
                remapped_objects += 1
            total_objects += 1
            output_lines.append(" ".join([str(new_class_id), *parts[1:]]))

        output = "\n".join(output_lines)
        if output:
            output += "\n"
        (dst_labels / label_path.name).write_text(output, encoding="utf-8")

    return processed_files, total_objects, remapped_objects


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    mapping = parse_mapping(args.map)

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
    processed_files, total_objects, remapped_objects = remap_label_files(src_labels, dst_labels, mapping)

    print(f"Source dataset: {src}")
    print(f"Destination dataset: {dst}")
    print(f"Class mapping: {mapping}")
    print(f"Copied images: {copied_images}")
    print(f"Processed label files: {processed_files}")
    print(f"Total objects: {total_objects}")
    print(f"Remapped objects: {remapped_objects}")


if __name__ == "__main__":
    main()
