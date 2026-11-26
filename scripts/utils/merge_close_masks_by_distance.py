from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_SOURCE = REPO_ROOT / "data" / "dataset_meta_no33_merged_11_22"
DEFAULT_DESTINATION = REPO_ROOT / "data" / "dataset_meta_no33_merged_11_22_merged_masks"
DEFAULT_CLASS_ID = 1
DEFAULT_DISTANCE_PX = 5.0
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


@dataclass
class LabelObject:
    class_id: int
    coords_norm: List[float]


@dataclass
class PolygonObject:
    class_id: int
    coords_norm: List[float]
    points_px: List[Tuple[float, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge polygons of one class when their minimum point-to-point distance is below a threshold."
    )
    parser.add_argument("--src", default=str(DEFAULT_SOURCE), help="Source YOLO-like dataset with images/ and labels/")
    parser.add_argument("--dst", default=str(DEFAULT_DESTINATION), help="Destination dataset directory to create")
    parser.add_argument("--class-id", type=int, default=DEFAULT_CLASS_ID, help="Class id to scan and merge")
    parser.add_argument(
        "--distance-px",
        type=float,
        default=DEFAULT_DISTANCE_PX,
        help="Merge polygons if min point-to-point distance is below this threshold in pixels",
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


def get_image_size(image_path: Path) -> tuple[int, int]:
    suffix = image_path.suffix.lower()
    if suffix == ".png":
        with image_path.open("rb") as handle:
            signature = handle.read(24)
        if signature[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid PNG signature: {image_path}")
        width = int.from_bytes(signature[16:20], "big")
        height = int.from_bytes(signature[20:24], "big")
        return width, height

    if suffix in {".jpg", ".jpeg"}:
        with image_path.open("rb") as handle:
            data = handle.read()
        if data[:2] != b"\xff\xd8":
            raise ValueError(f"Invalid JPEG signature: {image_path}")
        index = 2
        while index < len(data):
            while index < len(data) and data[index] != 0xFF:
                index += 1
            while index < len(data) and data[index] == 0xFF:
                index += 1
            if index >= len(data):
                break
            marker = data[index]
            index += 1
            if marker in {0xD8, 0xD9}:
                continue
            if index + 2 > len(data):
                break
            segment_length = int.from_bytes(data[index:index + 2], "big")
            if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                start = index + 2
                height = int.from_bytes(data[start + 1:start + 3], "big")
                width = int.from_bytes(data[start + 3:start + 5], "big")
                return width, height
            index += segment_length

    raise ValueError(f"Unsupported image format for size extraction: {image_path}")


def parse_label_file(label_path: Path) -> List[LabelObject]:
    objects: List[LabelObject] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            raise ValueError(f"Malformed label line in {label_path}: {raw_line!r}")
        class_id = int(float(parts[0]))
        coords_norm = [float(value) for value in parts[1:]]
        objects.append(LabelObject(class_id=class_id, coords_norm=coords_norm))
    return objects


def to_polygon_object(obj: LabelObject, width: int, height: int) -> PolygonObject:
    points_px = []
    for index in range(0, len(obj.coords_norm), 2):
        x = obj.coords_norm[index] * width
        y = obj.coords_norm[index + 1] * height
        points_px.append((x, y))
    return PolygonObject(class_id=obj.class_id, coords_norm=obj.coords_norm, points_px=points_px)


def min_distance_between_polygons(first: Sequence[Tuple[float, float]], second: Sequence[Tuple[float, float]]) -> float:
    best = float("inf")
    for x1, y1 in first:
        for x2, y2 in second:
            distance = math.hypot(x1 - x2, y1 - y2)
            if distance < best:
                best = distance
    return best


def polygon_area(points: Sequence[Tuple[float, float]]) -> float:
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def convex_hull(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    unique_points = sorted(set((round(x, 6), round(y, 6)) for x, y in points))
    if len(unique_points) <= 1:
        return [(x, y) for x, y in unique_points]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in unique_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(unique_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    return [(x, y) for x, y in hull]


def build_groups(polygons: List[PolygonObject], distance_px: float) -> List[List[int]]:
    parent = list(range(len(polygons)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(len(polygons)):
        for j in range(i + 1, len(polygons)):
            if min_distance_between_polygons(polygons[i].points_px, polygons[j].points_px) < distance_px:
                union(i, j)

    grouped: dict[int, List[int]] = {}
    for idx in range(len(polygons)):
        root = find(idx)
        grouped.setdefault(root, []).append(idx)
    return list(grouped.values())


def merge_polygons(polygons: List[PolygonObject], width: int, height: int) -> LabelObject:
    merged_points = []
    for polygon in polygons:
        merged_points.extend(polygon.points_px)

    hull = convex_hull(merged_points)
    if len(hull) < 3:
        hull = merged_points[:]

    if len(hull) < 3:
        best_polygon = max(polygons, key=lambda item: polygon_area(item.points_px))
        return LabelObject(class_id=best_polygon.class_id, coords_norm=best_polygon.coords_norm)

    coords_norm: List[float] = []
    for x, y in hull:
        x_norm = min(max(x / width, 0.0), 1.0)
        y_norm = min(max(y / height, 0.0), 1.0)
        coords_norm.extend([x_norm, y_norm])

    return LabelObject(class_id=polygons[0].class_id, coords_norm=coords_norm)


def serialize_objects(objects: Sequence[LabelObject]) -> str:
    lines = []
    for obj in objects:
        parts = [str(obj.class_id)] + [f"{value:.6f}" for value in obj.coords_norm]
        lines.append(" ".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")


def process_dataset(src_images: Path, src_labels: Path, dst_labels: Path, class_id: int, distance_px: float) -> tuple[int, int, int]:
    processed_files = 0
    merged_groups = 0
    merged_objects = 0

    image_lookup = {path.stem: path for path in src_images.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}

    for label_path in sorted(src_labels.glob("*.txt")):
        processed_files += 1
        objects = parse_label_file(label_path)
        image_path = image_lookup.get(label_path.stem)
        if image_path is None:
            raise FileNotFoundError(f"Image not found for label file {label_path.name}")

        width, height = get_image_size(image_path)
        target_objects = [to_polygon_object(obj, width, height) for obj in objects if obj.class_id == class_id]
        other_objects = [obj for obj in objects if obj.class_id != class_id]

        if len(target_objects) < 2:
            output_objects = other_objects + [LabelObject(class_id=obj.class_id, coords_norm=obj.coords_norm) for obj in target_objects]
            (dst_labels / label_path.name).write_text(serialize_objects(output_objects), encoding="utf-8")
            continue

        groups = build_groups(target_objects, distance_px)
        merged_target_objects: List[LabelObject] = []
        for group in groups:
            group_polygons = [target_objects[idx] for idx in group]
            if len(group_polygons) > 1:
                merged_groups += 1
                merged_objects += len(group_polygons) - 1
            merged_target_objects.append(merge_polygons(group_polygons, width, height))

        output_objects = other_objects + merged_target_objects
        (dst_labels / label_path.name).write_text(serialize_objects(output_objects), encoding="utf-8")

    return processed_files, merged_groups, merged_objects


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
    processed_files, merged_groups, merged_objects = process_dataset(
        src_images=src_images,
        src_labels=src_labels,
        dst_labels=dst_labels,
        class_id=args.class_id,
        distance_px=args.distance_px,
    )

    print(f"Source dataset: {src}")
    print(f"Destination dataset: {dst}")
    print(f"Target class id: {args.class_id}")
    print(f"Distance threshold (px): {args.distance_px}")
    print(f"Copied images: {copied_images}")
    print(f"Processed label files: {processed_files}")
    print(f"Merged groups: {merged_groups}")
    print(f"Removed objects through merging: {merged_objects}")


if __name__ == "__main__":
    main()
