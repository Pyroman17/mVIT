from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "dataset_meta"
DEFAULT_MIN_AREA_PX = 100.0
DEFAULT_MAX_VERTICES_FOR_OUTLIER = 4
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect statistics for a YOLO-like polygon dataset."
    )
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to dataset directory containing images/, labels/ and data_config.yaml",
    )
    parser.add_argument(
        "--min-area-px",
        type=float,
        default=DEFAULT_MIN_AREA_PX,
        help="Polygon area threshold in pixels for small-area outliers.",
    )
    parser.add_argument(
        "--max-vertices-outlier",
        type=int,
        default=DEFAULT_MAX_VERTICES_FOR_OUTLIER,
        help="Treat polygons with this many vertices or fewer as outliers.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of human-readable tables.",
    )
    return parser.parse_args()


def parse_inline_name_list(raw_value: str) -> list[str]:
    value = raw_value.strip()
    if not (value.startswith("[") and value.endswith("]")):
        return []
    inner = value[1:-1].strip()
    if not inner:
        return []
    return [item.strip().strip("\"'") for item in inner.split(",")]


def load_class_names(config_path: Path) -> list[str]:
    if not config_path.exists():
        return []

    lines = config_path.read_text(encoding="utf-8").splitlines()
    names: list[str] = []

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("names:"):
            continue

        inline_value = stripped.split(":", 1)[1].strip()
        if inline_value:
            return parse_inline_name_list(inline_value)

        for nested in lines[index + 1:]:
            nested_stripped = nested.strip()
            if not nested_stripped:
                continue
            if not nested.lstrip().startswith("-"):
                break
            names.append(nested_stripped[1:].strip().strip("\"'"))
        return names

    return []


def build_image_index(images_dir: Path) -> dict[str, tuple[int, int]]:
    image_index: dict[str, tuple[int, int]] = {}
    for image_path in images_dir.iterdir():
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image_index[image_path.stem] = get_image_size(image_path)
    return image_index


def get_image_size(image_path: Path) -> tuple[int, int]:
    suffix = image_path.suffix.lower()
    if suffix == ".png":
        return get_png_size(image_path)
    if suffix in {".jpg", ".jpeg"}:
        return get_jpeg_size(image_path)
    raise ValueError(f"Unsupported image format for size extraction: {image_path}")


def get_png_size(image_path: Path) -> tuple[int, int]:
    with image_path.open("rb") as handle:
        signature = handle.read(24)
    if signature[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {image_path}")
    width = int.from_bytes(signature[16:20], "big")
    height = int.from_bytes(signature[20:24], "big")
    return width, height


def get_jpeg_size(image_path: Path) -> tuple[int, int]:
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
        if segment_length < 2 or index + segment_length > len(data):
            break

        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            start = index + 2
            if start + 5 >= len(data):
                break
            height = int.from_bytes(data[start + 1:start + 3], "big")
            width = int.from_bytes(data[start + 3:start + 5], "big")
            return width, height

        index += segment_length

    raise ValueError(f"Could not determine JPEG size: {image_path}")


def polygon_area(points: list[tuple[float, float]]) -> float:
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(statistics.fmean(values)) if values else 0.0


def safe_median(values: Iterable[float]) -> float:
    values = list(values)
    return float(statistics.median(values)) if values else 0.0


def summarize_class(
    class_id: int,
    class_name: str,
    areas_px: list[float],
    vertex_counts: list[int],
    outlier_flags: list[bool],
    tiny_flags: list[bool],
    low_vertex_flags: list[bool],
) -> dict[str, float | int | str]:
    sorted_areas = sorted(areas_px)
    total = len(areas_px)
    outliers = sum(outlier_flags)
    tiny = sum(tiny_flags)
    low_vertex = sum(low_vertex_flags)
    return {
        "class_id": class_id,
        "class_name": class_name,
        "objects": total,
        "avg_area_px": round(safe_mean(areas_px), 2),
        "median_area_px": round(safe_median(areas_px), 2),
        "min_area_px": round(sorted_areas[0], 2) if sorted_areas else 0.0,
        "p95_area_px": round(percentile(sorted_areas, 0.95), 2),
        "max_area_px": round(sorted_areas[-1], 2) if sorted_areas else 0.0,
        "avg_vertices": round(safe_mean(vertex_counts), 2),
        "min_vertices": min(vertex_counts) if vertex_counts else 0,
        "max_vertices": max(vertex_counts) if vertex_counts else 0,
        "outliers_total": outliers,
        "outliers_pct": round((outliers / total) * 100.0, 2) if total else 0.0,
        "small_area_outliers": tiny,
        "small_area_outliers_pct": round((tiny / total) * 100.0, 2) if total else 0.0,
        "low_vertex_outliers": low_vertex,
        "low_vertex_outliers_pct": round((low_vertex / total) * 100.0, 2) if total else 0.0,
    }


def collect_stats(dataset_dir: Path, min_area_px: float, max_vertices_outlier: int) -> dict[str, object]:
    labels_dir = dataset_dir / "labels"
    images_dir = dataset_dir / "images"
    config_path = dataset_dir / "data_config.yaml"

    class_names = load_class_names(config_path)
    image_sizes = build_image_index(images_dir)

    per_class_areas: defaultdict[int, list[float]] = defaultdict(list)
    per_class_vertices: defaultdict[int, list[int]] = defaultdict(list)
    per_class_outliers: defaultdict[int, list[bool]] = defaultdict(list)
    per_class_small_area: defaultdict[int, list[bool]] = defaultdict(list)
    per_class_low_vertex: defaultdict[int, list[bool]] = defaultdict(list)

    label_files = sorted(labels_dir.glob("*.txt"))
    missing_images = []
    malformed_lines = []
    class_counter: Counter[int] = Counter()

    for label_path in label_files:
        image_key = label_path.stem
        image_size = image_sizes.get(image_key)
        if image_size is None:
            missing_images.append(label_path.name)
            continue
        width, height = image_size

        for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                malformed_lines.append(f"{label_path.name}:{line_number}")
                continue

            try:
                class_id = int(float(parts[0]))
                coordinates = [float(value) for value in parts[1:]]
            except ValueError:
                malformed_lines.append(f"{label_path.name}:{line_number}")
                continue

            points = []
            for index in range(0, len(coordinates), 2):
                x = coordinates[index] * width
                y = coordinates[index + 1] * height
                points.append((x, y))

            vertex_count = len(points)
            area_px = polygon_area(points)
            is_low_vertex_outlier = vertex_count <= max_vertices_outlier
            is_small_area_outlier = area_px < min_area_px
            is_outlier = is_low_vertex_outlier or is_small_area_outlier

            class_counter[class_id] += 1
            per_class_areas[class_id].append(area_px)
            per_class_vertices[class_id].append(vertex_count)
            per_class_outliers[class_id].append(is_outlier)
            per_class_small_area[class_id].append(is_small_area_outlier)
            per_class_low_vertex[class_id].append(is_low_vertex_outlier)

    known_class_count = max(len(class_names), max(class_counter.keys(), default=-1) + 1)
    class_stats = []
    for class_id in range(known_class_count):
        class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
        class_stats.append(
            summarize_class(
                class_id=class_id,
                class_name=class_name,
                areas_px=per_class_areas[class_id],
                vertex_counts=per_class_vertices[class_id],
                outlier_flags=per_class_outliers[class_id],
                tiny_flags=per_class_small_area[class_id],
                low_vertex_flags=per_class_low_vertex[class_id],
            )
        )

    total_objects = sum(item["objects"] for item in class_stats)
    total_outliers = sum(item["outliers_total"] for item in class_stats)

    return {
        "dataset_dir": str(dataset_dir),
        "images_found": len(image_sizes),
        "label_files_found": len(label_files),
        "classes": class_stats,
        "summary": {
            "total_objects": total_objects,
            "total_outliers": total_outliers,
            "total_outliers_pct": round((total_outliers / total_objects) * 100.0, 2) if total_objects else 0.0,
            "min_area_px_threshold": min_area_px,
            "max_vertices_outlier_threshold": max_vertices_outlier,
            "missing_images_for_labels": missing_images,
            "malformed_lines": malformed_lines,
        },
    }


def print_human_readable(stats: dict[str, object]) -> None:
    summary = stats["summary"]
    print(f"Dataset: {stats['dataset_dir']}")
    print(f"Images found: {stats['images_found']}")
    print(f"Label files found: {stats['label_files_found']}")
    print(f"Total objects: {summary['total_objects']}")
    print(
        "Outlier thresholds: "
        f"vertices <= {summary['max_vertices_outlier_threshold']}, "
        f"area < {summary['min_area_px_threshold']} px^2"
    )
    print(f"Total outliers: {summary['total_outliers']} ({summary['total_outliers_pct']}%)")
    print()

    header = (
        f"{'id':>2}  {'class':<15} {'objects':>8} {'avg_area':>12} {'median':>12} "
        f"{'min':>10} {'p95':>12} {'max':>12} {'avg_v':>8} {'outliers':>12} {'tiny':>10} {'3-4 pts':>10}"
    )
    print(header)
    print("-" * len(header))
    for item in stats["classes"]:
        print(
            f"{item['class_id']:>2}  {item['class_name'][:15]:<15} {item['objects']:>8} "
            f"{item['avg_area_px']:>12.2f} {item['median_area_px']:>12.2f} "
            f"{item['min_area_px']:>10.2f} {item['p95_area_px']:>12.2f} {item['max_area_px']:>12.2f} "
            f"{item['avg_vertices']:>8.2f} "
            f"{item['outliers_total']:>5} ({item['outliers_pct']:>5.1f}%) "
            f"{item['small_area_outliers']:>5} ({item['small_area_outliers_pct']:>5.1f}%) "
            f"{item['low_vertex_outliers']:>5} ({item['low_vertex_outliers_pct']:>5.1f}%)"
        )

    if summary["missing_images_for_labels"]:
        print()
        print("Missing images for labels:")
        for item in summary["missing_images_for_labels"]:
            print(f"  - {item}")

    if summary["malformed_lines"]:
        print()
        print("Malformed label lines:")
        for item in summary["malformed_lines"]:
            print(f"  - {item}")


def main() -> None:
    args = parse_args()
    stats = collect_stats(
        dataset_dir=Path(args.dataset_dir),
        min_area_px=args.min_area_px,
        max_vertices_outlier=args.max_vertices_outlier,
    )
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print_human_readable(stats)


if __name__ == "__main__":
    main()
