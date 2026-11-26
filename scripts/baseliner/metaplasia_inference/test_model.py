#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Test script for the metaplasia segmentation model."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from inference import CLASS_NAMES, MetaplasiaSegmentation, TARGET_CLASS_IDS

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class Instance:
    class_id: int
    mask: np.ndarray
    confidence: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate metaplasia segmentation model on images and YOLO-seg labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Path to model weights (.pt)")
    parser.add_argument("--images", required=True, help="Path to image file or directory with images")
    parser.add_argument("--labels", required=True, help="Path to label file or directory with YOLO-seg labels")
    parser.add_argument("--output", default="test_results", help="Directory for reports")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for YOLO")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for YOLO NMS")
    parser.add_argument("--match-iou", type=float, default=0.5, help="IoU threshold to match prediction and label")
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Save images with GT and predicted masks overlaid",
    )
    parser.add_argument(
        "--class-offset",
        default="auto",
        choices=("auto", "0", "1"),
        help="How to align class ids from labels with model classes",
    )
    return parser.parse_args()


def collect_files(path: str | Path, extensions: Iterable[str]) -> list[Path]:
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in extensions:
            raise ValueError(f"Unsupported file extension: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Path not found: {path}")
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions])


def resolve_label_map(label_path: str | Path) -> dict[str, Path]:
    label_path = Path(label_path)
    if label_path.is_file():
        return {label_path.stem: label_path}
    if not label_path.is_dir():
        raise FileNotFoundError(f"Path not found: {label_path}")
    return {p.stem: p for p in sorted(label_path.glob("*.txt"))}


def infer_class_offset(label_ids: list[int], class_offset: str) -> int:
    if class_offset in {"0", "1"}:
        return int(class_offset)
    if not label_ids:
        return 0
    min_id = min(label_ids)
    max_id = max(label_ids)
    if min_id >= 1 and max_id == len(CLASS_NAMES):
        return 1
    return 0


def load_gt_instances(label_file: Path, image_shape: tuple[int, int], class_offset: str) -> list[Instance]:
    h, w = image_shape
    raw_entries: list[tuple[int, list[float]]] = []

    if not label_file.exists():
        return []

    for line_number, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 7 or len(parts[1:]) % 2 != 0:
            raise ValueError(f"Invalid YOLO-seg label format in {label_file} at line {line_number}")
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        raw_entries.append((cls_id, coords))

    offset = infer_class_offset([cls_id for cls_id, _ in raw_entries], class_offset)
    instances: list[Instance] = []

    for cls_id, coords in raw_entries:
        normalized_class_id = cls_id - offset
        if not 0 <= normalized_class_id < len(CLASS_NAMES):
            continue
        if normalized_class_id not in TARGET_CLASS_IDS:
            continue

        polygon = []
        for x_norm, y_norm in zip(coords[0::2], coords[1::2]):
            x = int(round(min(max(x_norm, 0.0), 1.0) * (w - 1)))
            y = int(round(min(max(y_norm, 0.0), 1.0) * (h - 1)))
            polygon.append([x, y])

        if len(polygon) < 3:
            continue

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 1)
        instances.append(Instance(class_id=normalized_class_id, mask=mask))

    return instances


def detections_to_instances(detections: list[dict]) -> list[Instance]:
    instances: list[Instance] = []
    for det in detections:
        mask = (det["mask"] > 0).astype(np.uint8)
        instances.append(
            Instance(
                class_id=int(det["class_id"]),
                mask=mask,
                confidence=float(det["confidence"]),
            )
        )
    return instances


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
    union = np.logical_or(mask_a > 0, mask_b > 0).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def match_instances(preds: list[Instance], gts: list[Instance], match_iou: float) -> dict:
    matched_gt: set[int] = set()
    matches: list[dict] = []
    per_class = {
        class_id: {"tp": 0, "fp": 0, "fn": 0, "matched_ious": []}
        for class_id in range(len(CLASS_NAMES))
    }

    ordered_preds = sorted(preds, key=lambda item: item.confidence if item.confidence is not None else 0.0, reverse=True)

    for pred in ordered_preds:
        best_idx = None
        best_iou = 0.0
        for gt_idx, gt in enumerate(gts):
            if gt_idx in matched_gt or gt.class_id != pred.class_id:
                continue
            current_iou = mask_iou(pred.mask, gt.mask)
            if current_iou > best_iou:
                best_iou = current_iou
                best_idx = gt_idx

        if best_idx is not None and best_iou >= match_iou:
            matched_gt.add(best_idx)
            per_class[pred.class_id]["tp"] += 1
            per_class[pred.class_id]["matched_ious"].append(best_iou)
            matches.append(
                {
                    "class_id": pred.class_id,
                    "confidence": pred.confidence,
                    "iou": best_iou,
                    "status": "tp",
                }
            )
        else:
            per_class[pred.class_id]["fp"] += 1
            matches.append(
                {
                    "class_id": pred.class_id,
                    "confidence": pred.confidence,
                    "iou": best_iou,
                    "status": "fp",
                }
            )

    for gt_idx, gt in enumerate(gts):
        if gt_idx not in matched_gt:
            per_class[gt.class_id]["fn"] += 1

    return {"matches": matches, "per_class": per_class}


def build_semantic_mask(instances: list[Instance], shape: tuple[int, int]) -> np.ndarray:
    semantic = np.zeros(shape, dtype=np.int32)
    for instance in instances:
        semantic[instance.mask > 0] = instance.class_id + 1
    return semantic


def compute_pixel_metrics(preds: list[Instance], gts: list[Instance], shape: tuple[int, int]) -> dict:
    pred_semantic = build_semantic_mask(preds, shape)
    gt_semantic = build_semantic_mask(gts, shape)
    per_class = {}

    for class_id, class_name in enumerate(CLASS_NAMES, start=1):
        pred_mask = pred_semantic == class_id
        gt_mask = gt_semantic == class_id
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        pred_area = pred_mask.sum()
        gt_area = gt_mask.sum()
        iou = float(intersection / union) if union else 1.0
        dice_denominator = pred_area + gt_area
        dice = float((2 * intersection) / dice_denominator) if dice_denominator else 1.0
        per_class[class_name] = {
            "iou": iou,
            "dice": dice,
            "pred_pixels": int(pred_area),
            "gt_pixels": int(gt_area),
        }

    mean_iou = float(np.mean([metrics["iou"] for metrics in per_class.values()]))
    mean_dice = float(np.mean([metrics["dice"] for metrics in per_class.values()]))
    return {"per_class": per_class, "mean_iou": mean_iou, "mean_dice": mean_dice}


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def build_overlay(image: np.ndarray, instances: list[Instance], alpha: float = 0.35) -> np.ndarray:
    overlay = image.copy()
    green = (0, 255, 0)

    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for instance in instances:
        combined_mask = np.maximum(combined_mask, instance.mask.astype(np.uint8))

    colored = np.zeros_like(image)
    colored[combined_mask > 0] = green
    overlay = cv2.addWeighted(image, 1.0 - alpha, colored, alpha, 0)

    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, green, 2)

    return overlay


def save_visualization(
    image_path: Path,
    image: np.ndarray,
    gt_instances: list[Instance],
    pred_instances: list[Instance],
    output_dir: Path,
) -> Path:
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    gt_overlay = build_overlay(image, gt_instances)
    pred_overlay = build_overlay(image, pred_instances)
    separator = np.full((image.shape[0], 10, 3), 255, dtype=np.uint8)
    canvas = np.concatenate([image, separator, gt_overlay, separator, pred_overlay], axis=1)

    cv2.putText(canvas, "Image", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(canvas, "GT", (image.shape[1] + 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(
        canvas,
        "Prediction",
        (image.shape[1] * 2 + 28, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    out_path = vis_dir / f"{image_path.stem}_vis.png"
    cv2.imwrite(str(out_path), canvas)
    return out_path


def summarize_class_metrics(per_class_counts: dict[int, dict]) -> dict[str, dict]:
    summary = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        stats = per_class_counts[class_id]
        tp = stats["tp"]
        fp = stats["fp"]
        fn = stats["fn"]
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        matched_ious = stats["matched_ious"]
        summary[class_name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "matched_mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        }
    return summary


def main() -> None:
    args = parse_args()

    image_files = collect_files(args.images, IMAGE_EXTENSIONS)
    label_map = resolve_label_map(args.labels)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = MetaplasiaSegmentation(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
    )

    all_rows = []
    aggregate_counts = {
        class_id: {"tp": 0, "fp": 0, "fn": 0, "matched_ious": []}
        for class_id in range(len(CLASS_NAMES))
    }
    aggregate_pixel_metrics = {
        class_name: {"iou": [], "dice": [], "pred_pixels": [], "gt_pixels": []}
        for class_name in CLASS_NAMES
    }
    pixel_iou_values = []
    pixel_dice_values = []
    processed = 0
    missing_labels = []
    saved_visualizations = []

    for image_path in image_files:
        label_file = label_map.get(image_path.stem)
        if label_file is None:
            missing_labels.append(image_path.name)
            print(f"[skip] No label found for {image_path.name}")
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] Failed to read image {image_path}")
            continue

        gt_instances = load_gt_instances(label_file, image.shape[:2], args.class_offset)
        prediction = evaluator.predict(image_path)
        pred_instances = detections_to_instances(prediction["detections"])

        matched = match_instances(pred_instances, gt_instances, args.match_iou)
        pixel_metrics = compute_pixel_metrics(pred_instances, gt_instances, image.shape[:2])

        for class_id in range(len(CLASS_NAMES)):
            aggregate_counts[class_id]["tp"] += matched["per_class"][class_id]["tp"]
            aggregate_counts[class_id]["fp"] += matched["per_class"][class_id]["fp"]
            aggregate_counts[class_id]["fn"] += matched["per_class"][class_id]["fn"]
            aggregate_counts[class_id]["matched_ious"].extend(matched["per_class"][class_id]["matched_ious"])
        for class_name, metrics in pixel_metrics["per_class"].items():
            aggregate_pixel_metrics[class_name]["iou"].append(metrics["iou"])
            aggregate_pixel_metrics[class_name]["dice"].append(metrics["dice"])
            aggregate_pixel_metrics[class_name]["pred_pixels"].append(metrics["pred_pixels"])
            aggregate_pixel_metrics[class_name]["gt_pixels"].append(metrics["gt_pixels"])

        pixel_iou_values.append(pixel_metrics["mean_iou"])
        pixel_dice_values.append(pixel_metrics["mean_dice"])
        processed += 1

        tp_total = sum(stats["tp"] for stats in matched["per_class"].values())
        fp_total = sum(stats["fp"] for stats in matched["per_class"].values())
        fn_total = sum(stats["fn"] for stats in matched["per_class"].values())
        precision = safe_div(tp_total, tp_total + fp_total)
        recall = safe_div(tp_total, tp_total + fn_total)
        f1 = safe_div(2 * precision * recall, precision + recall)

        all_rows.append(
            {
                "image": image_path.name,
                "label": label_file.name,
                "gt_instances": len(gt_instances),
                "pred_instances": len(pred_instances),
                "tp": tp_total,
                "fp": fp_total,
                "fn": fn_total,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "pixel_mean_iou": pixel_metrics["mean_iou"],
                "pixel_mean_dice": pixel_metrics["mean_dice"],
            }
        )

        if args.save_vis:
            vis_path = save_visualization(
                image_path=image_path,
                image=image,
                gt_instances=gt_instances,
                pred_instances=pred_instances,
                output_dir=output_dir,
            )
            saved_visualizations.append(str(vis_path))

        print(
            f"[ok] {image_path.name}: gt={len(gt_instances)} pred={len(pred_instances)} "
            f"TP={tp_total} FP={fp_total} FN={fn_total} F1={f1:.4f}"
        )

    class_summary = summarize_class_metrics(aggregate_counts)
    total_tp = sum(aggregate_counts[class_id]["tp"] for class_id in TARGET_CLASS_IDS)
    total_fp = sum(aggregate_counts[class_id]["fp"] for class_id in TARGET_CLASS_IDS)
    total_fn = sum(aggregate_counts[class_id]["fn"] for class_id in TARGET_CLASS_IDS)
    precision = safe_div(total_tp, total_tp + total_fp)
    recall = safe_div(total_tp, total_tp + total_fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    summary = {
        "model": str(Path(args.model).resolve()),
        "images_path": str(Path(args.images).resolve()),
        "labels_path": str(Path(args.labels).resolve()),
        "processed_images": processed,
        "skipped_missing_labels": missing_labels,
        "settings": {
            "conf": args.conf,
            "iou": args.iou,
            "match_iou": args.match_iou,
            "class_offset": args.class_offset,
        },
        "object_metrics": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "per_class": class_summary,
        },
        "pixel_metrics": {
            "dataset_mean_iou": float(np.mean(pixel_iou_values)) if pixel_iou_values else 0.0,
            "dataset_mean_dice": float(np.mean(pixel_dice_values)) if pixel_dice_values else 0.0,
            "per_class": {
                class_name: {
                    "iou": float(np.mean(values["iou"])) if values["iou"] else 0.0,
                    "dice": float(np.mean(values["dice"])) if values["dice"] else 0.0,
                    "pred_pixels": int(np.sum(values["pred_pixels"])) if values["pred_pixels"] else 0,
                    "gt_pixels": int(np.sum(values["gt_pixels"])) if values["gt_pixels"] else 0,
                }
                for class_name, values in aggregate_pixel_metrics.items()
            },
        },
        "visualizations": {
            "enabled": args.save_vis,
            "saved": saved_visualizations,
        },
    }

    csv_path = output_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "image",
            "label",
            "gt_instances",
            "pred_instances",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "pixel_mean_iou",
            "pixel_mean_dice",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    print(f"Processed images: {processed}")
    print(f"Object precision: {precision:.4f}")
    print(f"Object recall:    {recall:.4f}")
    print(f"Object F1:        {f1:.4f}")
    print(f"Pixel mean IoU:   {summary['pixel_metrics']['dataset_mean_iou']:.4f}")
    print(f"Pixel mean Dice:  {summary['pixel_metrics']['dataset_mean_dice']:.4f}")
    print("Per-class object metrics:")
    for class_name, metrics in summary["object_metrics"]["per_class"].items():
        print(
            f"  {class_name}: "
            f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} "
            f"Precision={metrics['precision']:.4f} Recall={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} MatchedIoU={metrics['matched_mean_iou']:.4f}"
        )
    print("Per-class pixel metrics:")
    for class_name, metrics in summary["pixel_metrics"].get("per_class", {}).items():
        print(
            f"  {class_name}: "
            f"IoU={metrics['iou']:.4f} Dice={metrics['dice']:.4f} "
            f"PredPixels={metrics['pred_pixels']} GTPixels={metrics['gt_pixels']}"
        )
    print(f"CSV report:  {csv_path}")
    print(f"JSON report: {json_path}")
    if args.save_vis:
        print(f"Visualizations: {output_dir / 'visualizations'}")


if __name__ == "__main__":
    main()
