from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader

from finetune_new_class import (
    SegMetrics,
    YoloPolygonSegmentationDataset,
    build_datasets,
    build_model,
    evaluate,
    get_class_names,
    read_json,
    resolve_config_path,
    resolve_num_classes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned EndoViT checkpoint on the test split.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to training config JSON")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--image", type=str, default="", help="Path to a single image to evaluate")
    parser.add_argument("--label", type=str, default="", help="Path to a YOLO polygon label for --image")
    parser.add_argument(
        "--render-dir",
        type=str,
        default="",
        help="Directory to save rendered overlays. Defaults to <checkpoint_dir>/test_render",
    )
    parser.add_argument(
        "--max-render",
        type=int,
        default=0,
        help="Maximum number of test images to render. 0 means render all test samples.",
    )
    parser.add_argument(
        "--morph-kernel",
        type=int,
        default=5,
        help="Ellipse kernel size for prediction mask smoothing.",
    )
    parser.add_argument(
        "--min-component-area",
        type=int,
        default=150,
        help="Remove predicted connected components smaller than this area in pixels.",
    )
    return parser.parse_args()


class SingleSampleDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        image_path: Path,
        label_path: Path,
        img_size: int,
        dataset_mean,
        dataset_std,
    ):
        self.samples = [(image_path, label_path)]
        self.image_path = image_path
        self.label_path = label_path
        self.img_size = img_size
        self.mean = dataset_mean
        self.std = dataset_std

    def __len__(self) -> int:
        return 1

    def _render_mask(self, label_path: Path, width: int, height: int) -> Image.Image:
        mask = np.zeros((height, width), dtype=np.uint8)
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 7 or len(parts[1:]) % 2 != 0:
                raise ValueError(f"Invalid YOLO polygon label in {label_path} at line {line_number}")

            class_id = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
            polygon = []
            for x_norm, y_norm in zip(coords[0::2], coords[1::2]):
                x = int(round(min(max(x_norm, 0.0), 1.0) * (width - 1)))
                y = int(round(min(max(y_norm, 0.0), 1.0) * (height - 1)))
                polygon.append([x, y])

            if len(polygon) < 3:
                continue

            cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], color=class_id)

        return Image.fromarray(mask, mode="L")

    def __getitem__(self, idx):
        image = Image.open(self.image_path).convert("RGB")
        width, height = image.size
        mask = self._render_mask(self.label_path, width, height)

        image = TF.resize(image, (self.img_size, self.img_size), Image.BILINEAR)
        mask = TF.resize(mask, (self.img_size, self.img_size), Image.NEAREST)
        image = TF.to_tensor(image)
        image = TF.normalize(image, self.mean, self.std)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        return {"image": image, "mask": mask}


def colorize_mask(mask: np.ndarray, colors: list[tuple[int, int, int]]) -> np.ndarray:
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_id, color in enumerate(colors):
        color_mask[mask == class_id] = color
    return color_mask


def blend(image: np.ndarray, color_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return cv2.addWeighted(image, 1.0 - alpha, color_mask, alpha, 0.0)


def postprocess_mask(mask: np.ndarray, kernel_size: int = 5, min_component_area: int = 150) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    filtered = np.zeros_like(binary)
    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_component_area:
            filtered[labels == label_idx] = 1

    filtered = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel)
    return filtered.astype(np.uint8)


def get_default_colors(num_classes: int) -> list[tuple[int, int, int]]:
    palette = [
        (0, 0, 0),
        (0, 255, 0),
        (255, 0, 0),
        (0, 165, 255),
        (255, 255, 0),
        (255, 0, 255),
    ]
    if num_classes <= len(palette):
        return palette[:num_classes]

    colors = palette[:]
    rng = np.random.default_rng(42)
    while len(colors) < num_classes:
        colors.append(tuple(int(v) for v in rng.integers(0, 256, size=3)))
    return colors


def render_predictions(
    model,
    dataset,
    device: torch.device,
    output_dir: Path,
    class_names: list[str],
    max_render: int = 0,
    morph_kernel: int = 5,
    min_component_area: int = 150,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = get_default_colors(len(class_names))
    render_count = len(dataset) if max_render <= 0 else min(max_render, len(dataset))

    for idx in range(render_count):
        image_path, label_path = dataset.samples[idx]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        if hasattr(dataset, "_render_mask"):
            gt_mask = dataset._render_mask(label_path, width, height)
        else:
            raise TypeError("Dataset must provide a _render_mask(label_path, width, height) method.")

        resized_image = TF.resize(image, (dataset.img_size, dataset.img_size), Image.BILINEAR)
        image_tensor = TF.to_tensor(resized_image)
        image_tensor = TF.normalize(image_tensor, dataset.mean, dataset.std).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(image_tensor)
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        pred_mask = cv2.resize(pred_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        pred_mask = postprocess_mask(
            pred_mask,
            kernel_size=morph_kernel,
            min_component_area=min_component_area,
        )
        gt_mask_np = np.array(gt_mask, dtype=np.uint8)
        image_np = np.array(image, dtype=np.uint8)

        gt_overlay = blend(image_np, colorize_mask(gt_mask_np, colors))
        pred_overlay = blend(image_np, colorize_mask(pred_mask, colors))
        separator = np.full((height, 10, 3), 255, dtype=np.uint8)
        canvas = np.concatenate([image_np, separator, gt_overlay, separator, pred_overlay], axis=1)

        cv2.putText(canvas, "Image", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(canvas, "GT", (width + 30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(
            canvas,
            "Prediction",
            (width * 2 + 40, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

        out_path = output_dir / f"{image_path.stem}_test_vis.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    return render_count


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if bool(args.image) != bool(args.label):
        raise ValueError("Pass both --image and --label together, or neither of them.")

    cfg = read_json(config_path)
    cfg["_config_dir"] = str(config_path.resolve().parent)
    cfg["Model"]["num_classes"] = resolve_num_classes(cfg)
    cfg["Model"]["mae_ckpt"] = resolve_config_path(cfg["Model"]["mae_ckpt"], cfg)
    cfg["Model"]["finetune_ckpt"] = str(checkpoint_path.resolve())
    cfg["Dataset"]["root"] = resolve_config_path(cfg["Dataset"]["root"], cfg)

    device = torch.device(cfg["General"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.image:
        image_path = Path(args.image)
        label_path = Path(args.label)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not label_path.is_file():
            raise FileNotFoundError(f"Label not found: {label_path}")
        test_ds = SingleSampleDataset(
            image_path=image_path,
            label_path=label_path,
            img_size=cfg["Dataset"].get("img_size", 224),
            dataset_mean=cfg["Dataset"].get("mean", [0.3464, 0.2280, 0.2228]),
            dataset_std=cfg["Dataset"].get("std", [0.2520, 0.2128, 0.2093]),
        )
    else:
        _, _, test_ds = build_datasets(cfg)
    loader_kwargs = dict(
        batch_size=cfg["General"].get("batch_size", 8),
        num_workers=cfg["General"].get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = build_model(cfg)
    model.to(device)

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)
    class_names = get_class_names(cfg)
    test_metrics = SegMetrics(cfg["Model"]["num_classes"], device=device)
    result = evaluate(model, test_loader, loss_fn, test_metrics, device, class_names, epoch=0, split="test")

    render_dir = (
        Path(args.render_dir).resolve()
        if args.render_dir
        else checkpoint_path.resolve().parent / "test_render"
    )
    rendered = render_predictions(
        model,
        test_ds,
        device,
        render_dir,
        class_names,
        args.max_render,
        morph_kernel=args.morph_kernel,
        min_component_area=args.min_component_area,
    )

    metrics_path = render_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"class_names": class_names, "test": result, "image": args.image, "label": args.label}, f, indent=2)

    print(f"Rendered test images: {rendered}")
    print(f"Render dir: {render_dir}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
