"""
Fine-tuning EndoViT (DPT) for semantic segmentation.

Supported dataset formats:
1. masks
   root/
     train/images, train/masks
     val/images,   val/masks
     test/images,  test/masks

2. yolo_polygon
   root/
     images/*.png|jpg
     labels/*.txt

For yolo_polygon the script builds semantic masks on the fly from YOLO-seg polygons
and creates deterministic train/val/test splits.

Usage:
    python finetune_new_class.py --config config_dataset_meta.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
SEG_MODEL_DIR = SCRIPT_DIR / "finetuning" / "semantic_segmentation" / "model"
PRETRAIN_MAE_DIR = SCRIPT_DIR / "pretraining" / "mae"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SEG_MODEL_DIR))
sys.path.insert(0, str(PRETRAIN_MAE_DIR))
from DPT.dpt.models import DPTSegmentationModel  # noqa: E402

IGNORE_INDEX = 255
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_config_path(path_value: str, cfg: dict, *, create_parent: bool = False) -> str:
    """Resolve config path relative to config file location, then script dir."""
    path = Path(path_value)
    if path.is_absolute():
        resolved = path
    else:
        config_dir = Path(cfg.get("_config_dir", SCRIPT_DIR))
        candidate = (config_dir / path).resolve()
        if candidate.exists():
            resolved = candidate
        else:
            resolved = (SCRIPT_DIR / path).resolve()

    if create_parent:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    return str(resolved)


class BaseSegmentationDataset(Dataset):
    def __init__(
        self,
        split: str,
        img_size: int = 224,
        dataset_mean=(0.3464, 0.2280, 0.2228),
        dataset_std=(0.2520, 0.2128, 0.2093),
    ):
        self.split = split
        self.img_size = img_size
        self.mean = dataset_mean
        self.std = dataset_std

    def _apply_transforms(self, image: Image.Image, mask: Image.Image):
        size = (self.img_size, self.img_size)

        if self.split == "train":
            i, j, h, w = T.RandomResizedCrop.get_params(
                image, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3)
            )
            image = TF.resized_crop(image, i, j, h, w, size, Image.BILINEAR)
            mask = TF.resized_crop(mask, i, j, h, w, size, Image.NEAREST)

            if torch.rand(1) > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
        else:
            image = TF.resize(image, size, Image.BILINEAR)
            mask = TF.resize(mask, size, Image.NEAREST)

        image = TF.to_tensor(image)
        image = TF.normalize(image, self.mean, self.std)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        return image, mask


class SegmentationDataset(BaseSegmentationDataset):
    """Classic dataset with pre-rendered PNG masks."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_size: int = 224,
        dataset_mean=(0.3464, 0.2280, 0.2228),
        dataset_std=(0.2520, 0.2128, 0.2093),
        img_ext: str = ".png",
        mask_ext: str = ".png",
    ):
        super().__init__(split, img_size, dataset_mean, dataset_std)
        self.root = Path(root) / split
        self.img_dir = self.root / "images"
        self.mask_dir = self.root / "masks"
        self.img_ext = img_ext
        self.mask_ext = mask_ext

        self.samples = sorted(p.stem for p in self.img_dir.glob(f"*{img_ext}"))
        if not self.samples:
            raise RuntimeError(
                f"No images found in {self.img_dir}. Check the path and extension '{img_ext}'."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        stem = self.samples[idx]
        image = Image.open(self.img_dir / f"{stem}{self.img_ext}").convert("RGB")
        mask = Image.open(self.mask_dir / f"{stem}{self.mask_ext}")
        image, mask = self._apply_transforms(image, mask)
        return {"image": image, "mask": mask}


class YoloPolygonSegmentationDataset(BaseSegmentationDataset):
    """Build semantic masks from YOLO polygon labels on the fly."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_size: int = 224,
        dataset_mean=(0.3464, 0.2280, 0.2228),
        dataset_std=(0.2520, 0.2128, 0.2093),
        images_dir: str = "images",
        labels_dir: str = "labels",
        split_ratios=(0.7, 0.15, 0.15),
        seed: int = 42,
        allowed_extensions=None,
    ):
        super().__init__(split, img_size, dataset_mean, dataset_std)
        self.root = Path(root)
        self.images_dir = self.root / images_dir
        self.labels_dir = self.root / labels_dir
        self.allowed_extensions = tuple((allowed_extensions or IMAGE_EXTENSIONS))
        self.samples = self._build_split_samples(split_ratios, seed)
        if not self.samples:
            raise RuntimeError(f"No samples found for split='{split}' in {self.root}")

    def _build_split_samples(self, split_ratios, seed: int) -> List[Tuple[Path, Path]]:
        if len(split_ratios) != 3:
            raise ValueError("split_ratios must contain train/val/test fractions")

        images = []
        for ext in self.allowed_extensions:
            images.extend(self.images_dir.glob(f"*{ext}"))
        images = sorted(images)

        samples = []
        for image_path in images:
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                samples.append((image_path, label_path))

        if not samples:
            return []

        ratios = np.asarray(split_ratios, dtype=np.float64)
        ratios = ratios / ratios.sum()

        rng = np.random.default_rng(seed)
        indices = np.arange(len(samples))
        rng.shuffle(indices)
        samples = [samples[i] for i in indices]

        n_total = len(samples)
        train_end = int(round(n_total * ratios[0]))
        val_end = train_end + int(round(n_total * ratios[1]))

        train_end = min(max(train_end, 1), max(n_total - 2, 1)) if n_total >= 3 else min(train_end, n_total)
        val_end = min(max(val_end, train_end + 1), max(n_total - 1, train_end)) if n_total >= 3 else min(val_end, n_total)

        split_map = {
            "train": samples[:train_end],
            "val": samples[train_end:val_end],
            "test": samples[val_end:],
        }

        if not split_map["val"] and split_map["train"]:
            split_map["val"] = [split_map["train"].pop()]
        if not split_map["test"] and split_map["val"]:
            split_map["test"] = [split_map["val"].pop()]
        if not split_map["test"] and split_map["train"]:
            split_map["test"] = [split_map["train"].pop()]

        return split_map[self.split]

    def __len__(self):
        return len(self.samples)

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
        image_path, label_path = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        mask = self._render_mask(label_path, width, height)
        image, mask = self._apply_transforms(image, mask)
        return {"image": image, "mask": mask}


def infer_num_classes_from_yolo(root: Path, labels_dir: str = "labels") -> int:
    label_root = root / labels_dir
    max_class_id = 0
    found_any = False

    for label_path in label_root.glob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            class_id = int(float(line.split()[0]))
            max_class_id = max(max_class_id, class_id)
            found_any = True

    if not found_any:
        raise RuntimeError(f"No YOLO labels found in {label_root}")

    return max_class_id + 1


def build_model(cfg: dict) -> nn.Module:
    model_cfg = cfg["Model"]
    num_classes = model_cfg["num_classes"]
    mae_ckpt = model_cfg.get("mae_ckpt", "")
    freeze_layers = model_cfg.get("freeze_layers", -1)

    mae_hyperparams = {
        "mae_model": "vit_base_patch16",
        "nb_classes": num_classes,
        "drop_path": model_cfg.get("drop_path", 0.1),
        "pool_type": "cls_token",
        "mae_ckpt": mae_ckpt,
        "freeze_weights": freeze_layers,
        "reinit_n_layers": model_cfg.get("reinit_n_layers", -1),
        "return_mae_optimizer_groups": True,
        "mae_weight_decay": model_cfg.get("mae_weight_decay", 0.0),
        "mae_layer_decay": model_cfg.get("mae_layer_decay", 0.65),
    }

    model = DPTSegmentationModel(
        num_classes=num_classes,
        backbone="mae_vitb16_224",
        readout="project",
        features=256,
        use_bn=True,
        mae_hyperparams=mae_hyperparams,
    )

    finetune_ckpt = model_cfg.get("finetune_ckpt", "")
    if finetune_ckpt and Path(finetune_ckpt).is_file():
        state = torch.load(finetune_ckpt, map_location="cpu")
        model_state = state.get("model", state)
        incompatible = model.load_state_dict(model_state, strict=False)
        print(f"[model] Loaded finetune checkpoint: {finetune_ckpt}")
        if incompatible.missing_keys:
            print(f"  missing: {incompatible.missing_keys[:5]} ...")
        if incompatible.unexpected_keys:
            print(f"  unexpected: {incompatible.unexpected_keys[:5]} ...")

    return model


class SegMetrics:
    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX, device="cpu"):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(
            self.num_classes, self.num_classes, dtype=torch.long, device=self.device
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        mask = targets != self.ignore_index
        p = preds[mask]
        t = targets[mask]
        idx = t * self.num_classes + p
        self.confusion += torch.bincount(
            idx, minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        c = self.confusion.float()
        tp = c.diag()
        fp = c.sum(0) - tp
        fn = c.sum(1) - tp

        iou = tp / (tp + fp + fn + 1e-6)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-6)
        acc = tp.sum() / (c.sum() + 1e-6)

        return {
            "mIoU": iou.mean().item() * 100,
            "mDice": dice.mean().item() * 100,
            "PixelAcc": acc.item() * 100,
            "per_class_IoU": iou.cpu().tolist(),
            "per_class_Dice": dice.cpu().tolist(),
        }


class SoftDiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    # def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    #     probs = torch.softmax(logits, dim=1)
    #     valid_mask = targets != self.ignore_index
    #     safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    #     one_hot = torch.nn.functional.one_hot(
    #         safe_targets, num_classes=self.num_classes
    #     ).permute(0, 3, 1, 2).float()
    #     valid_mask = valid_mask.unsqueeze(1)
    #
    #     probs = probs * valid_mask
    #     one_hot = one_hot * valid_mask
    #
    #     dims = (0, 2, 3)
    #     intersection = (probs * one_hot).sum(dims)
    #     denominator = probs.sum(dims) + one_hot.sum(dims)
    #     dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
    #     return 1.0 - dice.mean()
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.long()

        probs = torch.softmax(logits, dim=1)
        valid_mask = (targets != self.ignore_index)

        safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = torch.nn.functional.one_hot(
            safe_targets, num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1).float()
        probs = probs * valid_mask
        one_hot = one_hot * valid_mask

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        denominator = probs.sum(dims) + one_hot.sum(dims)

        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        dice = torch.clamp(dice, min=0.0, max=1.0)

        return 1.0 - dice.mean()


class CombinedSegmentationLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = IGNORE_INDEX,
        class_weights=None,
        ce_weight: float = 1.0,
        dice_weight: float = 0.0,
    ):
        super().__init__()
        weight_tensor = None
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
        self.cross_entropy = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=weight_tensor)
        self.dice_loss = SoftDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.cross_entropy(logits, targets)
        if self.dice_weight <= 0:
            return ce
        dice = self.dice_loss(logits, targets)
        return self.ce_weight * ce + self.dice_weight * dice


def get_class_names(cfg: dict) -> List[str]:
    class_names = cfg["Dataset"].get("class_names", [])
    num_classes = cfg["Model"]["num_classes"]

    if len(class_names) < num_classes:
        class_names = list(class_names) + [f"class_{i}" for i in range(len(class_names), num_classes)]

    return class_names[:num_classes]


def flatten_epoch_metrics(row: dict, class_names: List[str]) -> dict:
    flat = {}
    for key, value in row.items():
        if isinstance(value, list):
            continue
        flat[key] = value

    for idx, class_name in enumerate(class_names):
        safe_name = class_name.replace(" ", "_")
        flat[f"val_iou_{idx}_{safe_name}"] = row["per_class_IoU"][idx]
        flat[f"val_dice_{idx}_{safe_name}"] = row["per_class_Dice"][idx]

    return flat


def save_training_history(out_dir: Path, history: List[dict], class_names: List[str], test_result: dict):
    history_path = out_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump({"history": history, "test": test_result, "class_names": class_names}, f, indent=2)

    jsonl_path = out_dir / "history.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")

    csv_rows = [flatten_epoch_metrics(row, class_names) for row in history]
    csv_path = out_dir / "history.csv"
    if csv_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    summary = {
        "best_epoch": max(history, key=lambda item: item["mIoU"])["epoch"] if history else 0,
        "best_val_mIoU": max((item["mIoU"] for item in history), default=0.0),
        "best_val_mDice": max((item["mDice"] for item in history), default=0.0),
        "best_val_PixelAcc": max((item["PixelAcc"] for item in history), default=0.0),
        "class_names": class_names,
        "test": test_result,
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nHistory saved to {history_path}")
    print(f"Epoch CSV saved to {csv_path}")
    print(f"Epoch JSONL saved to {jsonl_path}")
    print(f"Summary saved to {summary_path}")


def build_loss_fn(cfg: dict, num_classes: int) -> nn.Module:
    train_cfg = cfg["Training"]
    loss_name = train_cfg.get("loss", "cross_entropy").lower()
    class_weights = train_cfg.get("class_weights")
    ce_weight = train_cfg.get("ce_weight", 1.0)
    dice_weight = train_cfg.get("dice_weight", 1.0 if loss_name in {"ce_dice", "combined"} else 0.0)

    if loss_name in {"cross_entropy", "ce"}:
        return CombinedSegmentationLoss(
            num_classes=num_classes,
            ignore_index=IGNORE_INDEX,
            class_weights=class_weights,
            ce_weight=1.0,
            dice_weight=0.0,
        )
    if loss_name in {"ce_dice", "combined"}:
        return CombinedSegmentationLoss(
            num_classes=num_classes,
            ignore_index=IGNORE_INDEX,
            class_weights=class_weights,
            ce_weight=ce_weight,
            dice_weight=dice_weight,
        )
    raise ValueError(f"Unsupported loss type: {loss_name}")


def prepare_visual_batch(dataset, device, max_items: int = 4):
    if not hasattr(dataset, "samples") or not dataset.samples:
        return None

    prepared = []
    item_count = min(max_items, len(dataset.samples))
    for idx in range(item_count):
        sample = dataset[idx]
        image_path, label_path = dataset.samples[idx]
        original_image = Image.open(image_path).convert("RGB")
        width, height = original_image.size
        if hasattr(dataset, "_render_mask"):
            gt_mask = dataset._render_mask(label_path, width, height)
        else:
            gt_mask = Image.fromarray(np.array(sample["mask"].cpu().numpy(), dtype=np.uint8), mode="L")

        prepared.append(
            {
                "tensor_image": sample["image"].unsqueeze(0).to(device, non_blocking=True),
                "original_image": np.array(original_image, dtype=np.uint8),
                "gt_mask": np.array(gt_mask, dtype=np.uint8),
                "size": (width, height),
            }
        )

    return prepared


@torch.no_grad()
def save_epoch_visualization(
    model,
    sample,
    out_dir: Path,
    epoch: int,
    class_names: List[str],
    max_items: int = 4,
):
    if sample is None:
        return

    vis_dir = out_dir / "epoch_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    batch_items = min(max_items, len(sample))
    rows = []
    for idx in range(batch_items):
        item = sample[idx]
        image_np = item["original_image"].copy()
        width, height = item["size"]
        gt_np = item["gt_mask"].astype(np.uint8)

        logits = model(item["tensor_image"])
        pred_np = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        pred_np = cv2.resize(pred_np, (width, height), interpolation=cv2.INTER_NEAREST)

        gt_color = np.zeros_like(image_np)
        pred_color = np.zeros_like(image_np)
        green = (0, 255, 0)
        gt_color[gt_np > 0] = green
        pred_color[pred_np > 0] = green

        gt_overlay = cv2.addWeighted(image_np, 0.6, gt_color, 0.4, 0.0)
        pred_overlay = cv2.addWeighted(image_np, 0.6, pred_color, 0.4, 0.0)
        separator = np.full((image_np.shape[0], 8, 3), 255, dtype=np.uint8)
        row = np.concatenate([image_np, separator, gt_overlay, separator, pred_overlay], axis=1)
        cv2.putText(row, "Image", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(row, "GT", (image_np.shape[1] + 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(
            row,
            "Pred",
            (image_np.shape[1] * 2 + 28, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        rows.append(row)

    if rows:
        canvas = np.concatenate(rows, axis=0)
        out_path = vis_dir / f"epoch_{epoch:03d}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def cosine_lr_with_warmup(optimizer, epoch: int, total_epochs: int,
                          warmup_epochs: int, base_lr: float, min_lr: float):
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + np.cos(np.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr * pg.get("lr_scale", 1.0)
    return lr


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    t0 = time.time()

    for step, sample in enumerate(loader):
        images = sample["image"].to(device, non_blocking=True)
        masks = sample["mask"].to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            from torch.cuda.amp import autocast
            with autocast():
                logits = model(images)
                loss = loss_fn(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = loss_fn(logits, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 20 == 0:
            print(
                f"  Epoch {epoch} | step {step + 1}/{len(loader)} "
                f"| loss {loss.item():.4f} | elapsed {time.time() - t0:.1f}s"
            )

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, loss_fn, metrics: SegMetrics, device, class_names=None, epoch=0, split="val"):
    model.eval()
    metrics.reset()
    total_loss = 0.0

    for sample in loader:
        images = sample["image"].to(device, non_blocking=True)
        masks = sample["mask"].to(device, non_blocking=True)

        logits = model(images)
        loss = loss_fn(logits, masks)
        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        metrics.update(preds, masks)

    result = metrics.compute()
    result["loss"] = total_loss / max(len(loader), 1)

    per_cls = result.pop("per_class_IoU")
    per_cls_dice = result.pop("per_class_Dice")
    print(
        f"  [{split} epoch={epoch}] loss={result['loss']:.4f}  "
        f"mIoU={result['mIoU']:.2f}%  mDice={result['mDice']:.2f}%  "
        f"PixAcc={result['PixelAcc']:.2f}%"
    )
    if class_names is None:
        class_names = [f"cls{i}" for i in range(len(per_cls))]
    per_class_report = []
    for idx, (iou_value, dice_value) in enumerate(zip(per_cls, per_cls_dice)):
        class_name = class_names[idx] if idx < len(class_names) else f"cls{idx}"
        per_class_report.append(f"{class_name}: IoU={iou_value:.1f}, Dice={dice_value:.1f}")
    print("  per-class metrics: " + " | ".join(per_class_report))

    result["per_class_IoU"] = per_cls
    result["per_class_Dice"] = per_cls_dice
    return result


def build_datasets(cfg: dict):
    ds_cfg = cfg["Dataset"]
    seed = cfg["General"].get("seed", 42)
    dataset_format = ds_cfg.get("format", "masks")

    common = dict(
        root=ds_cfg["root"],
        img_size=ds_cfg.get("img_size", 224),
        dataset_mean=ds_cfg.get("mean", [0.3464, 0.2280, 0.2228]),
        dataset_std=ds_cfg.get("std", [0.2520, 0.2128, 0.2093]),
    )

    if dataset_format == "yolo_polygon":
        extra = dict(
            images_dir=ds_cfg.get("images_dir", "images"),
            labels_dir=ds_cfg.get("labels_dir", "labels"),
            split_ratios=ds_cfg.get("split_ratios", [0.7, 0.15, 0.15]),
            seed=seed,
            allowed_extensions=ds_cfg.get("allowed_extensions", list(IMAGE_EXTENSIONS)),
        )
        train_ds = YoloPolygonSegmentationDataset(split="train", **common, **extra)
        val_ds = YoloPolygonSegmentationDataset(split="val", **common, **extra)
        test_ds = YoloPolygonSegmentationDataset(split="test", **common, **extra)
    elif dataset_format == "masks":
        extra = dict(
            img_ext=ds_cfg.get("img_ext", ".png"),
            mask_ext=ds_cfg.get("mask_ext", ".png"),
        )
        train_ds = SegmentationDataset(split="train", **common, **extra)
        val_ds = SegmentationDataset(split="val", **common, **extra)
        test_ds = SegmentationDataset(split="test", **common, **extra)
    else:
        raise ValueError(f"Unsupported dataset format: {dataset_format}")

    return train_ds, val_ds, test_ds


def resolve_num_classes(cfg: dict) -> int:
    model_num_classes = cfg["Model"].get("num_classes")
    if model_num_classes is not None and model_num_classes > 0:
        return model_num_classes

    ds_cfg = cfg["Dataset"]
    dataset_format = ds_cfg.get("format", "masks")
    if dataset_format == "yolo_polygon":
        return infer_num_classes_from_yolo(Path(ds_cfg["root"]), ds_cfg.get("labels_dir", "labels"))

    raise ValueError("Model.num_classes must be set for mask datasets")


def run(cfg: dict):
    device = torch.device(cfg["General"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    seed = cfg["General"].get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg["Model"]["num_classes"] = resolve_num_classes(cfg)
    print(f"Number of classes: {cfg['Model']['num_classes']}")

    cfg["Model"]["mae_ckpt"] = resolve_config_path(cfg["Model"]["mae_ckpt"], cfg)
    finetune_ckpt = cfg["Model"].get("finetune_ckpt", "")
    if finetune_ckpt:
        cfg["Model"]["finetune_ckpt"] = resolve_config_path(finetune_ckpt, cfg)
    cfg["General"]["output_dir"] = resolve_config_path(cfg["General"]["output_dir"], cfg, create_parent=True)
    cfg["Dataset"]["root"] = resolve_config_path(cfg["Dataset"]["root"], cfg)

    out_dir = Path(cfg["General"]["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.pth"

    train_ds, val_ds, test_ds = build_datasets(cfg)

    loader_kwargs = dict(
        batch_size=cfg["General"].get("batch_size", 16),
        num_workers=cfg["General"].get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    print(f"Dataset sizes: train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    model = build_model(cfg)
    model.to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {num_params:.1f}M")

    train_cfg = cfg["Training"]
    base_lr = train_cfg.get("base_lr", 5e-4)
    weight_decay = train_cfg.get("weight_decay", 0.0)

    if hasattr(model, "param_groups") and model.param_groups:
        optimizer = optim.AdamW(model.param_groups, lr=base_lr, weight_decay=weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    use_amp = train_cfg.get("use_amp", True) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    num_classes = cfg["Model"]["num_classes"]
    loss_fn = build_loss_fn(cfg, num_classes).to(device)
    val_metrics = SegMetrics(num_classes, device=device)
    test_metrics = SegMetrics(num_classes, device=device)
    class_names = get_class_names(cfg)

    total_epochs = train_cfg.get("epochs", 10)
    warmup_epochs = train_cfg.get("warmup_epochs", 1)
    min_lr = train_cfg.get("min_lr", 1e-6)
    visual_batch_items = train_cfg.get("visual_batch_items", 4)
    visual_batch = prepare_visual_batch(val_ds, device, max_items=visual_batch_items)
    save_visual_batch = train_cfg.get("save_visual_batch", True)

    best_miou = -1.0
    best_epoch = 0
    history = []

    print("\n" + "=" * 60)
    print(f"  Training starts: {total_epochs} epochs")
    print("=" * 60)

    for epoch in range(total_epochs):
        epoch_start = time.time()
        current_lr = cosine_lr_with_warmup(
            optimizer, epoch, total_epochs, warmup_epochs, base_lr, min_lr
        )
        print(f"\n>>> Epoch {epoch + 1}/{total_epochs}  lr={current_lr:.2e}")

        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer, scaler, device, epoch + 1
        )
        print(f"  [train] loss={train_loss:.4f}")

        val_result = evaluate(
            model, val_loader, loss_fn, val_metrics, device, class_names, epoch + 1, split="val"
        )
        if save_visual_batch:
            save_epoch_visualization(
                model,
                visual_batch,
                out_dir,
                epoch + 1,
                class_names,
                max_items=visual_batch_items,
            )

        row = {
            "epoch": epoch + 1,
            "lr": current_lr,
            "epoch_seconds": round(time.time() - epoch_start, 2),
            "train_loss": train_loss,
            **val_result,
        }
        history.append(row)

        if val_result["mIoU"] > best_miou:
            best_miou = val_result["mIoU"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": best_epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_mIoU": best_miou,
                    "config": cfg,
                },
                str(ckpt_path),
            )
            print(f"  *** Saved best model (mIoU={best_miou:.2f}%) ***")

    print("\n" + "=" * 60)
    print(f"  Training finished. Best mIoU={best_miou:.2f}% at epoch {best_epoch}")
    print("=" * 60)

    print("\nTesting best model ...")
    state = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(state["model"])
    test_result = evaluate(
        model, test_loader, loss_fn, test_metrics, device, class_names, best_epoch, split="test"
    )
    save_training_history(out_dir, history, class_names, test_result)

    return test_result


def main():
    parser = argparse.ArgumentParser(description="Fine-tune EndoViT for segmentation")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config_new_class.json",
        help="Path to JSON config",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    cfg = read_json(config_path)
    cfg["_config_dir"] = str(config_path.resolve().parent)
    run(cfg)


if __name__ == "__main__":
    main()
