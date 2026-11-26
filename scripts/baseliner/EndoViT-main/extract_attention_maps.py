from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
SEG_MODEL_DIR = SCRIPT_DIR / "finetuning" / "semantic_segmentation" / "model"
PRETRAIN_MAE_DIR = SCRIPT_DIR / "pretraining" / "mae"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SEG_MODEL_DIR))
sys.path.insert(0, str(PRETRAIN_MAE_DIR))

from DPT.dpt.models import DPTSegmentationModel  # noqa: E402
from DPT.dpt.vit import get_mean_attention_map  # noqa: E402
from finetune_new_class import get_class_names, read_json, resolve_config_path, resolve_num_classes  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract EndoViT attention maps for a single image.")
    parser.add_argument("--config", "-c", required=True, help="Path to training config JSON")
    parser.add_argument("--checkpoint", required=True, help="Path to fine-tuned checkpoint (.pth)")
    parser.add_argument("--image", required=True, help="Path to image")
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory to save attention maps. Defaults to <checkpoint_dir>/attention_maps/<image_stem>",
    )
    parser.add_argument(
        "--token-mode",
        choices=("cls", "center"),
        default="cls",
        help="Use CLS-token attention or center patch attention.",
    )
    return parser.parse_args()


def build_attention_model(cfg: dict) -> torch.nn.Module:
    model_cfg = cfg["Model"]
    mae_hyperparams = {
        "mae_model": "vit_base_patch16",
        "nb_classes": model_cfg["num_classes"],
        "drop_path": model_cfg.get("drop_path", 0.1),
        "pool_type": "cls_token",
        "mae_ckpt": model_cfg["mae_ckpt"],
        "freeze_weights": model_cfg.get("freeze_layers", -1),
        "reinit_n_layers": model_cfg.get("reinit_n_layers", -1),
        "return_mae_optimizer_groups": True,
        "mae_weight_decay": model_cfg.get("mae_weight_decay", 0.0),
        "mae_layer_decay": model_cfg.get("mae_layer_decay", 0.65),
    }

    model = DPTSegmentationModel(
        num_classes=model_cfg["num_classes"],
        backbone="mae_vitb16_224",
        readout="project",
        features=256,
        use_bn=True,
        enable_attention_hooks=True,
        mae_hyperparams=mae_hyperparams,
    )

    checkpoint_path = model_cfg.get("finetune_ckpt", "")
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        model_state = state.get("model", state)
        model.load_state_dict(model_state, strict=False)
        print(f"[model] Loaded checkpoint: {checkpoint_path}")

    return model


def prepare_image(image_path: Path, img_size: int, mean, std, device: torch.device):
    image = Image.open(image_path).convert("RGB")
    original_np = np.array(image, dtype=np.uint8)

    resized_image = TF.resize(image, (img_size, img_size), Image.BILINEAR)
    image_tensor = TF.to_tensor(resized_image)
    image_tensor = TF.normalize(image_tensor, mean, std).unsqueeze(0).to(device)
    return original_np, image_tensor


def normalize_attention_map(attn_map: torch.Tensor) -> np.ndarray:
    attn_map = attn_map.detach().cpu().numpy().astype(np.float32)
    attn_map -= attn_map.min()
    max_value = attn_map.max()
    if max_value > 0:
        attn_map /= max_value
    return attn_map


def overlay_heatmap(image_rgb: np.ndarray, attention_map: np.ndarray) -> np.ndarray:
    heatmap = (attention_map * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 0.55, heatmap, 0.45, 0.0)


def resolve_token_index(token_mode: str, shape: torch.Size) -> int:
    if token_mode == "cls":
        return 0
    grid_h = shape[2] // 16
    grid_w = shape[3] // 16
    center_idx = (grid_h // 2) * grid_w + (grid_w // 2)
    return center_idx + 1


def save_attention_outputs(model, image_rgb: np.ndarray, image_tensor: torch.Tensor, output_dir: Path, token_mode: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        _ = model(image_tensor)

    attention_dict = getattr(model.pretrained, "attention", {})
    if not attention_dict:
        raise RuntimeError("No attention maps were collected. Attention hooks may not be active.")

    token_index = resolve_token_index(token_mode, image_tensor.shape)
    summary = {}

    for name, attn in attention_dict.items():
        attn_map = get_mean_attention_map(attn, token_index, image_tensor.shape)
        attn_map = normalize_attention_map(attn_map)
        attn_map = cv2.resize(attn_map, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        overlay = overlay_heatmap(image_rgb, attn_map)

        gray_path = output_dir / f"{name}_{token_mode}_gray.png"
        overlay_path = output_dir / f"{name}_{token_mode}_overlay.png"

        cv2.imwrite(str(gray_path), (attn_map * 255).astype(np.uint8))
        cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        summary[name] = {
            "gray_path": str(gray_path),
            "overlay_path": str(overlay_path),
        }

    summary_path = output_dir / "attention_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Attention maps saved to: {output_dir}")
    print(f"Summary saved to: {summary_path}")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    image_path = Path(args.image)

    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    cfg = read_json(config_path)
    cfg["_config_dir"] = str(config_path.resolve().parent)
    cfg["Model"]["num_classes"] = resolve_num_classes(cfg)
    cfg["Model"]["mae_ckpt"] = resolve_config_path(cfg["Model"]["mae_ckpt"], cfg)
    cfg["Model"]["finetune_ckpt"] = str(checkpoint_path.resolve())

    device = torch.device(cfg["General"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Classes: {get_class_names(cfg)}")

    model = build_attention_model(cfg)
    model.to(device)
    model.eval()

    image_rgb, image_tensor = prepare_image(
        image_path,
        cfg["Dataset"].get("img_size", 224),
        cfg["Dataset"].get("mean", [0.3464, 0.2280, 0.2228]),
        cfg["Dataset"].get("std", [0.2520, 0.2128, 0.2093]),
        device,
    )

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else checkpoint_path.resolve().parent / "attention_maps" / image_path.stem
    )
    save_attention_outputs(model, image_rgb, image_tensor, output_dir, args.token_mode)


if __name__ == "__main__":
    main()
