#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Инференс модели сегментации метаплазии на основе YOLOv11-seg.

Классы:
    0 — metaplasia 11
    1 — metaplasia 22
    2 — metaplasia 33
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# ------------------------------------------------------------------
# Цвета классов в формате BGR
# ------------------------------------------------------------------
CLASS_COLORS = [
    (0,   0,   255),   # metaplasia 11 — красный
    (0,   255,   0),   # metaplasia 22 — зелёный
    (255,   0,   0),   # metaplasia 33 — синий
]

CLASS_NAMES = ["metaplasia 11", "metaplasia 22", "metaplasia 33"]
TARGET_CLASS_IDS = set(range(len(CLASS_NAMES)))


# ------------------------------------------------------------------
# Вспомогательные функции
# ------------------------------------------------------------------

def _draw_mask(image: np.ndarray, mask: np.ndarray, class_id: int,
               confidence: float, alpha: float = 0.45) -> np.ndarray:
    """Накладывает одну маску сегментации на изображение."""
    color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
    h, w = image.shape[:2]

    mask_uint8 = (mask * 255).astype(np.uint8) if mask.dtype != np.uint8 else mask
    mask_resized = cv2.resize(mask_uint8, (w, h), interpolation=cv2.INTER_NEAREST)

    colored = np.zeros_like(image)
    colored[:, :, 0][mask_resized > 0] = color[0]
    colored[:, :, 1][mask_resized > 0] = color[1]
    colored[:, :, 2][mask_resized > 0] = color[2]

    image = cv2.addWeighted(image, 1.0 - alpha, colored, alpha, 0)

    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 2)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            label = f"{CLASS_NAMES[class_id]}: {confidence:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale, thick = 0.6, 2
            (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
            cv2.rectangle(image,
                          (cx - tw // 2 - 5, cy - th - 8),
                          (cx + tw // 2 + 5, cy + 4),
                          (255, 255, 255), -1)
            cv2.rectangle(image,
                          (cx - tw // 2 - 5, cy - th - 8),
                          (cx + tw // 2 + 5, cy + 4),
                          (0, 0, 0), 1)
            cv2.putText(image, label, (cx - tw // 2, cy),
                        font, scale, (0, 0, 0), thick)

    return image


def _add_legend(image: np.ndarray) -> np.ndarray:
    """Добавляет легенду классов в правый нижний угол."""
    h, w = image.shape[:2]
    box_h, box_w, pad = 20, 20, 8
    line_h = box_h + pad
    total_h = line_h * len(CLASS_NAMES) + pad
    x0 = w - 200
    y0 = h - total_h - pad

    cv2.rectangle(image, (x0 - pad, y0 - pad),
                  (w - pad, h - pad), (240, 240, 240), -1)
    cv2.rectangle(image, (x0 - pad, y0 - pad),
                  (w - pad, h - pad), (0, 0, 0), 1)

    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        y = y0 + i * line_h
        cv2.rectangle(image, (x0, y), (x0 + box_w, y + box_h), color, -1)
        cv2.putText(image, name, (x0 + box_w + 6, y + box_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return image


# ------------------------------------------------------------------
# Основной класс
# ------------------------------------------------------------------

class MetaplasiaSegmentation:
    """
    Обёртка над YOLOv11-seg для сегментации метаплазии.

    Параметры
    ----------
    model_path : str | Path
        Путь к файлу весов (.pt).
    conf_threshold : float
        Порог уверенности (по умолчанию 0.25).
    iou_threshold : float
        Порог IoU для NMS (по умолчанию 0.7).
    """

    def __init__(self, model_path: str | Path,
                 conf_threshold: float = 0.25,
                 iou_threshold: float = 0.7):
        self.model = YOLO(str(model_path))
        self.conf = conf_threshold
        self.iou = iou_threshold
        print(f"Модель загружена: {model_path}")
        print(f"Классы: {CLASS_NAMES}")

    # ------------------------------------------------------------------

    def predict(self, image_path: str | Path) -> dict:
        """
        Запускает инференс на одном изображении.

        Возвращает словарь:
            {
                "image_path": Path,
                "detections": [
                    {
                        "class_id": int,
                        "class_name": str,
                        "confidence": float,
                        "bbox": [x1, y1, x2, y2],   # пиксельные координаты
                        "mask": np.ndarray,           # бинарная маска (H×W, uint8)
                    },
                    ...
                ]
            }
        """
        image_path = Path(image_path)
        results = self.model(
            str(image_path),
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        detections = []
        if results and results[0].masks is not None:
            r = results[0]
            img = cv2.imread(str(image_path))
            h, w = img.shape[:2]
            masks_np = r.masks.data.cpu().numpy()

            for i, mask in enumerate(masks_np):
                cls_id = int(r.boxes.cls[i])
                if cls_id not in TARGET_CLASS_IDS:
                    continue
                conf = float(r.boxes.conf[i])
                xyxy = r.boxes.xyxy[i].cpu().numpy().tolist()

                mask_u8 = (mask * 255).astype(np.uint8)
                mask_resized = cv2.resize(mask_u8, (w, h),
                                         interpolation=cv2.INTER_NEAREST)

                detections.append({
                    "class_id":   cls_id,
                    "class_name": CLASS_NAMES[cls_id],
                    "confidence": conf,
                    "bbox":       xyxy,
                    "mask":       mask_resized,
                })

        return {"image_path": image_path, "detections": detections}

    # ------------------------------------------------------------------

    def visualize(self, image_path: str | Path,
                  output_dir: str | Path = "results",
                  show_legend: bool = True) -> Path:
        """
        Запускает инференс и сохраняет изображение с наложенными масками.

        Возвращает путь к сохранённому файлу.
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Не удалось загрузить изображение: {image_path}")

        if image.mean() < 50:
            image = cv2.convertScaleAbs(image, alpha=2.0, beta=30)

        result_data = self.predict(image_path)
        vis = image.copy()

        for det in result_data["detections"]:
            vis = _draw_mask(vis, det["mask"], det["class_id"], det["confidence"])

        if show_legend:
            vis = _add_legend(vis)

        n = len(result_data["detections"])
        cv2.putText(vis, f"Найдено объектов: {n}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4)
        cv2.putText(vis, f"Найдено объектов: {n}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)

        out_path = output_dir / f"result_{image_path.stem}.jpg"
        cv2.imwrite(str(out_path), vis)
        print(f"Сохранено: {out_path}  |  Объектов: {n}")
        return out_path

    # ------------------------------------------------------------------

    def process_folder(self, folder: str | Path,
                       output_dir: str | Path = "results",
                       extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp")) -> list[Path]:
        """
        Обрабатывает все изображения в папке.

        Возвращает список путей к сохранённым файлам.
        """
        folder = Path(folder)
        images = [p for p in folder.iterdir()
                  if p.suffix.lower() in extensions]

        if not images:
            print(f"Изображения не найдены в: {folder}")
            return []

        print(f"Найдено {len(images)} изображений, начинаю обработку...")
        saved = []
        for i, img_path in enumerate(images, 1):
            print(f"[{i}/{len(images)}] {img_path.name}")
            try:
                out = self.visualize(img_path, output_dir)
                saved.append(out)
            except Exception as e:
                print(f"  Ошибка: {e}")

        print(f"\nГотово! Результаты сохранены в: {output_dir}")
        return saved


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Инференс YOLOv11-seg модели сегментации метаплазии",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-model", help="Путь к файлу весов модели (.pt)")
    p.add_argument("-input", help="Путь к изображению или папке с изображениями")
    p.add_argument("-o", "--output", default="results",
                   help="Папка для сохранения результатов")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Порог уверенности (0–1)")
    p.add_argument("--iou", type=float, default=0.7,
                   help="Порог IoU для NMS (0–1)")
    p.add_argument("--no-legend", action="store_true",
                   help="Не добавлять легенду на изображение")
    return p.parse_args()


def main():
    args = _parse_args()

    model = MetaplasiaSegmentation(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
    )

    input_path = Path(args.input)
    show_legend = not args.no_legend

    if input_path.is_dir():
        model.process_folder(input_path, args.output)
    elif input_path.is_file():
        model.visualize(input_path, args.output, show_legend=show_legend)
    else:
        print(f"Ошибка: путь не найден — {input_path}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
