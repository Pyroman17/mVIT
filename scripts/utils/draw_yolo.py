import os
from pathlib import Path

import cv2
import numpy as np

DATASET_DIR = Path(__file__).resolve().parents[2] / "data" / "dataset_meta"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"
OUT_DIR = "./out"

os.makedirs(OUT_DIR, exist_ok=True)

for img_name in os.listdir(IMAGES_DIR):
    img_path = os.path.join(IMAGES_DIR, img_name)
    label_path = os.path.join(LABELS_DIR, os.path.splitext(img_name)[0] + ".txt")

    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w = img.shape[:2]
    overlay = img.copy()

    if os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = list(map(float, line.strip().split()))
                cls = int(parts[0])
                coords = parts[1:]

                points = np.array(coords, dtype=np.float32).reshape(-1, 2)
                points[:, 0] *= w
                points[:, 1] *= h
                points = points.astype(np.int32)
                # color = (0, 0, 0)
                color = None
                if(cls == 1):
                    color = (0, 255, 0)
                    pass
                elif (cls == 2):
                    # color = (255, 0, 0)
                    pass
                elif (cls == 3): ### ПУЗЫРИ
                    pass
                    # color = (0,0,255)
                else:
                    color = None
                if color is None:
                    continue
                cv2.fillPoly(overlay, [points], color)
                cv2.polylines(overlay, [points], True, (0, 0, 255), 2)

    result = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    cv2.imwrite(os.path.join(OUT_DIR, img_name), result)

print("Готово. Результат в папке:", OUT_DIR)