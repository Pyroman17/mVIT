# Metaplasia Segmentation — Inference

Готовый код для запуска инференса модели сегментации метаплазии на эндоскопических снимках.

---

## Модель

| Параметр | Значение |
|---|---|
| Архитектура | **YOLOv11m-seg** (instance segmentation) |
| Фреймворк | [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) |
| Задача | Сегментация областей метаплазии на эндоскопических изображениях |
| Файл весов | `best.pt` (необходимо поместить рядом со скриптом) |

---

## Классы

Модель предсказывает 3 класса метаплазии:

| ID | Название | Цвет на визуализации |
|---|---|---|
| 0 | **metaplasia 11** | Красный |
| 1 | **metaplasia 22** | Зелёный |
| 2 | **metaplasia 33** | Синий |

---

## Структура папки

```
metaplasia_inference/
├── inference.py       # основной скрипт
├── requirements.txt   # зависимости
├── README.md          # этот файл
└── best.pt            # веса модели (добавить самостоятельно)
```

---

## Установка зависимостей

```bash
pip install -r requirements.txt
```

Рекомендуется Python **3.10+**.  
Для ускорения на GPU необходима CUDA-совместимая видеокарта и установленный PyTorch с поддержкой CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Использование

### Через командную строку

**Одно изображение:**
```bash
python inference.py -model best.pt -input path/to/image.jpg
```

**Папка с изображениями:**
```bash
python inference.py -model best.pt -input path/to/images_folder/
```

**Указать папку для результатов:**
```bash
python inference.py -model best.pt -input path/to/images_folder/ -o my_results/
```

**Изменить пороги:**
```bash
python inference.py -model best.pt -input image.jpg --conf 0.35 --iou 0.6
```

**Все аргументы:**
```
optional arguments:
  -model             Путь к файлу весов модели (.pt)
  -input             Путь к изображению или папке с изображениями
  -o, --output       Папка для сохранения результатов (default: results)
  --conf             Порог уверенности 0–1 (default: 0.25)
  --iou              Порог IoU для NMS 0–1 (default: 0.7)
  --no-legend        Не добавлять легенду на изображение
```

---

### Использование как Python-библиотека

```python
from inference import MetaplasiaSegmentation

model = MetaplasiaSegmentation("best.pt", conf_threshold=0.3)

# Получить сырые предсказания
result = model.predict("image.jpg")
for det in result["detections"]:
    print(det["class_name"], det["confidence"], det["bbox"])

# Сохранить изображение с масками
model.visualize("image.jpg", output_dir="results")

# Обработать всю папку
model.process_folder("images/", output_dir="results")
```

#### Структура объекта предсказания (`predict`)

```python
{
    "image_path": Path,        # путь к исходному изображению
    "detections": [
        {
            "class_id":   int,          # 0, 1 или 2
            "class_name": str,          # "metaplasia 11" / "22" / "33"
            "confidence": float,        # уверенность модели (0–1)
            "bbox":       [x1,y1,x2,y2],# bbox в пикселях
            "mask":       np.ndarray,   # бинарная маска (H×W, uint8)
        },
        ...
    ]
}
```

---

## Поддерживаемые форматы изображений

`.jpg`, `.jpeg`, `.png`, `.bmp`

---

## Описание выходных файлов

Результаты сохраняются в папку `results/` (или указанную через `-o`).  
Каждое выходное изображение содержит:

- Полупрозрачные цветные маски на найденных областях
- Контур вокруг каждой области
- Подпись с названием класса и уверенностью
- Легенду классов (правый нижний угол)
- Счётчик найденных объектов (левый верхний угол)

Пример имени файла: `result_<имя_исходного_файла>.jpg`
