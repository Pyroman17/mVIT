# ВКР: ViT для дифференциального анализа желудочной метаплазии на эндоскопических изображениях

---

## 📋 ПЛАН РАБОТЫ

### Структура ВКР (рекомендуемая)

1. **Введение** (~5 стр.)
   - Актуальность: рак желудка, роль ранней диагностики, место метаплазии в патогенезе
   - Цель и задачи
   - Объект и предмет исследования
   - Практическая значимость
   - Обзор структуры работы

2. **Глава 1. Обзор предметной области** (~20 стр.)
   - 1.1 Желудочная метаплазия: клинические аспекты и эндоскопическая семиотика
   - 1.2 Существующие подходы к автоматизации анализа эндоскопических изображений
   - 1.3 CNN-архитектуры в медицинской визуализации (ResNet, EfficientNet, DenseNet)
   - 1.4 Трансформеры в компьютерном зрении: от NLP к ViT
   - 1.5 Применение ViT в медицинских задачах
   - 1.6 Проблема малых датасетов в медицинском ML

3. **Глава 2. Постановка задачи и методология** (~15 стр.)
   - 2.1 Формализация задачи классификации/сегментации
   - 2.2 Описание датасета (1.5k примеров — анализ, аугментация, стратегии)
   - 2.3 Метрики качества для медицинской классификации
   - 2.4 Критерии сравнения с базовыми моделями

4. **Глава 3. Архитектура и реализация модели** (~20 стр.)
   - 3.1 Выбор базовой архитектуры ViT (ViT-B, DeiT, Swin Transformer и др.)
   - 3.2 Адаптация к домену: fine-tuning, layer freezing
   - 3.3 Механизм самовнимания для интерпретации патологий
   - 3.4 Карта визуализации: Attention Rollout / GradCAM
   - 3.5 Детали обучения (гиперпараметры, оптимизатор, scheduler)

5. **Глава 4. Эксперименты и результаты** (~20 стр.)
   - 4.1 Описание экспериментальной установки
   - 4.2 Сравнение с CNN-базелайнами
   - 4.3 Ablation study
   - 4.4 Анализ визуализаций и интерпретируемость
   - 4.5 Ограничения модели

6. **Заключение** (~5 стр.)

7. **Список литературы** (35–50 источников)

8. **Приложения** (код, примеры визуализаций)

---

### 🗓 Временной план (8 недель)

| Неделя | Задачи |
|--------|--------|
| 1 | Сбор и финализация литературы, изучение датасета, EDA |
| 2 | Написание Главы 1 (обзор литературы) |
| 3 | Подготовка данных: аугментация, train/val/test split, решение проблемы малого датасета |
| 4 | Реализация и обучение CNN-базелайнов (ResNet50, EfficientNet) |
| 5 | Реализация и обучение ViT-модели (fine-tuning pretrained) |
| 6 | Эксперименты, ablation study, сравнительный анализ |
| 7 | Визуализация (Attention maps, GradCAM), написание Глав 2–4 |
| 8 | Финальное редактирование, оформление, заключение |

---

## 📚 ОБЗОР ЛИТЕРАТУРЫ

### 1. Медицинский контекст: желудочная метаплазия

**Ключевые факты:**
- Кишечная метаплазия желудка (КМЖ) — предраковое состояние; риск прогрессии в аденокарциному повышается в 6–10 раз
- Стандарт диагностики: эндоскопия с биопсией (гистология по Sidney System)
- Эндоскопические признаки: бледные участки слизистой, голубоватый оттенок при NBI, утраченный сосудистый рисунок
- Проблема: субъективность оценки, inter-observer variability до 20–30%

**Ключевые источники:**
- Correa P. (1992) — каскад Correa (норма → атрофия → метаплазия → дисплазия → рак)
- Rugge M. et al. (2018) — OLGIM staging system
- Beg S. et al. (2019) — эндоскопическая диагностика КМЖ, обзор

---

### 2. CNN в анализе эндоскопических изображений

#### 2.1 Классические архитектуры

| Архитектура | Год | Особенности | Применение в эндоскопии |
|-------------|-----|-------------|------------------------|
| ResNet-50/101 | 2016 | Skip connections, глубокие сети | Базелайн для большинства задач |
| DenseNet-121 | 2017 | Dense connections, переиспользование признаков | Хорошие результаты при малых данных |
| EfficientNet-B0-B7 | 2019 | NAS, compound scaling | State-of-the-art на ImageNet |
| InceptionV3 | 2016 | Inception modules | Часто используется в медицине |

#### 2.2 Специализированные CNN для эндоскопии

- **EndoNet** (Quispe et al., 2021) — CNN для классификации патологий ЖКТ
- **GastroNet** — специализированная сеть для гастроскопических изображений
- **CAD-CAP** (Repici et al., 2020) — система для колоноскопии, FDA-approved
- **WISENSE** (Wu et al., 2019) — реальное время, 70k изображений, AUC 0.96

#### 2.3 Ключевые статьи по CNN в гастроэнтерологии

```
Hirasawa T. et al. (2018). Application of artificial intelligence using a 
convolutional neural network for detecting gastric cancer in endoscopic 
images. Gastric Cancer, 21(4), 653–660.
→ 2700 изображений, точность 92.2%

Kanesaka T. et al. (2021). Endoscopic diagnosis of gastric intestinal 
metaplasia. Digestive Endoscopy.
→ Обзор эндоскопических признаков КМЖ

Shichijo S. et al. (2017). Application of convolutional neural networks in 
the diagnosis of Helicobacter pylori infection based on endoscopic images.
EBioMedicine, 25, 106–111.
→ Раннее применение CNN в гастроскопии
```

---

### 3. Vision Transformer (ViT) — базовая архитектура

#### 3.1 Оригинальная статья

```
Dosovitskiy A. et al. (2020). An Image is Worth 16x16 Words: Transformers 
for Image Recognition at Scale. ICLR 2021.
arXiv:2010.11929
```

**Ключевые идеи:**
- Изображение разбивается на патчи (по умолчанию 16×16 пикселей)
- Каждый патч линейно проецируется в embedding
- Позиционные эмбеддинги добавляются к патч-эмбеддингам
- Стандартный Transformer Encoder обрабатывает последовательность патчей
- `[CLS]` токен используется для классификации
- Требует большого датасета (JFT-300M, ImageNet-21k) для обучения с нуля

#### 3.2 Варианты ViT

| Модель | Параметры | Patch Size | Особенности |
|--------|-----------|------------|-------------|
| ViT-Tiny | 5.7M | 16×16 | Лёгкая, для edge-устройств |
| ViT-Small | 22M | 16×16 | Баланс скорость/качество |
| ViT-Base | 86M | 16×16 | Стандарт |
| ViT-Large | 307M | 16×16 | Высокое качество |
| ViT-Huge | 632M | 14×14 | Максимальное качество |

#### 3.3 Улучшения ViT для малых датасетов

```
Touvron H. et al. (2021). Training Data-Efficient Image Transformers & 
Distillation Through Attention. ICML 2021.
→ DeiT: обучение на ImageNet без дополнительных данных через дистилляцию
```

```
Liu Z. et al. (2021). Swin Transformer: Hierarchical Vision Transformer 
using Shifted Windows. ICCV 2021.
→ Иерархические признаки (как в CNN), shifted window attention
→ Лучше работает на малых датасетах
```

```
Wu H. et al. (2021). CvT: Introducing Convolutions to Vision Transformers. 
ICCV 2021.
→ Гибрид CNN+ViT, эффективнее при ограниченных данных
```

---

### 4. ViT в медицинских задачах

#### 4.1 Общие обзоры

```
Shamshad F. et al. (2023). Transformers in Medical Imaging: A Survey. 
Medical Image Analysis, 88, 102802.
→ Исчерпывающий обзор, >100 работ
```

```
He K. et al. (2023). Transformers in medical image analysis. 
Intelligent Medicine, 3(1), 59–78.
```

#### 4.2 Применение в эндоскопии и ЖКТ

```
Dong J. et al. (2021). Polyp-PVT: Polyp Segmentation with Pyramid Vision 
Transformers. arXiv:2108.06932
→ PVT backbone для сегментации полипов, превосходит CNN
```

```
Zhang R. et al. (2022). Transformer-based Attention Network for Gastric 
Polyp Segmentation. Expert Systems with Applications.
```

```
Tomar N.K. et al. (2022). FANet: A Feedback Attention Network for 
Improved Biomedical Image Segmentation. IEEE TNNLS.
```

```
Cao H. et al. (2022). Swin-Unet: Unet-like Pure Transformer for Medical 
Image Segmentation. ECCV Workshops.
→ Применение Swin Transformer в U-Net для сегментации
```

#### 4.3 Диагностика онкологии ЖКТ с ViT

```
Xiao H. et al. (2023). Gastrointestinal disease detection with vision 
transformer using endoscopic images. Frontiers in Physiology.
→ Прямое применение ViT к гастроскопическим данным
```

```
Chen J. et al. (2021). TransUNet: Transformers Make Strong Encoders for 
Medical Image Segmentation. arXiv:2102.04306
→ Гибрид ResNet + Transformer для медицинской сегментации
```

---

### 5. Проблема малых датасетов (1.5k примеров)

Это **центральная техническая проблема** ВКР. 1500 примеров — малый датасет для обучения ViT с нуля.

#### 5.1 Transfer Learning и Fine-tuning

```
Raghu M. et al. (2019). Transfusion: Understanding Transfer Learning for 
Medical Imaging. NeurIPS 2019.
→ Анализ: что переносится из ImageNet в медицину, низкоуровневые признаки важны
```

**Стратегии:**
- **Full fine-tuning**: разморозить все веса после нескольких эпох прогрева
- **Linear probing**: сначала только head, затем весь backbone
- **Layer-wise LR decay**: меньший LR для ранних слоёв
- **LoRA / Adapter tuning**: эффективная адаптация без полного fine-tuning

#### 5.2 Аугментация данных

```
Cubuk E.D. et al. (2019). AutoAugment: Learning Augmentation Strategies. 
CVPR 2019.

Yun S. et al. (2019). CutMix: Training/Test-Time Augmentation.
ICCV 2019. → особенно эффективно при малых данных

Zhang H. et al. (2018). Mixup: Beyond Empirical Risk Minimization.
ICLR 2018.
```

**Для медицинских изображений:**
- Геометрические: флип, ротация, масштабирование (с осторожностью)
- Цветовые: яркость, контраст (важно для эндоскопии с разными источниками света)
- Специализированные: стохастическое добавление артефактов блика, имитация NBI/WLI переходов
- **Stain normalization** (для гистологии, но адаптируемо для эндоскопии)

#### 5.3 Self-supervised / Contrastive Learning (перед файн-тюнингом)

```
Chen T. et al. (2020). A Simple Framework for Contrastive Learning of 
Visual Representations (SimCLR). ICML 2020.

Caron M. et al. (2021). Emerging Properties in Self-Supervised Vision 
Transformers (DINO). ICCV 2021.
→ Особенно важно: DINO-ViT показывает отличную сегментацию без разметки
```

```
Zhou J. et al. (2021). iBOT: Image BERT Pre-Training with Online Tokenizer.
→ Улучшение DINO для медицинских задач
```

#### 5.4 Few-shot и Data-efficient подходы

```
Touvron H. et al. (2021). DeiT III: Revenge of the ViT. ECCV 2022.
→ Обучение ViT на малых датасетах, советы по регуляризации

Wightman R. (2019). PyTorch Image Models (timm).
→ Библиотека pretrained моделей для быстрого старта
```

#### 5.5 Synthetic Data Generation

```
Schlegl T. et al. (2019). f-AnoGAN: Fast unsupervised anomaly detection 
with generative adversarial networks. Medical Image Analysis.

Bowles C. et al. (2018). GAN Augmentation: Augmenting Training Data using 
Generative Adversarial Networks.
→ Генерация синтетических медицинских изображений
```

---

### 6. Интерпретируемость и визуализация

#### 6.1 Attention-based визуализация

```
Abnar S., Zuidema W. (2020). Quantifying Attention Flow in Transformers.
ACL 2020. → Attention Rollout: перемножение attention матриц по слоям
```

```
Chefer H. et al. (2021). Transformer Interpretability Beyond Attention 
Visualization. CVPR 2021. → Более точная relevancy propagation
```

#### 6.2 GradCAM и вариации

```
Selvaraju R.R. et al. (2017). Grad-CAM: Visual Explanations from Deep 
Networks via Gradient-based Localization. ICCV 2017.

Jacobgilbertrose (2020). pytorch-grad-cam — библиотека, поддерживает ViT
```

#### 6.3 DINO attention maps

Без дополнительного обучения DINO-ViT выдаёт семантически значимые attention maps, которые могут служить мягкой сегментацией патологических участков.

---

### 7. Метрики и протокол оценки

**Для классификации:**
- Accuracy, Precision, Recall, F1, AUC-ROC, AUC-PR
- **Важно:** Sensitivity и Specificity (медицинский контекст)
- Cohen's Kappa (согласованность с врачом)
- Calibration: Expected Calibration Error (ECE)

**Для локализации/сегментации:**
- IoU (Intersection over Union)
- Dice Coefficient
- Hausdorff Distance

**Статистика:**
- Bootstrap confidence intervals
- McNemar's test для сравнения моделей

---

## 🔧 ВАРИАНТЫ РЕШЕНИЯ ЗАДАЧИ

### Вариант A: Классический ViT Fine-tuning (Рекомендуется как основной)

**Идея:** Fine-tune pretrained ViT-Base/16 (ImageNet-21k) на домен эндоскопии.

**Pipeline:**
```
ImageNet-21k pretrained ViT-Base
        ↓
Freeze backbone, train classification head (5 эпох)
        ↓
Unfreeze top 6 трансформер-блоков (10 эпох, LR=1e-5)
        ↓
Full fine-tuning с layer-wise LR decay (20 эпох, base LR=1e-5)
        ↓
Test Time Augmentation (TTA)
```

**Плюсы:** Хорошо изучен, воспроизводимый результат, быстрая реализация через `timm`
**Минусы:** Может уступить CNN при сильно ограниченных данных

**Инструменты:** `timm`, PyTorch, HuggingFace `transformers`

---

### Вариант B: Swin Transformer (Рекомендуется как конкурент)

**Идея:** Swin-Tiny или Swin-Small лучше адаптирован к малым датасетам за счёт иерархической структуры.

```
Swin-Tiny (pretrained ImageNet-1k)
        ↓
Fine-tuning с аугментациями (CutMix, MixUp, RandAugment)
        ↓
Классификация + опционально: Swin-UNet для сегментации
```

**Плюсы:** Меньше параметров, иерархические признаки, легче fine-tune
**Минусы:** Сложнее интерпретировать attention (shifted windows)

---

### Вариант C: DINO Self-Supervised + Fine-tuning

**Идея:** Использовать DINO-pretrained ViT (обученный на большом медицинском корпусе или ImageNet) как feature extractor, дообучить только голову.

```
DINO ViT-Small (pretrained)
        ↓
KNN classifier или linear probe (быстрая оценка)
        ↓
Full fine-tuning
        ↓
Использование attention maps как сегментация без разметки
```

**Плюсы:** Минимальный риск переобучения, отличные attention maps
**Минусы:** Требует времени на понимание DINO

**Особый плюс для ВКР:** DINO attention maps = почти готовая карта визуализации патологий без дополнительного обучения сегментационной головы!

---

### Вариант D: Гибрид CNN + ViT (TransUNet / MedT)

**Идея:** CNN как backbone для локальных признаков + Transformer для глобального контекста.

```
ResNet50 encoder (локальные признаки)
        ↓
Patch embedding из feature maps
        ↓
Transformer encoder (global attention)
        ↓
Decoder с skip connections (если сегментация)
```

**Плюсы:** Лучший баланс локального/глобального, более устойчив к малым данным
**Минусы:** Сложнее реализовать и интерпретировать

---

### 🏆 Рекомендуемая стратегия для ВКР

```
Основная модель:     Swin-Transformer-Tiny (fine-tuned)
Альтернативная:      ViT-Base/16 (fine-tuned) — для прямого сравнения
CNN-базелайны:       ResNet50, EfficientNet-B3
Визуализация:        GradCAM (CNN) + Attention Rollout (ViT) + DINO maps
```

---

## ⚠️ СТРАТЕГИЯ РАБОТЫ С МАЛЫМ ДАТАСЕТОМ (1.5k)

### Анализ ситуации

1500 примеров при:
- **Бинарной классификации:** достаточно при хорошей аугментации и transfer learning
- **Многоклассовой (>3 классов):** потребует серьёзной аугментации
- **Сегментации с разметкой:** критически мало

### Обязательные шаги

#### Шаг 1: EDA датасета
```python
# Проверить:
# - Баланс классов (возможен дисбаланс!)
# - Качество разметки
# - Распределение по источникам (разные эндоскопы?)
# - Дубликаты или near-duplicates
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
```

#### Шаг 2: Разбивка данных
```
1500 примеров:
- Train: 1050 (70%)
- Validation: 225 (15%)  
- Test: 225 (15%)

Обязательно: Stratified split (по классу и, если есть, по пациенту!)
Важно: НЕ допускать утечки пациентов между сплитами
```

#### Шаг 3: Аугментационный pipeline

**Для обучения:**
```python
transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225]),
])
# + CutMix / MixUp (через torchvision или timm.data)
```

**Специфичные для эндоскопии:**
- Случайные виньетки (тёмные края как в реальной эндоскопии)
- Имитация бликов
- Гауссовский шум (артефакт камеры)

#### Шаг 4: Class Imbalance

Если классы несбалансированы:
```python
# Вариант 1: Weighted sampling
from torch.utils.data import WeightedRandomSampler

# Вариант 2: Weighted loss
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

# Вариант 3: Focal Loss
# Особенно хорошо для редких классов (тяжёлая метаплазия)
```

#### Шаг 5: Регуляризация (критично для 1.5k!)
```python
# В ViT/Swin:
- Dropout: 0.1–0.2
- Stochastic Depth (Drop Path): 0.1–0.2
- Weight Decay: 0.05 (AdamW)
- Label Smoothing: 0.1
- Early Stopping (patience=10)
```

#### Шаг 6: K-Fold Cross-Validation
```python
# При 1.5k примерах: 5-fold CV обязателен для надёжной оценки
# Финальная модель обучается на всём train, тестируется на hold-out
from sklearn.model_selection import StratifiedKFold
```

---

## 🔬 СРАВНИТЕЛЬНЫЙ АНАЛИЗ: ViT vs CNN

### Что нужно показать в работе

| Аспект | ViT | CNN | Метод оценки |
|--------|-----|-----|--------------|
| Точность | AUC, F1 | AUC, F1 | Test set метрики |
| Интерпретируемость | Attention maps | GradCAM | Качественный анализ |
| Скорость инференса | FLOPs, ms | FLOPs, ms | Замер на целевом устройстве |
| Глобальный контекст | Сильный (self-attention) | Слабый (локальные фильтры) | Визуализация |
| Данные | Больше нужно | Меньше нужно | Learning curves |
| Настройка | Сложнее | Проще | Описание экспериментов |

### Гипотезы для проверки

1. ViT обнаруживает метаплазию не только по текстуре, но и по контексту (соседние участки)
2. Attention map ViT лучше соответствует клинически значимым областям, чем GradCAM CNN
3. После fine-tuning ViT достигает сопоставимой или лучшей точности при ~1.5k данных

---

## 💻 ТЕХНИЧЕСКИЙ СТЕК

```python
# Основные библиотеки
torch==2.1.0
torchvision==0.16.0
timm==0.9.x          # Pretrained ViT, Swin, EfficientNet
transformers==4.35.x  # HuggingFace (опционально)
albumentations       # Аугментации
pytorch-grad-cam     # GradCAM + ViT поддержка
matplotlib, seaborn  # Визуализации
scikit-learn         # Метрики, CV
pandas, numpy        

# Логирование экспериментов
wandb                # или mlflow, tensorboard

# Опционально
monai                # Медицинский ML фреймворк
```

### Быстрый старт с `timm`

```python
import timm

# ViT-Base pretrained на ImageNet-21k
model = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', 
                           pretrained=True, 
                           num_classes=NUM_CLASSES)

# Swin-Tiny
model = timm.create_model('swin_tiny_patch4_window7_224', 
                           pretrained=True, 
                           num_classes=NUM_CLASSES)

# EfficientNet-B3 (базелайн)
model = timm.create_model('efficientnet_b3', 
                           pretrained=True, 
                           num_classes=NUM_CLASSES)
```

---

## 📖 ПОЛНЫЙ СПИСОК ЛИТЕРАТУРЫ (рекомендуемый)

### Медицина и эндоскопия
1. Correa P. (1992). Human gastric carcinogenesis. Cancer Research.
2. Rugge M. et al. (2018). OLGIM staging for intestinal metaplasia. Gut.
3. Curvers W.L. et al. (2010). Endoscopic tri-modal imaging for detection of early neoplasia. Gut.
4. Beg S. et al. (2019). Quantitative chromoendoscopy for GI metaplasia. Gastrointestinal Endoscopy.

### CNN в эндоскопии
5. Hirasawa T. et al. (2018). CNN for gastric cancer detection. Gastric Cancer.
6. Shichijo S. et al. (2017). CNN for H. pylori diagnosis. EBioMedicine.
7. Wu L. et al. (2019). Randomized controlled trial of WISENSE. Gut.
8. He K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
9. Tan M., Le Q. (2019). EfficientNet. ICML.
10. Huang G. et al. (2017). Densely Connected CNNs. CVPR.

### Vision Transformer
11. Dosovitskiy A. et al. (2021). An Image is Worth 16x16 Words. ICLR.
12. Touvron H. et al. (2021). Training Data-Efficient Image Transformers (DeiT). ICML.
13. Liu Z. et al. (2021). Swin Transformer. ICCV.
14. Wu H. et al. (2021). CvT: Convolutions to Vision Transformers. ICCV.
15. Caron M. et al. (2021). Emerging Properties in Self-Supervised ViT (DINO). ICCV.
16. He K. et al. (2022). Masked Autoencoders (MAE). CVPR.
17. Vaswani A. et al. (2017). Attention Is All You Need. NeurIPS.

### ViT в медицине
18. Shamshad F. et al. (2023). Transformers in Medical Imaging: A Survey. MIA.
19. Chen J. et al. (2021). TransUNet. arXiv:2102.04306.
20. Cao H. et al. (2022). Swin-Unet. ECCV Workshops.
21. Dong J. et al. (2021). Polyp-PVT. arXiv:2108.06932.
22. Xiao H. et al. (2023). GI disease detection with ViT. Frontiers in Physiology.
23. Zhang R. et al. (2022). Transformer-based Attention for Gastric Polyp Segmentation.

### Малые датасеты и Transfer Learning
24. Raghu M. et al. (2019). Transfusion: Transfer Learning for Medical Imaging. NeurIPS.
25. Yosinski J. et al. (2014). How transferable are features in deep neural networks? NeurIPS.
26. Cubuk E.D. et al. (2019). AutoAugment. CVPR.
27. Yun S. et al. (2019). CutMix. ICCV.
28. Zhang H. et al. (2018). Mixup. ICLR.
29. Touvron H. et al. (2022). DeiT III. ECCV.

### Интерпретируемость
30. Selvaraju R.R. et al. (2017). Grad-CAM. ICCV.
31. Abnar S., Zuidema W. (2020). Attention Flow in Transformers. ACL.
32. Chefer H. et al. (2021). Transformer Interpretability Beyond Attention. CVPR.
33. Baumgartner M. et al. (2021). Explainability for medical imaging AI.

### Метрики и протокол
34. Litjens G. et al. (2017). A survey on deep learning in medical image analysis. MIA.
35. Zhou Z. et al. (2020). Benchmarking model calibration in medical image analysis.

---

## 🚨 КЛЮЧЕВЫЕ РИСКИ И КАК ИХ СНИЗИТЬ

| Риск | Вероятность | Митигация |
|------|-------------|-----------|
| Переобучение на 1.5k | Высокая | Аугментация, регуляризация, K-Fold |
| ViT хуже CNN | Средняя | Выбрать Swin-Tiny, emphasize визуализацию |
| Дисбаланс классов | Средняя | EDA → Weighted loss или sampling |
| Нет разметки сегментации | — | Используем attention maps как псевдо-сегментацию |
| Утечка данных (data leakage) | Высокая | Стратифицированный сплит по пациентам |

---

*Документ подготовлен для ВКР по теме: "Нейросетевая модель на базе ViT для дифференциального анализа желудочной метаплазии в эндоскопических изображениях"*
