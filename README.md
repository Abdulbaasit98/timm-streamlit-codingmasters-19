# timm pretrained modellar + Streamlit demo: guruch bargi kasalligi va suv toshqini

CodingMasters-6 (TeachAI-UZ), 19-topshiriq.

**Streamlit demo:** [https://rice-flood-timm-cm19.streamlit.app](https://rice-flood-timm-cm19.streamlit.app)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rice-flood-timm-cm19.streamlit.app) [![mAP test](https://github.com/Abdulbaasit98/timm-streamlit-codingmasters-19/actions/workflows/test.yml/badge.svg)](https://github.com/Abdulbaasit98/timm-streamlit-codingmasters-19/actions/workflows/test.yml)

Demo ochilishi bilan test to'plamidan olingan namuna rasmlar (`samples/`) bashorati bilan ko'rsatiladi: classification'da har class'dan 1 ta (haqiqiy javob bilan), segmentation'da 3 ta. O'z rasmingizni ham yuklab sinash mumkin.

| Vazifa | Dataset (Kaggle) | Model |
|---|---|---|
| Image classification | `rice_leaf_disease` | timm `efficientnet_b0` (ImageNet pretrained → fine-tune) |
| Semantic segmentation | `flood` | UNet + timm `efficientnet_b0` encoder (`tu-efficientnet_b0`) |
| Object detection metrikasi | - | `MeanAveragePrecision` class (noldan yozilgan, pycocotools bilan tekshirilgan) |

Nazariy tushuntirishlar (transfer learning, timm, Streamlit, Faster R-CNN / YOLO / SSD, mAP misol bilan): **[QOLLANMA.md](QOLLANMA.md)**

## Fayllar
| Fayl | Vazifasi |
|---|---|
| `dataset_yuklab_olish.py` | Kaggle'dan datasetlarni yuklash |
| `common.py` | dataset papkasini aniqlash, split, grafiklar, fp16 saqlash |
| `cls_train.py` | classification: timm model, train/val/test, EarlyStopping |
| `seg_train.py` | segmentation: UNet + timm encoder, CE + Dice loss |
| `app.py` | Streamlit demo (2 ta tab) |
| `map_metric.py` | mAP class: IoU, TP/FP, 101 nuqtali AP, mAP@0.5 va mAP@[.5:.95] |
| `tests/test_map_vs_pycocotools.py` | mAP class'ni rasmiy pycocotools bilan solishtirish |
| `tests/test_box_iou.py` | `box_iou` va oddiy mAP holatlari uchun qo'lda hisoblangan testlar (faqat numpy) |
| `weights/` | Streamlit uchun o'qitilgan og'irliklar (fp16) va meta ma'lumot |
| `19_1_classification_segmentation.ipynb` | 1-vazifa: Colab'da train (GPU) |
| `19_2_streamlit_demo.ipynb` | 2-vazifa: ilova kodi, deploy qadamlari |
| `19_3_object_detection_map.ipynb` | 3-vazifa: paperlar konspekti, mAP class, pycocotools bilan tekshiruv |

## Qisqa qo'llanma

### 1. Train (Google Colab, GPU)
```bash
git clone https://github.com/Abdulbaasit98/timm-streamlit-codingmasters-19.git && cd timm-streamlit-codingmasters-19
pip install -r requirements-train.txt
# Kaggle kaliti: ~/.kaggle/kaggle.json (repo'ga qo'shilmaydi)
python dataset_yuklab_olish.py
python cls_train.py --data datasetlar/rice_leaf_disease --model efficientnet_b0 --epochs 15
python seg_train.py --data datasetlar/flood --encoder tu-efficientnet_b0 --epochs 25
```
Boshqa timm modelini sinash: `--model convnext_tiny` yoki `--encoder tu-resnet34`.
Natijalar: `outputs/` (grafiklar, metrikalar), `weights/` (demo uchun og'irliklar).

### 2. Streamlit demo'ni lokal ishga tushirish
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 3. mAP class
```python
from map_metric import MeanAveragePrecision
m = MeanAveragePrecision()                 # IoU 0.50:0.95
m.update(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels)   # har rasm uchun, box = [x1,y1,x2,y2]
print(m.compute())                         # {'mAP@[.5:.95]': ..., 'mAP@0.50': ..., 'mAP@0.75': ..., 'AP_per_class@0.50': {...}}
```
Tekshiruv: `python tests/test_map_vs_pycocotools.py` va `python tests/test_box_iou.py` (GitHub Actions ikkalasini har push'da avtomatik ishga tushiradi). 5 ta tasodifiy to'plamda natija pycocotools bilan bir xil (farq < 1e-6).

## Natijalar

Test to'plamida (train paytida ko'rilmagan), eng yaxshi validation checkpoint'i bilan. Colab GPU.

| Vazifa | Model | Epochs (best) | Test natija | Test to'plami |
|---|---|---:|---|---:|
| Classification (8 class) | timm `efficientnet_b0`, 224×224 | 8 (3) | **accuracy 0.862**, macro F1 0.869 | 65 rasm |
| Segmentation (suv / fon) | UNet + `tu-efficientnet_b0`, 256×256 | 11 (6) | **mIoU 0.866**, suv IoU 0.852, PA 0.929 | 29 rasm |

Class'lar: Brown Spot, False smut, Healthy, Material Leaf Blight, Rice Blast, Stem rot, Tungro, sheath_blight.

⚠️ Ikkala datasetda ham test to'plami kichik (65 va 29 rasm). Masalan, classification'da bitta rasm accuracy'ni ~1.5 punktga
o'zgartiradi, shuning uchun natijalarni taxminiy deb qabul qilish kerak.

### Classification
![](assets/cls_curves.png)
![](assets/cls_confusion.png)

- Pretrained model juda tez o'rgandi: 3-epochda val accuracy eng yuqori (0.929) bo'ldi, keyin EarlyStopping 8-epochda to'xtatdi.
- 3-epochdan keyin train accuracy ~0.98 gacha o'sdi, val esa ~0.88 atrofida qoldi: kichik datasetda overfitting boshlangan.
- Eng ko'p xato: False smut (11 tadan 7 tasi to'g'ri) - 2 tasi sheath_blight deb topilgan. Healthy va Tungro test rasmlari to'liq to'g'ri.

### Segmentation
![](assets/seg_curves.png)
![](assets/seg_inference.png)

- Train va val egri chiziqlari yaqin: sezilarli overfitting yo'q. Eng yaxshi val mIoU 6-epochda, EarlyStopping 11-epochda.
- Bashoratlar suv chegarasini umuman to'g'ri topadi, lekin mayda detallarni (ingichka yo'llar, daraxtlar orasidagi suv) silliqlab yuboradi.
- Eng qiyin holat - osmon va uzoqdagi suv bir xil rangda bo'lgan rasm (namunada IoU 0.579).
