# 19-topshiriq bo'yicha o'quv qo'llanma

Bu fayl kodni tushunish uchun. Har bo'limni o'qib, keyin tegishli faylni oching.

---

## 1. Transfer learning va timm

### Nima uchun pretrained model?
Modelni noldan o'qitish uchun juda ko'p rasm va vaqt kerak. ImageNet'da (1.2 mln rasm, 1000 class) o'qitilgan model
esa allaqachon **umumiy belgilarni** taniydi:
- birinchi qatlamlar: qirralar, ranglar;
- o'rta qatlamlar: tekstura, naqsh;
- oxirgi qatlamlar: obyekt qismlari.

Biz faqat **oxirgi qatlamni** (classifier) o'z class sonimizga almashtiramiz va butun modelni **kichik learning rate**
bilan biroz o'qitamiz. Buni **fine-tuning** deyiladi. 17-topshiriqda buni ko'rdingiz: Flickr8k'da pretrained ResNet18
0 dan o'qitilganidan +16.5 punkt yuqori chiqdi.

### timm nima?
`timm` (PyTorch Image Models) - yuzlab pretrained modellar to'plami (ResNet, EfficientNet, ConvNeXt, ViT ...).

```python
import timm
timm.list_models("efficientnet*", pretrained=True)    # mavjud modellarni qidirish
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=4)
```
`num_classes=4` berilsa, timm oxirgi qatlamni o'zi almashtiradi. Bitta qator.

**Muhim:** har bir pretrained model ma'lum normalizatsiya (mean/std) bilan o'qitilgan. Biz ham aynan shuni ishlatishimiz kerak:
```python
cfg = timm.data.resolve_data_config({}, model=model)   # {'mean': (...), 'std': (...), 'input_size': ...}
```
`cls_train.py` shuni qiladi va mean/std ni `weights/cls_meta.json` ga yozadi - Streamlit ilovasi ham xuddi shu qiymatlarni ishlatadi.

### Segmentation'da timm qanday ishlatiladi?
timm segmentation modeli bermaydi, u **backbone (encoder)** beradi. `segmentation_models_pytorch` (smp) esa
`tu-` prefiksi bilan istalgan timm modelini UNet'ning encoder qismiga qo'yadi:
```python
smp.Unet(encoder_name="tu-efficientnet_b0", encoder_weights="imagenet", classes=2)
```
- **Encoder** (timm, pretrained): rasmdan belgilarni chiqaradi, rasmni kichraytiradi.
- **Decoder** (0 dan o'qitiladi): belgilarni yana katta o'lchamga qaytaradi va har piksel uchun class beradi.
- **Skip connection'lar**: encoderning har bosqichidagi belgilar decoderga to'g'ridan-to'g'ri uzatiladi (aniq chegaralar uchun).

### Train'dagi yaxshilovchi vositalar (`cls_train.py`)
| Vosita | Nima qiladi |
|---|---|
| Augmentatsiya (crop, flip, rang) | modelni bir xil rasmga "yodlab olish" dan saqlaydi |
| AdamW + weight decay | og'irliklarni haddan tashqari katta bo'lishdan saqlaydi |
| OneCycleLR (warmup + cosine) | boshida lr asta oshadi, keyin silliq kamayadi |
| Label smoothing 0.1 | model "100% ishonch" bermasligi uchun |
| AMP (mixed precision) | GPU'da tezroq, kam xotira |
| EarlyStopping | val natija oshmay qolsa to'xtaydi |

Segmentation'da loss = **CrossEntropy + Dice**. CrossEntropy har pikselni alohida baholaydi, Dice esa obyektning umumiy
shakli qanchalik mos kelishini (IoU'ga o'xshash). Ikkalasi birga kichik obyektlarda ham yaxshi ishlaydi.

---

## 2. Streamlit

Streamlit - Python skriptini veb-sahifaga aylantiradi. HTML/JS yozish shart emas.

```python
import streamlit as st
st.title("Sarlavha")
f = st.file_uploader("Rasm yuklang")      # fayl yuklash tugmasi
if f:
    st.image(f)                            # rasmni ko'rsatish
```

**Eng muhim qoida:** foydalanuvchi har safar nimadir qilsa (rasm yuklasa, slider'ni surasa), **skript boshidan oxirigacha
qayta ishlaydi**. Shuning uchun modelni har safar qayta yuklamaslik uchun:
```python
@st.cache_resource          # funksiya faqat bir marta ishlaydi, natija xotirada saqlanadi
def load_cls(): ...
```

**Joylash (deploy) - Streamlit Community Cloud:**
1. Kod public GitHub repo'da bo'ladi (`app.py`, `requirements.txt`, `weights/`).
2. share.streamlit.io ga GitHub bilan kirasiz → **Create app** → repo, branch `main`, fayl `app.py` → **Deploy**.
3. Streamlit Cloud repo'ni o'zi clone qiladi, `requirements.txt` dagi kutubxonalarni o'rnatadi va ilovani ishga tushiradi.
4. Sizga `https://....streamlit.app` havolasi beriladi - uni README'ga qo'yamiz.

`requirements.txt` da torch'ning **CPU versiyasi** ko'rsatilgan (`--extra-index-url .../cpu`): Streamlit Cloud'da GPU yo'q,
CPU versiyasi esa ancha kichik va tez o'rnatiladi.

---

## 3. Object detection: uchta paperning qisqa mazmuni

### Faster R-CNN (Ren va boshq., NeurIPS 2015) - "ikki bosqichli" detector
1. **Backbone** (VGG16/ResNet) rasmdan feature map chiqaradi.
2. **RPN (Region Proposal Network)**: feature map'ning har nuqtasida bir nechta **anchor** (turli o'lcham va nisbatdagi
   tayyor box'lar) bor. RPN har anchor uchun "bu yerda obyekt bormi?" (objectness) va box'ni qanchalik siljitish
   kerakligini bashorat qiladi. Natija: ~300 ta "nomzod hudud" (proposal).
3. **RoI Pooling**: har bir proposal'ga mos feature'lar qirqib olinib, bir xil o'lchamga keltiriladi.
4. **Head**: har proposal uchun aniq class va box'ning yakuniy tuzatilishi.

**Yangiligi:** oldingi R-CNN/Fast R-CNN'da proposal'lar sekin, alohida algoritm (Selective Search) bilan topilardi.
Faster R-CNN uni neyron tarmoq (RPN) bilan almashtirdi va backbone'ni ikkala bosqich uchun umumiy qildi.
Aniq, lekin nisbatan sekin (paperda VGG16 bilan ~5 kadr/s).

### YOLO (Redmon va boshq., CVPR 2016) - "bir bosqichli" detector
"You Only Look Once": detection'ni bitta **regressiya masalasi** sifatida ko'radi.
1. Rasm S×S katakka (paperda 7×7) bo'linadi.
2. Har katak B ta box (x, y, w, h, confidence) va class ehtimolliklarini bashorat qiladi.
3. Obyekt markazi qaysi katakka tushsa, o'sha katak uni topishga mas'ul.

**Yangiligi:** proposal bosqichi yo'q, butun rasm bir marta tarmoqdan o'tadi -> juda tez
(paperda 45 kadr/s, Fast YOLO 155 kadr/s). Butun rasmni ko'rgani uchun fonni obyekt deb adashish kamroq.
**Kamchiligi:** kichik va zich joylashgan obyektlarda (masalan, qushlar to'dasi) zaif, chunki har katak cheklangan
miqdordagi box beradi. Keyingi versiyalar (YOLOv2...v8) anchor'lar, ko'p o'lchamli feature'lar va boshqa yaxshilanishlar qo'shdi.

### SSD (Liu va boshq., ECCV 2016) - "Single Shot MultiBox Detector"
Bir bosqichli, lekin YOLO'dan farqli ravishda:
1. **Ko'p o'lchamli feature map'lar**: backbone'ning turli chuqurlikdagi bir nechta qatlamidan detection qilinadi.
   Katta feature map (erta qatlam) - kichik obyektlar uchun, kichik feature map (chuqur qatlam) - katta obyektlar uchun.
2. Har bir feature map nuqtasida turli nisbatdagi **default box'lar** (Faster R-CNN'dagi anchor'larga o'xshash).
3. Har default box uchun class va box tuzatilishi bitta konvolyutsiya bilan bashorat qilinadi.

**Natija:** YOLO tezligiga yaqin, Faster R-CNN aniqligiga yaqin (paperda SSD300: VOC2007'da 74.3% mAP, 59 kadr/s).

### Qisqa taqqoslash
| | Faster R-CNN | YOLO (v1) | SSD |
|---|---|---|---|
| Bosqichlar | 2 (RPN + head) | 1 | 1 |
| Proposal'lar | RPN, anchor'lar | yo'q, katakchalar | yo'q, default box'lar |
| Ko'p o'lchamli feature | yo'q (v1 paperda) | yo'q | ha |
| Kuchli tomoni | aniqlik | tezlik | tezlik/aniqlik muvozanati |
| Zaif tomoni | sekin | kichik obyektlar | juda kichik obyektlar |

Barcha detectorlarda oxirida **NMS (Non-Maximum Suppression)** bor: bir obyekt uchun bir nechta box chiqsa,
eng yuqori score'li qoldirilib, u bilan IoU'si katta bo'lgan qolganlari o'chiriladi.

---

## 4. mAP qanday hisoblanadi (qo'lda misol bilan)

Kod: `map_metric.py`. Pycocotools bilan solishtiruv: `tests/test_map_vs_pycocotools.py`.

### 4.1 IoU
Ikki box qanchalik ustma-ust tushadi:
```
IoU = kesishma maydoni / birlashma maydoni
```
Masalan, A = [10,10,50,50] (40×40 = 1600), B = [12,12,52,52] (1600).
Kesishma = [12,12,50,50] -> 38×38 = 1444. Birlashma = 1600 + 1600 - 1444 = 1756. IoU = 1444/1756 ≈ **0.82**.

### 4.2 TP va FP
IoU chegarasi (threshold), masalan 0.5. Bashoratlar score bo'yicha kamayish tartibida tekshiriladi:
- IoU >= 0.5 bo'lgan, hali band qilinmagan GT topilsa -> **TP**, o'sha GT band bo'ladi.
- Aks holda -> **FP**. Bitta obyektga ikkinchi marta "topdim" degan bashorat ham FP (takroriy).

### 4.3 Misol (`python map_metric.py` aynan shuni hisoblaydi)
GT: 2 ta box - G1 = [10,10,50,50], G2 = [200,200,240,240].
Bashoratlar:

| # | box | score | eng yaxshi IoU | natija |
|---|---|---|---|---|
| 1 | [10,10,50,50] | 0.9 | G1 bilan 1.00 | **TP** (G1 band) |
| 2 | [12,12,52,52] | 0.8 | G1 bilan 0.82, lekin G1 band | **FP** (takroriy) |
| 3 | [100,100,140,140] | 0.7 | 0 | **FP** |

Precision va recall har qadamdan keyin (jami GT = 2):

| qadam | TP | FP | precision = TP/(TP+FP) | recall = TP/2 |
|---|---|---|---|---|
| 1 | 1 | 0 | 1.00 | 0.50 |
| 2 | 1 | 1 | 0.50 | 0.50 |
| 3 | 1 | 2 | 0.33 | 0.50 |

### 4.4 AP (COCO usuli, 101 nuqta)
1. Precision'ni "tekislaymiz": har nuqtada o'zidan o'ngdagi eng katta precision olinadi.
2. Recall = 0.00, 0.01, ..., 1.00 (101 nuqta) da precision o'qiladi. Erishilmagan recall'da precision = 0.
3. AP = shu 101 ta qiymatning o'rtachasi.

Misolda recall maksimum 0.50 ga yetdi: 0.00...0.50 oralig'idagi 51 nuqtada precision = 1.0, qolgan 50 nuqtada 0.
AP = 51 / 101 = **0.505**. Ikkinchi GT (G2) umuman topilmagani uchun AP ~0.5.

### 4.5 mAP
- **mAP@0.5** = barcha class'lar AP@0.5 larining o'rtachasi (PASCAL VOC uslubi).
- **mAP@[.5:.95]** = IoU threshold 0.50, 0.55, ..., 0.95 (10 ta) bo'yicha mAP'larning o'rtachasi (COCO asosiy metrikasi).
  Bu box'ning **qanchalik aniq** joylashganini ham jazolaydi: IoU 0.6 bo'lgan bashorat 0.5 da TP, 0.75 da esa FP.

---

## 5. O'zingizni tekshiring (intervyu savollari)
1. Pretrained modelni fine-tune qilishda nega learning rate kichik bo'lishi kerak?
2. Nega pretrained modelning o'z mean/std qiymatlaridan foydalanish kerak?
3. Streamlit'da `@st.cache_resource` bo'lmasa nima bo'ladi?
4. Faster R-CNN'dagi RPN nima qiladi? YOLO'da nega u yo'q?
5. SSD kichik va katta obyektlarni qanday qilib bir vaqtda topadi?
6. Bitta obyektga ikkita box chiqsa, mAP hisoblashda ikkinchisi nima bo'ladi?
7. mAP@0.5 = 0.80, mAP@[.5:.95] = 0.45 bo'lsa, bu model haqida nima deydi?
