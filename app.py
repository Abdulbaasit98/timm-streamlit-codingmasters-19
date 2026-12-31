"""2-topshiriq: Streamlit demo.

Streamlit - Python skriptini veb-sahifaga aylantiradi. Har safar foydalanuvchi biror narsani
o'zgartirsa (rasm yuklasa, tugma bossa), skript BOSHIDAN OXIRIGACHA qayta ishlaydi.
Shuning uchun og'ir narsalar (modelni yuklash, namunalar bashorati) cache bilan bir marta bajariladi.

Lokal ishga tushirish:   streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms as T

from common import load_fp16

ROOT = Path(__file__).parent
W, S = ROOT / "weights", ROOT / "samples"
st.set_page_config(page_title="CodingMasters 19: timm demo", page_icon="🌾", layout="wide")


# ------------------------------------------------------------------ modellar
@st.cache_resource  # model faqat bir marta yuklanadi, keyingi so'rovlarda xotiradan olinadi
def load_cls():
    """Classification modeli va meta (classlar, img_size, mean/std) ni weights/ dan yuklaydi."""
    meta = json.loads((W / "cls_meta.json").read_text(encoding="utf-8"))
    model = timm.create_model(meta["model"], pretrained=False, num_classes=len(meta["classes"]))
    return load_fp16(model, W / "cls_model.pt").eval(), meta


@st.cache_resource
def load_seg():
    """Segmentation modeli (UNet + timm encoder) va meta ni weights/ dan yuklaydi."""
    meta = json.loads((W / "seg_meta.json").read_text(encoding="utf-8"))
    model = smp.Unet(encoder_name=meta["encoder"], encoder_weights=None, classes=2)
    return load_fp16(model, W / "seg_model.pt").eval(), meta


def to_tensor(img, size, mean, std):
    """PIL rasm -> [1, 3, size, size] tensor (resize + normalize, train paytidagi mean/std bilan)."""
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])(img)[None]


def predict_cls(model, meta, img):
    """Ehtimolliklar [n_classes]."""
    with torch.no_grad():
        return model(to_tensor(img, meta["img_size"], meta["mean"], meta["std"])).softmax(1)[0]


def predict_seg(model, meta, img, alpha=0.5):
    """(mask [H,W] bool, overlay rasm). Mask asl rasm o'lchamiga qaytariladi (NEAREST)."""
    with torch.no_grad():
        pred = model(to_tensor(img, meta["img_size"], meta["mean"], meta["std"])).argmax(1)[0].numpy()
    mask = np.array(Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)) > 127
    over = np.array(img).astype(float)
    over[mask] = (1 - alpha) * over[mask] + alpha * np.array([30, 144, 255])  # suv - ko'k rang
    return mask, over.astype(np.uint8)


def show_cls_result(col, img, prob, classes, true_name=None):
    """Rasm va top-3 bashoratni ustunga chiqaradi; true_name berilsa, haqiqiy javob bilan solishtiradi."""
    top = prob.argsort(descending=True)[:3]
    pred_name = classes[top[0]]
    col.image(img, width="stretch")
    if true_name is not None:
        ok = pred_name == true_name
        col.markdown(f"Haqiqiy: **{true_name}**  \nBashorat: **{pred_name}** {'✅' if ok else '❌'}")
    for i in top:
        col.progress(float(prob[i]), text=f"{classes[i]}: {prob[i]:.1%}")


# ------------------------------------------------------------------ sahifa
st.title("🌾 Guruch bargi kasalligi va 🌊 suv toshqini segmentatsiyasi")
st.caption("CodingMasters-6 · 19-topshiriq · timm pretrained modellar · CPU'da ishlaydi · "
           "namuna rasmlar test to'plamidan (model train paytida ko'rmagan)")

tab_cls, tab_seg = st.tabs(["Classification: guruch bargi kasalligi", "Segmentation: suv toshqini"])

with tab_cls:
    model, meta = load_cls()
    classes = meta["classes"]
    st.write(f"Model: `{meta['model']}` (timm, ImageNet pretrained → fine-tune) · "
             f"test accuracy: **{meta['test_acc']:.3f}**, macro F1: **{meta['macro_f1']:.3f}** "
             f"({meta['n_test']} ta test rasmi, {len(classes)} class)")

    st.subheader("Test to'plamidan namunalar (har class'dan 1 ta)")
    files = sorted(S.glob("cls_*"))
    correct = 0
    for row in range(0, len(files), 4):
        cols = st.columns(4)
        for col, f in zip(cols, files[row:row + 4]):
            true_name = next(c for c in classes if c.replace(" ", "_") == f.stem[4:])
            img = Image.open(f).convert("RGB")
            prob = predict_cls(model, meta, img)
            correct += classes[int(prob.argmax())] == true_name
            show_cls_result(col, img, prob, classes, true_name)
    st.info(f"Namunalarda: {correct} / {len(files)} to'g'ri")

    st.subheader("O'z rasmingizni sinab ko'ring")
    f = st.file_uploader("Guruch bargi rasmini yuklang", type=["jpg", "jpeg", "png"], key="cls")
    if f:
        img = Image.open(f).convert("RGB")
        c1, _ = st.columns([1, 2])
        show_cls_result(c1, img, predict_cls(model, meta, img), classes)

with tab_seg:
    model, meta = load_seg()
    st.write(f"Model: UNet + `{meta['encoder']}` encoder (timm) · test mIoU: **{meta['test_miou']:.3f}**, "
             f"suv IoU: **{meta['test_iou_per_class'][1]:.3f}** ({meta['n_test']} ta test rasmi)")
    alpha = st.slider("Mask shaffofligi", 0.0, 1.0, 0.5)

    st.subheader("Test to'plamidan namunalar")
    for f in sorted(S.glob("flood_*")):
        img = Image.open(f).convert("RGB")
        mask, over = predict_seg(model, meta, img, alpha)
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="Asl rasm", width="stretch")
        c2.image(mask.astype(np.uint8) * 255, caption="Bashorat qilingan mask", width="stretch")
        c3.image(over, caption=f"Overlay · suv maydoni: {mask.mean():.1%}", width="stretch")

    st.subheader("O'z rasmingizni sinab ko'ring")
    f = st.file_uploader("Suv toshqini rasmini yuklang", type=["jpg", "jpeg", "png"], key="seg")
    if f:
        img = Image.open(f).convert("RGB")
        mask, over = predict_seg(model, meta, img, alpha)
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="Asl rasm", width="stretch")
        c2.image(mask.astype(np.uint8) * 255, caption="Bashorat qilingan mask", width="stretch")
        c3.image(over, caption=f"Overlay · suv maydoni: {mask.mean():.1%}", width="stretch")
