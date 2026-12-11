"""2-topshiriq: Streamlit demo.

Streamlit - Python skriptini veb-sahifaga aylantiradi. Har safar foydalanuvchi biror narsani
o'zgartirsa (rasm yuklasa, tugma bossa), skript BOSHIDAN OXIRIGACHA qayta ishlaydi.
Shuning uchun og'ir narsalar (modelni yuklash) @st.cache_resource bilan bir marta bajariladi.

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

W = Path(__file__).parent / "weights"
st.set_page_config(page_title="CodingMasters 19: timm demo", page_icon="🌾", layout="wide")


@st.cache_resource  # model faqat bir marta yuklanadi, keyingi so'rovlarda xotiradan olinadi
def load_cls():
    meta = json.load(open(W / "cls_meta.json"))
    model = timm.create_model(meta["model"], pretrained=False, num_classes=len(meta["classes"]))
    return load_fp16(model, W / "cls_model.pt").eval(), meta


@st.cache_resource
def load_seg():
    meta = json.load(open(W / "seg_meta.json"))
    model = smp.Unet(encoder_name=meta["encoder"], encoder_weights=None, classes=2)
    return load_fp16(model, W / "seg_model.pt").eval(), meta


def to_tensor(img, size, mean, std):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])(img)[None]


st.title("🌾 Guruch bargi kasalligi va 🌊 suv toshqini segmentatsiyasi")
st.caption("CodingMasters-6 · 19-topshiriq · timm pretrained modellar · faqat CPU'da ishlaydi")

tab_cls, tab_seg = st.tabs(["Classification: guruch bargi kasalligi", "Segmentation: suv toshqini"])

with tab_cls:
    model, meta = load_cls()
    st.write(f"Model: `{meta['model']}` (timm, ImageNet pretrained → fine-tune) · "
             f"test accuracy: **{meta['test_acc']:.3f}** · class'lar: {', '.join(meta['classes'])}")
    f = st.file_uploader("Guruch bargi rasmini yuklang", type=["jpg", "jpeg", "png"], key="cls")
    if f:
        img = Image.open(f).convert("RGB")
        with torch.no_grad():
            prob = model(to_tensor(img, meta["img_size"], meta["mean"], meta["std"])).softmax(1)[0]
        top = prob.argsort(descending=True)[:3]
        c1, c2 = st.columns(2)
        c1.image(img, caption="Yuklangan rasm", use_container_width=True)
        c2.subheader(f"Bashorat: {meta['classes'][top[0]]}")
        for i in top:
            c2.write(f"{meta['classes'][i]}: {prob[i]:.1%}")
            c2.progress(float(prob[i]))

with tab_seg:
    model, meta = load_seg()
    st.write(f"Model: UNet + `{meta['encoder']}` encoder (timm) · test mIoU: **{meta['test_miou']:.3f}**")
    f = st.file_uploader("Suv toshqini rasmini yuklang", type=["jpg", "jpeg", "png"], key="seg")
    alpha = st.slider("Mask shaffofligi", 0.0, 1.0, 0.5)
    if f:
        img = Image.open(f).convert("RGB")
        with torch.no_grad():
            pred = model(to_tensor(img, meta["img_size"], meta["mean"], meta["std"])).argmax(1)[0].numpy()
        # Mask'ni asl rasm o'lchamiga qaytaramiz (NEAREST - 0/1 qiymatlar aralashmaydi)
        mask = np.array(Image.fromarray((pred * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)) > 127
        over = np.array(img).astype(float)
        over[mask] = (1 - alpha) * over[mask] + alpha * np.array([30, 144, 255])  # suvni ko'k rang bilan bo'yaymiz
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="Asl rasm", use_container_width=True)
        c2.image(mask.astype(np.uint8) * 255, caption="Bashorat qilingan mask", use_container_width=True)
        c3.image(over.astype(np.uint8), caption=f"Overlay · suv maydoni: {mask.mean():.1%}", use_container_width=True)
