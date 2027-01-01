"""Umumiy yordamchi funksiyalar: dataset papkasini aniqlash, seed, grafiklar.

Kaggle datasetlari har xil tuzilishda keladi (images/masks, Image/Mask, train/test/...).
Shuning uchun kod papkalarni "taxmin qilib" topadi va topganini ekranga chiqaradi -
siz uni ko'z bilan tekshirasiz.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}
MASK_WORDS = ("mask", "label", "gt", "annotation", "seg")


def seed_everything(seed=42):
    """Natijalar har safar bir xil chiqishi uchun barcha tasodifiylik manbalarini bir xil seed bilan boshlaymiz."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_images(root):
    """root ichidagi barcha rasm fayllarini (IMG_EXT bo'yicha, kichik-katta harfga qaramay) rekursiv topib, tartiblangan ro'yxat qaytaradi."""
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


# ------------------------------------------------------------------ classification
def find_classification_samples(root):
    """Har bir rasm uchun (yo'l, class nomi, split) ni topadi.

    Class nomi = rasm turgan papka nomi (ImageFolder qoidasi: root/<class>/rasm.jpg).
    Agar yo'lda train/val/test papkasi bo'lsa, split shundan olinadi, aks holda None.
    """
    samples = []
    for p in list_images(root):
        parts = [x.lower() for x in p.relative_to(root).parts[:-1]]
        split = next((SPLIT_NAMES[x] for x in parts if x in SPLIT_NAMES), None)
        samples.append((str(p), p.parent.name, split))
    classes = sorted({c for _, c, _ in samples})
    return samples, classes


def split_samples(samples, classes, ratios=(0.8, 0.1, 0.1), seed=42):
    """Split'ni stratified qilamiz: har class'dan 80/10/10 olinadi, class nisbati saqlanadi.

    Agar dataset o'zi train/val/test bilan kelgan bo'lsa, o'shani ishlatamiz
    (yo'q qismini train'dan ajratib olamiz).
    """
    rng = random.Random(seed)
    have = {s for _, _, s in samples if s}
    out = {"train": [], "val": [], "test": []}
    if have >= {"train", "test"}:
        for path, c, s in samples:
            out[s or "train"].append((path, classes.index(c)))
        if not out["val"]:  # val yo'q bo'lsa train'ning 10% ini olamiz
            rng.shuffle(out["train"])
            k = len(out["train"]) // 10
            out["val"], out["train"] = out["train"][:k], out["train"][k:]
        return out
    by_cls = {}
    for path, c, _ in samples:
        by_cls.setdefault(c, []).append(path)
    for c, paths in by_cls.items():
        rng.shuffle(paths)
        n_tr, n_val = int(len(paths) * ratios[0]), int(len(paths) * ratios[1])
        for i, path in enumerate(paths):
            part = "train" if i < n_tr else "val" if i < n_tr + n_val else "test"
            out[part].append((path, classes.index(c)))
    return out


# ------------------------------------------------------------------ segmentation
def find_segmentation_pairs(root):
    """(rasm, mask) juftlarini topadi.

    Mask papkasi nomida mask/label/gt so'zi bor deb hisoblaymiz, qolganlari rasm papkasi.
    Juftlar fayl nomi bo'yicha (kengaytmasiz) moslanadi: Image/1.jpg <-> Mask/1.png
    """
    imgs, masks = {}, {}
    for p in list_images(root):
        parent = str(p.parent.relative_to(root)).lower()
        (masks if any(w in parent for w in MASK_WORDS) else imgs)[p.stem] = str(p)
    common = sorted(set(imgs) & set(masks))
    print(f"rasm: {len(imgs)} | mask: {len(masks)} | juft: {len(common)}")
    if len(common) < len(imgs):
        print(f"  ogohlantirish: {len(imgs) - len(common)} ta rasmning maskasi topilmadi (tashlab yuborildi)")
    return [(imgs[k], masks[k]) for k in common]


# ------------------------------------------------------------------ grafiklar
def plot_curves(hist, keys, path, title):
    """Train va validation egri chiziqlarini yonma-yon chizib, PNG qilib saqlaydi.

    hist: {"tr_loss": [...], "val_loss": [...], "tr_acc": [...], ...} ko'rinishidagi tarix.
    keys: [(kalit, nom), ...], masalan [("loss", "Loss"), ("acc", "Accuracy")] - har biri alohida grafik.
    path: saqlanadigan fayl yo'li, title: umumiy sarlavha.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(hist["tr_loss"]) + 1)
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4))
    for ax, (k, name) in zip(np.atleast_1d(axes), keys):
        ax.plot(ep, hist[f"tr_{k}"], label=f"Train {name}")
        ax.plot(ep, hist[f"val_{k}"], label=f"Validation {name}")
        ax.set_title(f"{name} Learning Curve")
        ax.set_xlabel("Epochs")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def save_fp16(model, path):
    """Og'irliklarni float16 da saqlaymiz: fayl 2 barobar kichik bo'ladi (GitHub va Streamlit uchun qulay).
    Yuklashda yana float32 ga qaytaramiz, aniqlikka deyarli ta'sir qilmaydi."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)  # "model.pt" kabi papkasiz yo'l ham ishlaydi
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save(sd, path)


def load_fp16(model, path, device="cpu"):
    """save_fp16 bilan saqlangan og'irliklarni yuklaydi: float16 tensorlar float32 ga qaytariladi.
    Model obyektining o'zini qaytaradi (zanjir qilib ishlatish uchun)."""
    sd = torch.load(path, map_location=device)
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return model
