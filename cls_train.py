"""1-topshiriq (classification): timm'dan pretrained model olib, rice_leaf_disease datasetida o'qitish.

Asosiy g'oya - TRANSFER LEARNING:
  ImageNet'da (1.2 mln rasm) o'qitilgan model allaqachon qirra, tekstura, shakl kabi umumiy
  belgilarni taniydi. Biz faqat oxirgi qatlamni (classifier) o'z class sonimizga almashtirib,
  butun modelni kichik learning rate bilan "fine-tune" qilamiz.

Ishga tushirish:
    python cls_train.py --data datasetlar/rice_leaf_disease --model efficientnet_b0 --epochs 15
Natijalar: outputs/cls/ (grafiklar, metrikalar) va weights/cls_model.pt + weights/cls_meta.json (Streamlit uchun)
"""
import argparse
import json
import os
import time

import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from common import (find_classification_samples, plot_curves, save_fp16, seed_everything,
                    split_samples)


class ClsDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform  # items: [(yo'l, class_index), ...]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), y


def build_transforms(cfg, img_size):
    """cfg - timm modelning o'z sozlamalari (mean/std). Pretrained model qaysi normalizatsiya bilan
    o'qitilgan bo'lsa, biz ham aynan shuni ishlatishimiz SHART, aks holda u "boshqacha" rasm ko'radi."""
    mean, std = cfg["mean"], cfg["std"]
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),  # tasodifiy kesib, o'lchamni o'zgartirish
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),                            # barg rasmlari uchun vertikal flip ham ma'noli
        T.ColorJitter(0.2, 0.2, 0.1),                      # yorug'lik o'zgarishiga chidamlilik
        T.ToTensor(), T.Normalize(mean, std),
    ])
    eval_tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])
    return train_tf, eval_tf


def run_epoch(model, dl, loss_fn, device, opt=None, sched=None, scaler=None):
    """Bitta epoch: `opt` berilsa train rejimi (backward + AMP + har qadamda lr scheduler),
    aks holda faqat baholash (gradientsiz).

    Qaytaradi: (o'rtacha loss, accuracy, haqiqiy label'lar tensori, bashorat tensori).
    Label va bashoratlar CPU'da qaytadi - confusion matrix / F1 hisoblash uchun.
    """
    train = opt is not None
    model.train(train)
    tot, correct, n = 0.0, 0, 0
    ys, ps = [], []
    for x, y in tqdm(dl, leave=False, desc="train" if train else "eval"):
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device, enabled=device == "cuda"):
            out = model(x)                 # logits: [B, n_classes]
            loss = loss_fn(out, y)
        if train:
            opt.zero_grad()
            scaler.scale(loss).backward()  # AMP: gradientlarni masshtablab hisoblaymiz
            scaler.step(opt)
            scaler.update()
            sched.step()                   # har qadamda lr ni yangilaymiz (cosine)
        tot += loss.item() * x.size(0)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        n += x.size(0)
        ys.append(y.cpu())
        ps.append(pred.cpu())
    return tot / n, correct / n, torch.cat(ys), torch.cat(ps)


def confusion_and_f1(y, p, n_cls):
    """Confusion matrix va har class uchun F1.

    cm[i][j] - haqiqiy class i bo'lib, j deb bashorat qilingan rasmlar soni.
    F1 = 2TP / (2TP + FP + FN); rasm bo'lmagan class uchun 0 (nolga bo'lishdan himoya).
    Qaytaradi: (cm ro'yxat ko'rinishida, [f1_class0, f1_class1, ...]).
    """
    cm = torch.zeros(n_cls, n_cls, dtype=torch.long)
    for t, q in zip(y, p):
        cm[t, q] += 1
    f1 = []
    for c in range(n_cls):
        tp = cm[c, c].item()
        fp = cm[:, c].sum().item() - tp
        fn = cm[c, :].sum().item() - tp
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return cm.tolist(), f1


def plot_confusion(cm, classes, path, title):
    """Confusion matrix'ni har katakda son yozilgan heatmap sifatida `path` ga PNG qilib saqlaydi.
    Qatorlar - haqiqiy class, ustunlar - bashorat."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(len(classes) + 3, len(classes) + 2))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Bashorat")
    ax.set_ylabel("Haqiqiy")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasetlar/rice_leaf_disease")
    ap.add_argument("--model", default="efficientnet_b0", help="timm model nomi, masalan resnet50, convnext_tiny")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--out_dir", default="outputs/cls")
    ap.add_argument("--weights_dir", default="weights")
    args = ap.parse_args()
    seed_everything(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Data
    samples, classes = find_classification_samples(args.data)
    splits = split_samples(samples, classes)
    print(f"class'lar ({len(classes)}): {classes}")
    for k, v in splits.items():
        print(f"  {k}: {len(v)} rasm")

    # 2) Model: timm.create_model - bitta qator bilan yuzlab pretrained modellardan birini olish.
    #    num_classes berilsa, timm oxirgi qatlamni avtomatik almashtiradi.
    model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=len(classes))
    cfg = timm.data.resolve_data_config({}, model=model)  # modelning mean/std sozlamalari
    train_tf, eval_tf = build_transforms(cfg, args.img_size)
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device == "cuda")
    tr_dl = DataLoader(ClsDataset(splits["train"], train_tf), shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(ClsDataset(splits["val"], eval_tf), **kw)
    te_dl = DataLoader(ClsDataset(splits["test"], eval_tf), **kw)
    model.to(device)

    # 3) Loss, optimizer, scheduler
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)  # haddan tashqari ishonchdan saqlaydi
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_dl),
                                                pct_start=0.1)  # warmup + cosine pasayish
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    # 4) Train + validation, EarlyStopping
    hist = {k: [] for k in ["tr_loss", "tr_acc", "val_loss", "val_acc", "sec"]}
    best, bad, ckpt = -1.0, 0, os.path.join(args.out_dir, "best.pt")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta, _, _ = run_epoch(model, tr_dl, loss_fn, device, opt, sched, scaler)
        with torch.no_grad():
            vl, va, _, _ = run_epoch(model, val_dl, loss_fn, device)
        for k, v in zip(hist, [tl, ta, vl, va, time.time() - t0]):
            hist[k].append(v)
        print(f"[{ep:02d}/{args.epochs}] train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f} | {hist['sec'][-1]:.0f}s")
        if va > best:
            best, bad = va, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print("EarlyStopping")
                break

    # 5) Test: eng yaxshi checkpoint bilan
    model.load_state_dict(torch.load(ckpt, map_location=device))
    with torch.no_grad():
        tl, tacc, y, p = run_epoch(model, te_dl, loss_fn, device)
    cm, f1 = confusion_and_f1(y, p, len(classes))
    res = {"model": args.model, "classes": classes, "img_size": args.img_size,
           "mean": list(cfg["mean"]), "std": list(cfg["std"]),
           "test_acc": tacc, "macro_f1": sum(f1) / len(f1), "f1_per_class": f1, "confusion": cm,
           "n_test": len(y), "best_val_acc": best, "best_epoch": hist["val_acc"].index(best) + 1,
           "epochs_run": len(hist["tr_loss"]), "pretrained": not args.no_pretrained}
    print(f"TEST: acc {tacc:.4f} | macro F1 {res['macro_f1']:.4f}")

    json.dump(hist, open(os.path.join(args.out_dir, "history.json"), "w"), indent=2)
    json.dump(res, open(os.path.join(args.out_dir, "test_metrics.json"), "w"), indent=2)
    plot_curves(hist, [("loss", "Loss"), ("acc", "Accuracy")], os.path.join(args.out_dir, "curves.png"),
                f"{args.model} | rice leaf disease")
    plot_confusion(cm, classes, os.path.join(args.out_dir, "confusion.png"), f"test acc {tacc:.3f}")

    # 6) Streamlit uchun: yengil og'irliklar + meta ma'lumot (class nomlari, normalizatsiya)
    save_fp16(model, os.path.join(args.weights_dir, "cls_model.pt"))
    json.dump(res, open(os.path.join(args.weights_dir, "cls_meta.json"), "w"), indent=2)
    print("Saqlandi:", args.weights_dir)


if __name__ == "__main__":
    main()
