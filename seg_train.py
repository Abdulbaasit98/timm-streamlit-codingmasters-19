"""1-topshiriq (semantic segmentation): timm encoderli UNet, flood datasetida.

timm'ning o'zi segmentation modeli bermaydi, u "backbone" (encoder) beradi.
segmentation_models_pytorch (smp) esa "tu-" prefiksi bilan istalgan timm modelini UNet'ning
encoder qismi qilib qo'yadi:  smp.Unet(encoder_name="tu-efficientnet_b0")
Encoder - ImageNet'da pretrained (timm'dan), decoder - 0 dan o'qitiladi.

Ishga tushirish:
    python seg_train.py --data datasetlar/flood --encoder tu-efficientnet_b0 --epochs 20
"""
import argparse
import json
import os
import time

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common import find_segmentation_pairs, plot_curves, save_fp16, seed_everything

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class SegDataset(Dataset):
    """(rasm, maska) juftliklaridan segmentation dataset.

    Maska kulrang (L) rejimda o'qiladi va binarlashtiriladi: >127 -> 1 (suv), qolgani -> 0 (fon).
    Qaytaradi: (image tensor [3,H,W], mask tensor [H,W], dtype long).
    """

    def __init__(self, pairs, transform):
        self.pairs, self.transform = pairs, transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = Image.open(ip).convert("RGB")
        mask = Image.open(mp).convert("L")
        if mask.size != img.size:  # o'lcham mos kelmasa - NEAREST (qiymatlar aralashmaydi)
            mask = mask.resize(img.size, Image.NEAREST)
        out = self.transform(image=np.array(img), mask=(np.array(mask) > 127).astype(np.int64))
        return out["image"], out["mask"].long()


def get_transforms(size, train):
    """Albumentations pipeline: Resize(size) + (train bo'lsa) flip/yorqinlik/affine + ImageNet Normalize.

    Augmentatsiyalar rasm va maskaga bir xil qo'llanadi (albumentations buni o'zi kuzatadi).
    """
    tfs = [A.Resize(size, size)]
    if train:
        tfs += [A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.3),
                A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), p=0.3)]
    return A.Compose(tfs + [A.Normalize(MEAN, STD), ToTensorV2()])


class SegMetrics:
    """PA va IoU butun epoch bo'yicha yig'iladi (batch o'rtachasi emas)."""

    def __init__(self, n_cls=2):
        self.inter = np.zeros(n_cls)
        self.union = np.zeros(n_cls)
        self.correct = self.total = 0
        self.n_cls = n_cls

    def update(self, logits, gt):
        """Bitta batch qo'shish: logits [B,C,H,W], gt [B,H,W] (class indekslari)."""
        pred = logits.argmax(1)
        self.correct += (pred == gt).sum().item()
        self.total += gt.numel()
        for c in range(self.n_cls):
            p, g = pred == c, gt == c
            self.inter[c] += (p & g).sum().item()
            self.union[c] += (p | g).sum().item()

    def result(self):
        """{'pa': piksel aniqligi, 'miou': class'lar bo'yicha o'rtacha IoU, 'iou': har class IoU} qaytaradi."""
        iou = [i / u if u else float("nan") for i, u in zip(self.inter, self.union)]
        return {"pa": self.correct / max(self.total, 1), "miou": float(np.nanmean(iou)), "iou": iou}


def run_epoch(model, dl, loss_fns, device, opt=None, sched=None, scaler=None):
    """Bitta epoch: `opt` berilsa train, aks holda faqat baholash (gradient hisoblanmaydi).

    loss_fns ro'yxatidagi loss'lar yig'indisi ishlatiladi (CE + Dice). Train rejimida
    `sched` va `scaler` ham berilishi kerak. Qaytaradi: SegMetrics.result() + {'loss': o'rtacha loss}.
    """
    train = opt is not None
    model.train(train)
    m, tot, n = SegMetrics(), 0.0, 0
    for x, y in tqdm(dl, leave=False, desc="train" if train else "eval"):
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device, enabled=device == "cuda"):
            out = model(x)
            # CrossEntropy (har piksel uchun) + Dice (obyekt shakli uchun): kichik obyektlarda ham yaxshi ishlaydi
            loss = sum(fn(out, y) for fn in loss_fns)
        if train:
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        tot += loss.item() * x.size(0)
        n += x.size(0)
        m.update(out.float(), y)
    r = m.result()
    r["loss"] = tot / n
    return r


def save_examples(model, ds, device, path, n=5):
    """`ds`dan birinchi n ta rasm uchun (Input, GT, Predicted + IoU) panelini `path`ga saqlaydi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    for i in range(min(n, len(ds))):
        x, y = ds[i]
        with torch.no_grad():
            p = model(x[None].to(device)).argmax(1)[0].cpu()
        inter, union = ((p == 1) & (y == 1)).sum().item(), ((p == 1) | (y == 1)).sum().item()
        for ax, im, t in zip(axes[i], [(x * std + mean).clamp(0, 1).permute(1, 2, 0), y, p],
                             ["Input Image", "GT Mask", f"Predicted (IoU={inter / union if union else 1:.3f})"]):
            ax.imshow(im, cmap=None if t == "Input Image" else "gray")
            ax.set_title(t, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasetlar/flood")
    ap.add_argument("--encoder", default="tu-efficientnet_b0", help="tu-<timm model nomi>")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", default="outputs/seg")
    ap.add_argument("--weights_dir", default="weights")
    ap.add_argument("--no_pretrained", action="store_true")
    args = ap.parse_args()
    seed_everything(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Data: juftlar va 80/10/10 split (seed bilan)
    pairs = find_segmentation_pairs(args.data)
    perm = np.random.RandomState(42).permutation(len(pairs))
    n_tr, n_val = int(len(pairs) * 0.8), int(len(pairs) * 0.1)
    parts = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_val], "test": perm[n_tr + n_val:]}
    ds = {k: SegDataset([pairs[i] for i in idx], get_transforms(args.img_size, k == "train")) for k, idx in parts.items()}
    print({k: len(v) for k, v in ds.items()})
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device == "cuda")
    tr_dl = DataLoader(ds["train"], shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(ds["val"], **kw)
    te_dl = DataLoader(ds["test"], **kw)

    # 2) Model: UNet + timm encoder (ImageNet pretrained)
    model = smp.Unet(encoder_name=args.encoder, encoder_weights=None if args.no_pretrained else "imagenet", classes=2).to(device)

    loss_fns = [torch.nn.CrossEntropyLoss(), smp.losses.DiceLoss(mode="multiclass")]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    # 3) Train + val
    hist = {k: [] for k in ["tr_loss", "tr_miou", "tr_pa", "val_loss", "val_miou", "val_pa", "sec"]}
    best, bad, ckpt = -1.0, 0, os.path.join(args.out_dir, "best.pt")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, tr_dl, loss_fns, device, opt, sched, scaler)
        with torch.no_grad():
            va = run_epoch(model, val_dl, loss_fns, device)
        for s, r in (("tr", tr), ("val", va)):
            for k in ("loss", "miou", "pa"):
                hist[f"{s}_{k}"].append(r[k])
        hist["sec"].append(time.time() - t0)
        print(f"[{ep:02d}/{args.epochs}] train loss {tr['loss']:.4f} mIoU {tr['miou']:.4f} | "
              f"val loss {va['loss']:.4f} mIoU {va['miou']:.4f} PA {va['pa']:.4f} | {hist['sec'][-1]:.0f}s")
        if va["miou"] > best:
            best, bad = va["miou"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print("EarlyStopping")
                break

    # 4) Test
    model.load_state_dict(torch.load(ckpt, map_location=device))
    with torch.no_grad():
        te = run_epoch(model, te_dl, loss_fns, device)
    res = {"encoder": args.encoder, "img_size": args.img_size, "mean": MEAN, "std": STD,
           "classes": ["background", "flood"], "test_miou": te["miou"], "test_pa": te["pa"],
           "test_iou_per_class": te["iou"], "n_test": len(ds["test"]), "best_val_miou": best,
           "best_epoch": hist["val_miou"].index(best) + 1, "epochs_run": len(hist["tr_loss"])}
    print(f"TEST: mIoU {te['miou']:.4f} | flood IoU {te['iou'][1]:.4f} | PA {te['pa']:.4f}")

    json.dump(hist, open(os.path.join(args.out_dir, "history.json"), "w"), indent=2)
    json.dump(res, open(os.path.join(args.out_dir, "test_metrics.json"), "w"), indent=2)
    plot_curves(hist, [("loss", "Loss"), ("miou", "mIoU"), ("pa", "Pixel Accuracy")],
                os.path.join(args.out_dir, "curves.png"), f"UNet ({args.encoder}) | flood")
    save_examples(model, ds["test"], device, os.path.join(args.out_dir, "inference.png"))
    save_fp16(model, os.path.join(args.weights_dir, "seg_model.pt"))
    json.dump(res, open(os.path.join(args.weights_dir, "seg_meta.json"), "w"), indent=2)
    print("Saqlandi:", args.weights_dir)


if __name__ == "__main__":
    main()
