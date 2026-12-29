"""3(c)-topshiriq: mean Average Precision (mAP) ni hisoblaydigan class.

Qadamlar (QOLLANMA.md da kichik misol bilan qo'lda hisoblangan):
  1. IoU: ikki box qanchalik ustma-ust tushadi = kesishma maydoni / birlashma maydoni.
  2. Har bir class uchun barcha bashoratlarni score bo'yicha kamayish tartibida saralaymiz.
  3. Har bir bashorat uchun: shu rasmdagi, shu class'dagi, hali "band qilinmagan" GT box'lar ichidan
     IoU eng kattasini topamiz. IoU >= threshold bo'lsa TP (va o'sha GT band bo'ladi), aks holda FP.
     Bitta GT faqat bitta bashoratga mos kelishi mumkin - takroriy detection FP bo'ladi.
  4. Ketma-ket TP/FP lardan precision va recall egri chizig'ini quramiz:
        precision = TP / (TP + FP),   recall = TP / (jami GT soni)
  5. AP = precision-recall egri chizig'i ostidagi yuza.
     COCO usuli: precision'ni o'ngdan chapga "tekislaymiz" (har nuqtada o'ngdagi maksimum),
     so'ng recall = 0, 0.01, ..., 1.00 (101 nuqta) dagi precision'ni o'rtachalaymiz.
  6. mAP = barcha class'lar AP larining o'rtachasi.
     COCO mAP@[.5:.95] = IoU threshold 0.50, 0.55, ..., 0.95 (10 ta) bo'yicha yana o'rtacha.

Box formati: [x1, y1, x2, y2] (piksel).
"""
from collections import defaultdict

import numpy as np


def box_iou(a, b):
    """a: [N,4], b: [M,4] -> IoU matritsasi [N,M]."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


class MeanAveragePrecision:
    """Foydalanish:
        m = MeanAveragePrecision()
        for har bir rasm:
            m.update(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels)
        print(m.compute())   # {'mAP@[.5:.95]': ..., 'mAP@0.50': ..., 'mAP@0.75': ..., 'AP_per_class@0.50': {...}}
    """

    def __init__(self, iou_thresholds=None, max_dets=100):
        self.iou_thresholds = np.linspace(0.5, 0.95, 10) if iou_thresholds is None else np.asarray(iou_thresholds)
        self.max_dets = max_dets
        self.preds = []   # (img_id, label, score, box)
        self.gts = defaultdict(list)  # (img_id, label) -> [box, ...]
        self.n_img = 0

    def update(self, pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels):
        """Bitta rasmning bashoratlari va GT larini qo'shadi.

        pred_boxes: [N,4], pred_scores: [N], pred_labels: [N]
        gt_boxes: [M,4], gt_labels: [M]   (box = [x1, y1, x2, y2])
        """
        img = self.n_img
        self.n_img += 1
        for b, l in zip(np.asarray(gt_boxes).reshape(-1, 4), gt_labels):
            self.gts[(img, int(l))].append(b)
        # COCO kabi: har rasm va har class uchun eng yuqori score'li max_dets ta bashorat olinadi
        by_cls = defaultdict(list)
        for b, s, l in zip(np.asarray(pred_boxes).reshape(-1, 4), pred_scores, pred_labels):
            by_cls[int(l)].append((float(s), b))
        for l, items in by_cls.items():
            items.sort(key=lambda t: -t[0])
            for s, b in items[: self.max_dets]:
                self.preds.append((img, l, s, b))

    def _ap_one_class(self, label, thr):
        """Bitta class uchun bitta IoU threshold'da AP ni hisoblaydi (yuqoridagi 2-5 qadamlar).

        label: class raqami, thr: IoU threshold (masalan 0.5).
        Qaytaradi: AP (0..1 oralig'ida float) yoki None - agar bu class GT'da umuman bo'lmasa.
        """
        gts = {k[0]: np.array(v) for k, v in self.gts.items() if k[1] == label}
        n_gt = sum(len(v) for v in gts.values())
        if n_gt == 0:
            return None  # bu class GT da yo'q -> o'rtachaga kirmaydi (COCO kabi)
        dets = [p for p in self.preds if p[1] == label]
        dets.sort(key=lambda t: -t[2])  # barcha rasmlar bo'yicha score kamayish tartibida
        used = {img: np.zeros(len(v), bool) for img, v in gts.items()}
        tp = np.zeros(len(dets))
        for i, (img, _, _, box) in enumerate(dets):
            if img not in gts:
                continue  # bu rasmda shu class GT yo'q -> FP
            ious = box_iou(box, gts[img])[0]
            ious[used[img]] = -1           # band qilingan GT larni chiqarib tashlaymiz
            j = int(ious.argmax())
            if ious[j] >= thr:
                tp[i], used[img][j] = 1, True
        fp = 1 - tp
        tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
        recall = tp_c / n_gt
        precision = tp_c / np.maximum(tp_c + fp_c, 1e-12)
        # precision'ni o'ngdan chapga monoton qilish (envelope)
        for k in range(len(precision) - 2, -1, -1):
            precision[k] = max(precision[k], precision[k + 1])
        # 101 nuqtali interpolatsiya (COCO)
        rec_points = np.linspace(0, 1, 101)
        idx = np.searchsorted(recall, rec_points, side="left")
        sampled = np.array([precision[k] if k < len(precision) else 0.0 for k in idx])
        return float(sampled.mean())

    def compute(self):
        """Yig'ilgan barcha rasmlar bo'yicha natija lug'atini qaytaradi.

        'mAP@0.50' va 'mAP@0.75' kalitlari faqat shu threshold'lar iou_thresholds ichida bo'lsa qo'shiladi.
        """
        labels = sorted({k[1] for k in self.gts})
        table = np.full((len(self.iou_thresholds), len(labels)), np.nan)
        for t, thr in enumerate(self.iou_thresholds):
            for c, lab in enumerate(labels):
                ap = self._ap_one_class(lab, thr)
                table[t, c] = np.nan if ap is None else ap
        out = {"mAP@[.5:.95]": float(np.nanmean(table))}
        for t, thr in enumerate(self.iou_thresholds):
            if np.isclose(thr, 0.5) or np.isclose(thr, 0.75):
                out[f"mAP@{thr:.2f}"] = float(np.nanmean(table[t]))
        i50 = int(np.argmin(np.abs(self.iou_thresholds - 0.5)))
        out["AP_per_class@0.50"] = {lab: float(table[i50, c]) for c, lab in enumerate(labels)}
        return out


if __name__ == "__main__":
    # Kichik misol: 1 ta rasm, 2 ta GT, 3 ta bashorat
    m = MeanAveragePrecision(iou_thresholds=[0.5])
    m.update(pred_boxes=[[10, 10, 50, 50], [12, 12, 52, 52], [100, 100, 140, 140]],
             pred_scores=[0.9, 0.8, 0.7], pred_labels=[0, 0, 0],
             gt_boxes=[[10, 10, 50, 50], [200, 200, 240, 240]], gt_labels=[0, 0])
    print(m.compute())
