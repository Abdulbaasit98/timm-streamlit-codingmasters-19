"""Bizning MeanAveragePrecision natijasini rasmiy pycocotools bilan solishtirish.
Tasodifiy GT va "shovqinli" bashoratlar yaratiladi; ikkala usul bir xil javob berishi kerak."""
import contextlib
import io
import os
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from map_metric import MeanAveragePrecision  # noqa: E402


def make_data(seed, n_img=30, n_cls=3):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(n_img):
        k = rng.integers(1, 6)
        xy = rng.uniform(0, 400, (k, 2)); wh = rng.uniform(20, 120, (k, 2))
        gt = np.hstack([xy, xy + wh]); gl = rng.integers(0, n_cls, k)
        pb, ps, pl = [], [], []
        for b, l in zip(gt, gl):
            if rng.random() < 0.85:  # 85% GT topiladi, box biroz siljigan
                pb.append(b + rng.normal(0, 8, 4)); ps.append(rng.uniform(0.3, 1)); pl.append(l)
        for _ in range(rng.integers(0, 4)):  # yolg'on detectionlar
            xy = rng.uniform(0, 400, 2); wh = rng.uniform(20, 120, 2)
            pb.append(np.r_[xy, xy + wh]); ps.append(rng.uniform(0, 0.8)); pl.append(rng.integers(0, n_cls))
        data.append((np.array(pb).reshape(-1, 4), np.array(ps), np.array(pl), gt, gl))
    return data


def coco_eval(data):
    images, anns, dets = [], [], []
    for i, (pb, ps, pl, gt, gl) in enumerate(data):
        images.append({"id": i, "width": 600, "height": 600})
        for b, l in zip(gt, gl):
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(l), "bbox": [b[0], b[1], w, h],
                         "area": w * h, "iscrowd": 0})
        for b, s, l in zip(pb, ps, pl):
            dets.append({"image_id": i, "category_id": int(l), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                         "score": float(s)})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": c} for c in range(3)]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets)
        e = COCOeval(gt, dt, "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
    return e.stats[0], e.stats[1], e.stats[2]


def test_matches_pycocotools():
    for seed in range(5):
        data = make_data(seed)
        m = MeanAveragePrecision()
        for d in data:
            m.update(*d)
        r = m.compute()
        ref = coco_eval(data)
        ours = (r["mAP@[.5:.95]"], r["mAP@0.50"], r["mAP@0.75"])
        print(f"seed {seed}: ours {np.round(ours, 4)} | pycocotools {np.round(ref, 4)}")
        assert np.allclose(ours, ref, atol=1e-6), (ours, ref)


if __name__ == "__main__":
    test_matches_pycocotools()
    print("OK: natijalar pycocotools bilan bir xil")
