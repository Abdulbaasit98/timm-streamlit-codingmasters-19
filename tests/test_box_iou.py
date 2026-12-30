"""box_iou va MeanAveragePrecision uchun qo'lda hisoblangan kichik misollar.
Faqat numpy kerak: python tests/test_box_iou.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from map_metric import MeanAveragePrecision, box_iou  # noqa: E402


def test_box_iou():
    a = [[0, 0, 10, 10]]
    # bir xil box -> 1
    assert np.isclose(box_iou(a, a)[0, 0], 1.0)
    # yarim siljigan: kesishma 5*5=25, birlashma 100+100-25=175 -> 1/7
    assert np.isclose(box_iou(a, [[5, 5, 15, 15]])[0, 0], 25 / 175)
    # faqat cheti tegib turadi -> kesishma 0
    assert box_iou(a, [[10, 0, 20, 10]])[0, 0] == 0.0
    # umuman uzoq -> 0
    assert box_iou(a, [[50, 50, 60, 60]])[0, 0] == 0.0
    # ikkalasi ham nol maydonli -> nolga bo'lish o'rniga 0
    assert box_iou([[1, 1, 1, 1]], [[1, 1, 1, 1]])[0, 0] == 0.0
    # matritsa shakli [N, M]
    assert box_iou(np.zeros((2, 4)), np.zeros((3, 4))).shape == (2, 3)


def test_map_simple_cases():
    gt = [[10, 10, 50, 50]]
    # aniq bashorat -> AP = 1
    m = MeanAveragePrecision(iou_thresholds=[0.5])
    m.update([[10, 10, 50, 50]], [0.9], [0], gt, [0])
    assert np.isclose(m.compute()["mAP@0.50"], 1.0)
    # bashorat yo'q -> AP = 0
    m = MeanAveragePrecision(iou_thresholds=[0.5])
    m.update(np.zeros((0, 4)), [], [], gt, [0])
    assert np.isclose(m.compute()["mAP@0.50"], 0.0)


def test_map_duplicate_and_unknown_class():
    gt = [[0, 0, 10, 10], [20, 20, 30, 30]]
    # bitta GT ga ikki marta tushgan bashorat: ikkinchisi FP bo'ladi.
    # TP/FP = [1, 0, 1] -> recall = [0.5, 0.5, 1], precision envelope = [1, 2/3, 2/3]
    # 101 nuqta: recall 0..0.50 (51 ta) da 1, 0.51..1.00 (50 ta) da 2/3
    m = MeanAveragePrecision(iou_thresholds=[0.5])
    m.update([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8, 0.7], [0, 0, 0], gt, [0, 0])
    assert np.isclose(m.compute()["mAP@0.50"], (51 + 50 * 2 / 3) / 101)
    # GT da yo'q class (1) bashorati o'rtachaga kirmaydi
    m = MeanAveragePrecision(iou_thresholds=[0.5])
    m.update([[0, 0, 10, 10], [40, 40, 50, 50]], [0.9, 0.95], [0, 1], gt[:1], [0])
    out = m.compute()
    assert np.isclose(out["mAP@0.50"], 1.0)
    assert list(out["AP_per_class@0.50"]) == [0]


def test_map_max_dets_and_iou_range():
    gt = [[0, 0, 10, 10]]
    # max_dets=1: har rasm/class uchun faqat eng yuqori score'li bashorat qoladi.
    # Bu yerda u noto'g'ri joyda, to'g'risi (past score) tashlanadi -> AP = 0.
    # (Kesilmaganda TP/FP = [0, 1] -> AP 0.5 bo'lardi.)
    m = MeanAveragePrecision(iou_thresholds=[0.5], max_dets=1)
    m.update([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.5], [0, 0], gt, [0])
    assert np.isclose(m.compute()["mAP@0.50"], 0.0)
    m = MeanAveragePrecision(iou_thresholds=[0.5], max_dets=2)
    m.update([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.5], [0, 0], gt, [0])
    assert np.isclose(m.compute()["mAP@0.50"], 0.5)
    # IoU = 82/100 = 0.82: threshold 0.50..0.80 (7 ta) da TP, 0.85..0.95 (3 ta) da FP
    # -> mAP@[.5:.95] = 7/10, mAP@0.75 = 1
    m = MeanAveragePrecision()
    m.update([[0, 0, 10, 8.2]], [0.9], [0], gt, [0])
    out = m.compute()
    assert np.isclose(out["mAP@[.5:.95]"], 0.7)
    assert np.isclose(out["mAP@0.75"], 1.0)


def test_map_multi_image_and_class_average():
    # 0-rasm: class 0 GT va uning ustidagi to'g'ri bashorat (score 0.8).
    # 1-rasm: class 0 GT yo'q, lekin class 0 bashorati bor (score 0.9) -> FP;
    #         class 1 GT va uning ustidagi to'g'ri bashorat.
    # class 0: score bo'yicha TP/FP = [0, 1] -> recall = [0, 1], precision envelope = [0.5, 0.5] -> AP 0.5
    # class 1: AP 1 -> mAP = (0.5 + 1) / 2 = 0.75
    m = MeanAveragePrecision(iou_thresholds=[0.5])
    m.update([[0, 0, 10, 10]], [0.8], [0], [[0, 0, 10, 10]], [0])
    m.update([[0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.7], [0, 1], [[20, 20, 30, 30]], [1])
    out = m.compute()
    assert np.isclose(out["AP_per_class@0.50"][0], 0.5)
    assert np.isclose(out["AP_per_class@0.50"][1], 1.0)
    assert np.isclose(out["mAP@0.50"], 0.75)


if __name__ == "__main__":
    test_box_iou()
    test_map_simple_cases()
    test_map_duplicate_and_unknown_class()
    test_map_max_dets_and_iou_range()
    test_map_multi_image_and_class_average()
    print("OK: box_iou va oddiy mAP misollari to'g'ri")
