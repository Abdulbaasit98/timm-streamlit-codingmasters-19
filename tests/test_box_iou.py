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


if __name__ == "__main__":
    test_box_iou()
    test_map_simple_cases()
    print("OK: box_iou va oddiy mAP misollari to'g'ri")
