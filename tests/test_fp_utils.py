"""Unit tests for fp_utils (no ComfyUI, no GPU, no weights needed)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fp_utils as U  # noqa: E402


def _rle(mask: np.ndarray) -> dict:
    enc = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(enc["size"]), "counts": enc["counts"].decode("utf-8")}


def _det(mask: np.ndarray, x1, y1, x2, y2) -> dict:
    h, w = mask.shape
    return {
        "xy": {"x": (x1 + x2) / 2 / w, "y": (y1 + y2) / 2 / h},
        "hw": {"h": (y2 - y1) / h, "w": (x2 - x1) / w},
        "mask_rle": _rle(mask),
    }


@pytest.fixture
def two_dets():
    h, w = 60, 100
    a = np.zeros((h, w), bool)
    a[10:20, 60:90] = True  # right, area 300
    b = np.zeros((h, w), bool)
    b[30:55, 5:25] = True  # left, lower, area 500
    return [_det(a, 60, 10, 90, 20), _det(b, 5, 30, 25, 55)], h, w


def test_decode_rle_roundtrip():
    m = np.zeros((7, 9), bool)
    m[2:5, 3:8] = True
    assert (U.decode_rle(_rle(m)) == m).all()


def test_detection_to_xyxy_and_clip():
    det = {"xy": {"x": 0.5, "y": 0.5}, "hw": {"h": 0.2, "w": 0.4}}
    assert U.detection_to_xyxy(det, 100, 50) == [30.0, 20.0, 70.0, 30.0]
    edge = {"xy": {"x": 0.0, "y": 1.0}, "hw": {"h": 0.5, "w": 0.5}}
    x1, y1, x2, y2 = U.detection_to_xyxy(edge, 100, 100)
    assert x1 == 0.0 and y2 == 100.0


def test_build_and_select(two_dets):
    dets, h, w = two_dets
    inst = U.build_instances(dets, w, h)
    assert [i["area"] for i in inst] == [300, 500]
    assert [i["area"] for i in U.select_instances(inst, "largest first", 0)] == [500, 300]
    assert [i["area"] for i in U.select_instances(inst, "left to right", 0)] == [500, 300]
    assert [i["area"] for i in U.select_instances(inst, "top to bottom", 0)] == [300, 500]
    assert [i["area"] for i in U.select_instances(inst, "model order", 1)] == [300]
    with pytest.raises(ValueError):
        U.select_instances(inst, "random", 0)


def test_union_and_empty(two_dets):
    dets, h, w = two_dets
    inst = U.build_instances(dets, w, h)
    u = U.union_mask(inst, h, w)
    assert u.dtype == np.float32 and u.shape == (h, w) and u.sum() == 800
    assert U.union_mask([], h, w).sum() == 0
    assert U.build_instances([], w, h) == []


def test_preview_shape(two_dets):
    from PIL import Image

    dets, h, w = two_dets
    inst = U.build_instances(dets, w, h)
    img = Image.new("RGB", (w, h), (10, 20, 30))
    out = U.render_preview(img, inst, "thing")
    assert out.shape == (h, w, 3) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.parametrize("box,factor", [([40, 20, 60, 30], 3.0), ([0, 0, 10, 10], 3.0), ([90, 50, 100, 60], 2.0),
                                        ([0, 0, 100, 60], 3.0)])
def test_crop_region_inside_image(box, factor):
    x1, y1, x2, y2 = U.make_crop_region(box, 100, 60, factor)
    assert 0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 60
    assert x1 <= box[0] and y1 <= box[1] and x2 >= box[2] and y2 >= box[3]


def test_build_segs_matches_impact_layout(two_dets):
    dets, h, w = two_dets
    inst = U.build_instances(dets, w, h)
    image = torch.rand(h, w, 3)
    segs = U.build_segs(image, inst, "thing", 3.0)
    assert len(segs) == 2
    s = segs[0]
    assert s._fields == ("cropped_image", "cropped_mask", "confidence", "crop_region", "bbox", "label",
                         "control_net_wrapper")
    x1, y1, x2, y2 = s.crop_region
    assert s.cropped_mask.shape == (y2 - y1, x2 - x1)
    assert tuple(s.cropped_image.shape) == (1, y2 - y1, x2 - x1, 3)
    assert s.bbox == [60, 10, 90, 20]
    # The cropped mask covers exactly the instance pixels.
    assert s.cropped_mask.sum() == 300


def test_json(two_dets):
    dets, h, w = two_dets
    inst = U.build_instances(dets, w, h)
    data = json.loads(U.instances_to_json([inst, []], "thing", [(h, w), (h, w)]))
    assert data[0]["instances"][1]["mask_area"] == 500
    assert data[1]["instances"] == []
    assert data[0]["width"] == w and data[0]["query"] == "thing"


def test_comfy_image_to_pil():
    t = torch.zeros(4, 5, 3)
    t[..., 0] = 1.0
    pil = U.comfy_image_to_pil(t)
    assert pil.size == (5, 4) and pil.getpixel((0, 0)) == (255, 0, 0)
