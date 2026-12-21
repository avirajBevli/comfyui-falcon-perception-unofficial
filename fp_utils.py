"""Pure helpers for the Falcon Perception ComfyUI nodes.

Nothing in this module imports ComfyUI, so the tests can run it without a
ComfyUI install. ComfyUI tensor conventions used here:

- IMAGE: float32 tensor [B, H, W, C], values 0..1, RGB.
- MASK:  float32 tensor [B, H, W], values 0..1.
"""

from __future__ import annotations

import json
from collections import namedtuple
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils

SORT_MODES = ("model order", "largest first", "left to right", "top to bottom")

# Same fields and order as the SEG tuple in ComfyUI-Impact-Pack (impact/core.py),
# so the SEGS output plugs into Impact Pack detailer nodes without importing it.
SEG = namedtuple(
    "SEG",
    ["cropped_image", "cropped_mask", "confidence", "crop_region", "bbox", "label", "control_net_wrapper"],
    defaults=[None],
)

# Distinct, readable overlay colors (RGB).
_PALETTE = [
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128),
]


def estimate_inference_memory(batch: int, height: int, width: int, max_image_size: int, dtype_size: int) -> int:
    """Working memory in bytes (without weights) to segment `batch` images of one size.

    Two parts dominate: the KV cache, allocated up front for the prompt plus the
    2048 tokens reserved for generation, and the full-resolution feature maps.
    """
    scale = max_image_size / max(height, width)
    if scale > 1:
        scale = max(1.0, min(scale, 256 / min(height, width)))  # small images are enlarged to 256 px
    pixels = height * width * scale * scale
    tokens = pixels / 16**2 + 128 + 2048
    kv_cache = 28 * 2 * 16 * 128 * tokens  # layers * (key, value) * heads * head_dim
    features = 256 * pixels * 2
    return int(batch * (kv_cache + features) * dtype_size)


def comfy_image_to_pil(image_hwc: torch.Tensor) -> Image.Image:
    """Convert one ComfyUI image [H, W, C] (0..1) to an RGB PIL image."""
    arr = (image_hwc.detach().cpu().float().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return Image.fromarray(arr[..., :3], mode="RGB")


def decode_rle(rle: dict) -> np.ndarray:
    """Decode a COCO RLE dict (counts as str or bytes) to a bool array [H, W]."""
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("utf-8")
    return mask_utils.decode({"size": list(rle["size"]), "counts": counts}).astype(bool)


def detection_to_xyxy(det: dict, width: int, height: int) -> list[float]:
    """Convert a Falcon Perception detection (normalized center + size) to a pixel box."""
    cx, cy = float(det["xy"]["x"]) * width, float(det["xy"]["y"]) * height
    bw, bh = float(det["hw"]["w"]) * width, float(det["hw"]["h"]) * height
    x1, y1 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
    x2, y2 = min(float(width), cx + bw / 2), min(float(height), cy + bh / 2)
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    """Tight pixel box [x1, y1, x2, y2] (exclusive end) of a bool mask, or None if empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def build_instances(detections: list[dict], width: int, height: int) -> list[dict]:
    """Turn raw `model.generate` output for one image into instances with decoded masks."""
    instances = []
    for det in detections:
        mask = decode_rle(det["mask_rle"]) if det.get("mask_rle") else np.zeros((height, width), bool)
        if mask.shape != (height, width):
            # Masks come back at the original size; guard against a mismatch anyway.
            mask = np.array(Image.fromarray(mask).resize((width, height), Image.NEAREST))
        instances.append({
            "box": detection_to_xyxy(det, width, height),
            "mask": mask,
            "area": int(mask.sum()),
        })
    return instances


def select_instances(instances: list[dict], sort_by: str, max_instances: int) -> list[dict]:
    """Sort instances and keep the first `max_instances` (0 keeps all)."""
    if sort_by not in SORT_MODES:
        raise ValueError(f"sort_by must be one of {SORT_MODES}, got {sort_by!r}")
    if sort_by == "largest first":
        instances = sorted(instances, key=lambda i: -i["area"])
    elif sort_by == "left to right":
        instances = sorted(instances, key=lambda i: (i["box"][0], i["box"][1]))
    elif sort_by == "top to bottom":
        instances = sorted(instances, key=lambda i: (i["box"][1], i["box"][0]))
    if max_instances > 0:
        instances = instances[:max_instances]
    return instances


def union_mask(instances: list[dict], height: int, width: int) -> np.ndarray:
    """Union of all instance masks as a float32 array [H, W]."""
    out = np.zeros((height, width), dtype=bool)
    for inst in instances:
        out |= inst["mask"]
    return out.astype(np.float32)


def render_preview(image: Image.Image, instances: list[dict], label: str, alpha: float = 0.45) -> np.ndarray:
    """Draw colored masks, boxes and indices over the image. Returns float32 [H, W, 3] in 0..1."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    for k, inst in enumerate(instances):
        color = np.array(_PALETTE[k % len(_PALETTE)], dtype=np.float32)
        overlay[inst["mask"]] = overlay[inst["mask"]] * (1 - alpha) + color * alpha
    canvas = Image.fromarray(overlay.round().astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    line = max(2, round(min(canvas.size) / 300))
    for k, inst in enumerate(instances):
        color = _PALETTE[k % len(_PALETTE)]
        x1, y1, x2, y2 = inst["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f"{k}: {label}" if label else str(k)
        tx, ty = x1 + line, max(0, y1 - 12 - line)
        tw = draw.textlength(text)
        draw.rectangle([tx - 1, ty, tx + tw + 2, ty + 12], fill=color)
        draw.text((tx, ty), text, fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def make_crop_region(box: list[float], width: int, height: int, crop_factor: float) -> list[int]:
    """Box grown by `crop_factor` around its center, shifted and clipped to stay inside the image.

    Mirrors Impact Pack's crop region rule, so detailers get the same context
    they would get from Impact's own detectors.
    """
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cw, ch = min(bw * crop_factor, width), min(bh * crop_factor, height)
    cx, cy = x1 + bw / 2, y1 + bh / 2
    nx1, ny1 = cx - cw / 2, cy - ch / 2
    nx1 = min(max(0.0, nx1), width - cw)
    ny1 = min(max(0.0, ny1), height - ch)
    nx2, ny2 = nx1 + cw, ny1 + ch
    return [int(nx1), int(ny1), int(round(nx2)), int(round(ny2))]


def build_segs(
    image_hwc: torch.Tensor,
    instances: list[dict],
    label: str,
    crop_factor: float,
) -> list[SEG]:
    """Build Impact Pack SEG tuples for one image."""
    height, width = image_hwc.shape[0], image_hwc.shape[1]
    segs = []
    for inst in instances:
        tight = mask_bbox(inst["mask"])
        bbox = tight if tight is not None else [int(v) for v in inst["box"]]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        x1, y1, x2, y2 = make_crop_region(bbox, width, height, crop_factor)
        cropped_mask = inst["mask"][y1:y2, x1:x2].astype(np.float32)
        cropped_image = image_hwc[y1:y2, x1:x2, :].unsqueeze(0).clone()
        segs.append(SEG(cropped_image, cropped_mask, 1.0, [x1, y1, x2, y2], bbox, label, None))
    return segs


def instances_to_json(per_image: list[list[dict]], label: str, sizes: list[tuple[int, int]]) -> str:
    """Serialize boxes and areas for every image in the batch."""
    out: list[dict[str, Any]] = []
    for b, (instances, (h, w)) in enumerate(zip(per_image, sizes)):
        out.append({
            "image_index": b,
            "width": w,
            "height": h,
            "query": label,
            "instances": [
                {"index": k, "box_xyxy": inst["box"], "mask_area": inst["area"]}
                for k, inst in enumerate(instances)
            ],
        })
    return json.dumps(out)
