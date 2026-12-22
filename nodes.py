"""ComfyUI nodes for Falcon Perception (v1).

Two nodes:
- Falcon Perception Loader: downloads tiiuae/Falcon-Perception into
  ComfyUI/models/falcon_perception and loads it with its Hugging Face remote code.
- Falcon Perception Segment: text query in, instance masks out (union MASK,
  per-instance MASK batch, Impact Pack SEGS, preview IMAGE, boxes JSON, count).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

from .fp_utils import (
    SORT_MODES,
    build_instances,
    build_segs,
    comfy_image_to_pil,
    estimate_inference_memory,
    instances_to_json,
    render_preview,
    select_instances,
    union_mask,
)

log = logging.getLogger("falcon_perception")

MODEL_FOLDER = "falcon_perception"
MODEL_DIR = os.path.join(folder_paths.models_dir, MODEL_FOLDER)
folder_paths.add_model_folder_path(MODEL_FOLDER, MODEL_DIR)

REPO_ID = "tiiuae/Falcon-Perception"
# "main" is the released model. "19-08-2026" is the GRPO post-trained revision
# (better recall in crowded scenes, same architecture).
# Each choice is pinned to a Hub commit: the model runs its own Python code
# (trust_remote_code), so a later push to the Hub repo must not change what
# runs on users' machines without a new release of this pack.
REVISIONS = {
    "main": "a3e21ada0abd533393776ffab8908a728f775509",
    "19-08-2026": "54916b3dec58565fafc6d82eb3051fe7246ab666",
}
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
FP_MODEL_TYPE = "FALCON_PERCEPTION_MODEL"
# The model's context is 8192 tokens and generation reserves 2048 of them;
# 1024 px on the long side (16 px patches) keeps every aspect ratio inside it.
MAX_IMAGE_SIDE = 1024
BATCH_CHUNK = 4


class FalconPerception(torch.nn.Module):
    """Holds the Hugging Face model for ModelPatcher.

    ModelPatcher assigns `model.device`, which is a read-only property on
    transformers models, so the patcher gets this plain module instead.
    """

    def __init__(self, hf_model: torch.nn.Module):
        super().__init__()
        self.hf_model = hf_model
        self.device = None  # set by ModelPatcher


class FalconPerceptionPatcher(comfy.model_patcher.ModelPatcher):
    """ModelPatcher that loads and unloads the model as a whole.

    ComfyUI can keep part of a model on the CPU only when its layers come from
    comfy.ops, which cast weights on the fly. The remote code uses plain torch
    layers, so a partial load would fail with a device mismatch.
    """

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        return super().partially_load(device_to, 1e32, force_patch_weights=force_patch_weights)

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        return 0  # nothing freed: ComfyUI then unloads the whole model


@dataclass
class FalconPerceptionHandle:
    # ComfyUI only keeps a weak reference to loaded patchers; this one keeps the model alive.
    patcher: FalconPerceptionPatcher
    repo_id: str
    revision: str
    dtype: torch.dtype
    compile: bool

    @property
    def model(self) -> torch.nn.Module:
        return self.patcher.model.hf_model


def _local_model_dir(repo_id: str, revision: str) -> str:
    """Existing copy in any registered falcon_perception folder, else the default location."""
    name = repo_id.split("/")[-1] + ("" if revision == "main" else f"-{revision}")
    for base in folder_paths.get_folder_paths(MODEL_FOLDER):
        candidate = os.path.join(base, name)
        if os.path.isfile(os.path.join(candidate, "config.json")):
            return candidate
    return os.path.join(MODEL_DIR, name)


def _ensure_downloaded(repo_id: str, revision: str) -> str:
    path = _local_model_dir(repo_id, revision)
    if os.path.isfile(os.path.join(path, "model.safetensors")):
        return path
    from huggingface_hub import snapshot_download

    commit = REVISIONS[revision]
    log.info("Downloading %s@%s (commit %s) to %s", repo_id, revision, commit, path)
    snapshot_download(
        repo_id=repo_id,
        revision=commit,
        local_dir=path,
        allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt", "*.model"],
    )
    return path


def _raise_recompile_limit(minimum: int = 64) -> None:
    """Keep the model's compiled FlexAttention from falling back to eager.

    The remote code wraps flex_attention in torch.compile. Every new dtype,
    batch size or model revision in a long-lived ComfyUI process adds a
    recompile; past dynamo's default limit (8) flex_attention runs its eager
    math path, which materializes the full attention matrix and needs tens of
    GB. Raising the limit keeps it on the fused kernel.

    Dynamo config is context-local in recent PyTorch and ComfyUI may run each
    node call on a different worker thread, so this runs before every
    generate call, not once at load time.
    """
    import torch._dynamo.config as dynamo_config

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dynamo_config, name) and getattr(dynamo_config, name) < minimum:
            setattr(dynamo_config, name, minimum)


def _attach_tokenizer(model, path: str) -> None:
    """Make sure the model's lazily loaded tokenizer works on transformers 4.x too.

    The Hub tokenizer_config.json names `TokenizersBackend`, a transformers 5
    class, while ComfyUI only requires transformers>=4.50. The model only needs
    encode() and token/id lookups, which the plain fast tokenizer built from
    tokenizer.json provides identically.
    """
    try:
        model._get_tokenizer()
        return
    except ValueError as exc:
        if "TokenizersBackend" not in str(exc):
            raise
    from transformers import PreTrainedTokenizerFast

    log.info("transformers<5 detected: loading the Falcon Perception tokenizer from tokenizer.json")
    model._tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(path, "tokenizer.json"))


class FalconPerceptionLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "revision": (list(REVISIONS), {
                    "default": "main",
                    "tooltip": "main = released model. 19-08-2026 = RL post-trained revision with better recall on crowded scenes.",
                }),
                "precision": (list(DTYPES), {
                    "default": "bfloat16",
                    "tooltip": "bfloat16: about 4 GB peak VRAM and fastest. float32: about 8 GB peak and slower.",
                }),
                "compile": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "torch.compile the whole model. Adds compile time to the first run.",
                }),
            },
        }

    RETURN_TYPES = (FP_MODEL_TYPE,)
    RETURN_NAMES = ("fp_model",)
    FUNCTION = "load"
    CATEGORY = "Falcon Perception"
    DESCRIPTION = "Downloads (first run) and loads Falcon Perception from Hugging Face."

    def load(self, revision: str, precision: str, compile: bool):
        from transformers import AutoModelForCausalLM

        _raise_recompile_limit()
        path = _ensure_downloaded(REPO_ID, revision)
        dtype = DTYPES[precision]
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
        # Stays off the GPU until the Segment node asks ComfyUI to load it.
        offload_device = mm.unet_offload_device()
        model = model.to(device=offload_device, dtype=dtype).eval()
        _attach_tokenizer(model, path)
        patcher = FalconPerceptionPatcher(
            FalconPerception(model), load_device=mm.get_torch_device(), offload_device=offload_device,
        )
        return (FalconPerceptionHandle(patcher, REPO_ID, revision, dtype, compile),)


class FalconPerceptionSegment:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fp_model": (FP_MODEL_TYPE,),
                "image": ("IMAGE",),
                "query": ("STRING", {
                    "default": "person",
                    "multiline": False,
                    "tooltip": "What to segment, in plain words: 'cat', 'the red car on the left', 'people wearing hats'. All matching instances are returned.",
                }),
                "max_instances": ("INT", {
                    "default": 0, "min": 0, "max": 500,
                    "tooltip": "Keep at most this many instances after sorting. 0 keeps all.",
                }),
                "sort_by": (list(SORT_MODES), {"default": "model order"}),
                "mask_threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05,
                    "tooltip": "Lower grows masks, higher shrinks them.",
                }),
                "max_image_size": ("INT", {
                    "default": MAX_IMAGE_SIDE, "min": 256, "max": MAX_IMAGE_SIDE, "step": 32,
                    "tooltip": "The image is resized so its long side is at most this before inference. Masks are returned at full input resolution.",
                }),
                "crop_factor": ("FLOAT", {
                    "default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1,
                    "tooltip": "SEGS output only: how much context around each instance a detailer gets.",
                }),
                "keep_model_loaded": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "On keeps the model in VRAM until ComfyUI needs the space for another model. Off frees the VRAM right after the run.",
                }),
            },
        }

    RETURN_TYPES = ("MASK", "MASK", "IMAGE", "SEGS", "STRING", "INT")
    RETURN_NAMES = ("mask", "instance_masks", "preview", "segs", "boxes_json", "count")
    OUTPUT_TOOLTIPS = (
        "Union of all kept instances, one mask per input image.",
        "One mask per kept instance (all images in order). A single empty mask if nothing was found.",
        "Input image with masks, boxes and instance indices drawn on it.",
        "Impact Pack SEGS for the first image (for FaceDetailer / Detailer (SEGS) and other SEGS nodes).",
        "JSON list per image: width, height, query and each instance's box_xyxy (pixels) and mask_area.",
        "Total number of kept instances across the batch.",
    )
    FUNCTION = "segment"
    CATEGORY = "Falcon Perception"
    DESCRIPTION = "Open-vocabulary instance segmentation from a text query."

    def segment(
        self,
        fp_model: FalconPerceptionHandle,
        image: torch.Tensor,
        query: str,
        max_instances: int,
        sort_by: str,
        mask_threshold: float,
        max_image_size: int,
        crop_factor: float,
        keep_model_loaded: bool,
    ):
        query = query.strip()
        if not query:
            raise ValueError("Falcon Perception: the query is empty. Describe what to segment, e.g. 'person'.")

        batch, height, width = image.shape[0], image.shape[1], image.shape[2]
        # Evicts other models if needed, so the weights and the working memory both fit.
        mm.load_models_gpu([fp_model.patcher], memory_required=estimate_inference_memory(
            min(batch, BATCH_CHUNK), height, width, max_image_size, fp_model.dtype.itemsize,
        ))
        model = fp_model.model

        pils = [comfy_image_to_pil(image[b]) for b in range(batch)]
        pbar = comfy.utils.ProgressBar(batch)
        raw: list[list[dict]] = []
        _raise_recompile_limit()
        try:
            for start in range(0, batch, BATCH_CHUNK):
                mm.throw_exception_if_processing_interrupted()
                chunk = pils[start:start + BATCH_CHUNK]
                raw.extend(model.generate(
                    chunk,
                    [query] * len(chunk),
                    min_dimension=min(256, max_image_size),
                    max_dimension=max_image_size,
                    compile=fp_model.compile,
                    segm_threshold=mask_threshold,
                ))
                pbar.update(len(chunk))
        finally:
            if not keep_model_loaded:
                others = [m for m in mm.current_loaded_models if m.model is not fp_model.patcher]
                mm.free_memory(1e30, fp_model.patcher.load_device, keep_loaded=others)

        per_image = [
            select_instances(build_instances(dets, width, height), sort_by, max_instances)
            for dets in raw
        ]

        union = torch.from_numpy(np.stack([union_mask(inst, height, width) for inst in per_image]))
        flat = [inst["mask"] for insts in per_image for inst in insts]
        if flat:
            instance_masks = torch.from_numpy(np.stack(flat).astype(np.float32))
        else:
            instance_masks = torch.zeros((1, height, width), dtype=torch.float32)
        preview = torch.from_numpy(np.stack([
            render_preview(pil, insts, query) for pil, insts in zip(pils, per_image)
        ]))
        segs = ((height, width), build_segs(image[0], per_image[0], query, crop_factor))
        boxes_json = instances_to_json(per_image, query, [(height, width)] * batch)
        count = sum(len(insts) for insts in per_image)
        return (union, instance_masks, preview, segs, boxes_json, count)


NODE_CLASS_MAPPINGS = {
    "FalconPerceptionLoader": FalconPerceptionLoader,
    "FalconPerceptionSegment": FalconPerceptionSegment,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FalconPerceptionLoader": "Falcon Perception Loader",
    "FalconPerceptionSegment": "Falcon Perception Segment",
}
