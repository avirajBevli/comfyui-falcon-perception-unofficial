# Falcon Perception for ComfyUI

> **Unofficial wrapper.** This node pack is a community project and is not maintained by TII. The official model is [tiiuae/Falcon-Perception](https://huggingface.co/tiiuae/Falcon-Perception) on Hugging Face.

Segment every object that matches a text query, in one model, and feed the masks to inpainting, detailers or compositing.

[Falcon Perception](https://huggingface.co/tiiuae/Falcon-Perception) is a 1B-parameter open-vocabulary detection and segmentation model from TII, released under Apache 2.0.
It replaces the usual two-model chain (Grounding DINO or Florence-2 for boxes, then SAM for masks): one query such as `the red car on the left` or `people wearing hats` returns every matching instance with a box and a full-resolution mask.

## Nodes

### Falcon Perception Loader
Downloads the model on first use into `ComfyUI/models/falcon_perception/` and loads it into RAM. It moves to the GPU when a Segment node runs.

| Input | Meaning |
|---|---|
| `revision` | `main` is the released model. `19-08-2026` is the RL post-trained revision with better recall in crowded scenes (same architecture). |
| `precision` | `bfloat16` (default, about 4 GB peak VRAM, about 1 s per image on an A100) or `float32` (about 8 GB peak, about 4 s per image). |
| `compile` | `torch.compile` the whole model. Adds compile time to the first run. |

The first run after loading takes 30 to 50 seconds while Triton builds the attention kernels. Later runs are fast.

### Falcon Perception Segment

| Input | Meaning |
|---|---|
| `query` | What to segment, in plain words. One expression per node; every matching instance is returned. |
| `max_instances` | Keep at most this many instances after sorting. `0` keeps all. |
| `sort_by` | `model order`, `largest first`, `left to right` or `top to bottom`. With `max_instances = 1` this picks, for example, the largest match. |
| `mask_threshold` | Lower grows masks, higher shrinks them. Default 0.5. |
| `max_image_size` | Long side of the image the model sees (256 to 1024). Masks always come back at the input resolution. |
| `crop_factor` | Context around each instance in the `segs` output, as in Impact Pack. |
| `keep_model_loaded` | On (default): the model stays in VRAM until ComfyUI needs the space for another model. Off: it leaves VRAM right after the run. |

| Output | Type | Meaning |
|---|---|---|
| `mask` | MASK | Union of the kept instances, one mask per input image. Feed it to inpainting (`VAE Encode (for Inpainting)`, `InpaintModelConditioning`, `Set Latent Noise Mask`). |
| `instance_masks` | MASK | One mask per kept instance. A single empty mask when nothing matches. |
| `preview` | IMAGE | The input with masks, boxes and instance indices drawn on it. |
| `segs` | SEGS | [Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) SEGS for the first image, ready for `Detailer (SEGS)`, `FaceDetailer`-style pipelines, `SEGS to MASK (combined)` and the other SEGS nodes. Impact Pack is not required unless you use this output. |
| `boxes_json` | STRING | Per image: width, height, query and each instance's `box_xyxy` (pixels) and `mask_area`. |
| `count` | INT | Number of kept instances across the batch. Useful for switching a workflow when nothing is found. |

Image batches are supported: each image is segmented with the same query.

## Install

**ComfyUI-Manager:** search for "Falcon Perception (unofficial)" (once published to the Comfy Registry).

**comfy-cli:**
```bash
comfy node install comfyui-falcon-perception-unofficial
```

**Manual:**
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/avirajBevli/comfyui-falcon-perception
pip install -r comfyui-falcon-perception/requirements.txt
```

The model weights (about 4 GB) download from Hugging Face on the first run. No Hugging Face account or token is needed.
Each revision is pinned to a fixed commit of the Hugging Face repo (`REVISIONS` in `nodes.py`). The model runs its own Python code from that repo, so pinning keeps a later change on the Hub from reaching your machine until a new version of this pack pins it.

To use a copy you already have, put it in `ComfyUI/models/falcon_perception/Falcon-Perception/` (or `Falcon-Perception-19-08-2026/` for the RL revision); `extra_model_paths.yaml` entries under `falcon_perception` are searched too. A copy you put there yourself is used as it is, without checking its commit.

## Requirements and limits

- NVIDIA GPU with CUDA. The model uses FlexAttention and Triton kernels, so it needs PyTorch 2.5 or newer and a working `triton` (on Windows, install `triton-windows`). Apple Silicon and CPU are not supported by this node yet.
- transformers 4.50 or newer (ComfyUI's own minimum). The model's Hub tokenizer config targets transformers 5; on 4.x the loader builds the same tokenizer from `tokenizer.json` instead.
- Tested on ComfyUI at commit `459abce` (December 2026) with PyTorch 2.14.1 (CUDA 13.0), transformers 5.27 and an A100, alongside Impact Pack 9.5.
- ComfyUI manages the model's VRAM: it unloads other models to make room for Falcon Perception and unloads Falcon Perception when another model needs the space. The model always moves as a whole, so `--lowvram` does not split it between GPU and CPU.
- Images only. There is no video tracking; on a video batch every frame is segmented independently.
- Masks are binary (no soft alpha edge). For hair-level cut-outs, refine the mask with a matting node such as BiRefNet.
- No per-instance confidence score: the model decides presence itself and returns nothing when the object is absent.

## Example workflows

Two workflows ship in [`example_workflows/`](example_workflows). In ComfyUI, open them from **Templates**, under this pack's folder name (`comfyui-falcon-perception-unofficial` when installed from the registry, `comfyui-falcon-perception` for a git clone), or drag the JSON file onto the canvas. Both start from ComfyUI's bundled `example.png`.

| Workflow | What it does | Extra models |
|---|---|---|
| `falcon_perception_segment` | Segments "the pink dress" and shows the preview overlay, the union mask, the boxes JSON and the count. | None |
| `falcon_perception_inpaint` | Text-driven inpainting: Falcon Perception masks "the pink dress", `GrowMask` widens the mask, and an SD 1.5 checkpoint repaints only that region as a blue dress. | Any SD 1.5 checkpoint. The workflow names `v1-5-pruned-emaonly-fp16.safetensors`; pick yours in Load Checkpoint. |

![Text-driven inpainting: before and after](example_workflows/falcon_perception_inpaint.jpg)

## Tests

```bash
pip install pytest
pytest tests
```

The unit tests cover mask decoding, sorting, SEGS layout and preview rendering. They need neither ComfyUI nor a GPU.

The tests in `tests/test_model_management.py` check that ComfyUI can load and evict the model. They are skipped unless ComfyUI is on the path and a CUDA GPU is present:

```bash
PYTHONPATH=/path/to/ComfyUI pytest tests
```

### End-to-end tests

The scripts in `tests/e2e/` run the real model through a running ComfyUI server's HTTP API. They need a CUDA GPU, the model (downloaded on the first run), and network access for the test images. They use only the Python standard library.

Start ComfyUI with this node pack installed, then run:

```bash
python tests/e2e/run_e2e.py --url http://127.0.0.1:8188 --impact
```

This runs 24 segmentation workflows and checks the instance count of each: bf16 and fp32, both revisions, sorting and `max_instances`, an empty result, batches, `keep_model_loaded` off, and five image sizes in one server process. `--impact` also feeds the `segs` output to Impact Pack's `SegsToCombinedMask`, so leave it out if Impact Pack is not installed. The three COCO test images are downloaded to `~/.cache/comfyui-falcon-perception-e2e` and uploaded to ComfyUI's input folder.

To check that Falcon Perception and a diffusion model share the GPU, put an SD 1.5 checkpoint in `ComfyUI/models/checkpoints` and run:

```bash
python tests/e2e/vram_test.py --url http://127.0.0.1:8188 --ckpt v1-5-pruned-emaonly.safetensors
```

This runs the text-driven inpaint workflow four times, with `keep_model_loaded` off and on. To test a small GPU, start ComfyUI with `--reserve-vram` so it sees only a few GB free (for example `--reserve-vram 75` on an 80 GB card). Each script exits with the number of failed runs.

## Publishing to the Comfy Registry

The `[tool.comfy]` section of `pyproject.toml` holds the registry metadata. `PublisherId` must match a publisher created on https://registry.comfy.org. Then run `comfy node publish` from this folder.

## License

Apache 2.0, the same as the model. See `LICENSE` and `NOTICE`.
The PyTorch inference engine lives in [tiiuae/Falcon-Perception](https://github.com/tiiuae/Falcon-Perception).
