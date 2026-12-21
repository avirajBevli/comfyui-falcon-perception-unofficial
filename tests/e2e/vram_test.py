"""Check that Falcon Perception and a diffusion model can share the GPU.

Runs the text-driven inpaint workflow (Falcon Perception mask, then SD 1.5 inpainting)
on a running ComfyUI server, so both models need VRAM in one prompt. Each round runs twice;
the second run changes the query and seed, so Falcon Perception runs again after SD is loaded.
The rounds cover keep_model_loaded off and on.

    python tests/e2e/vram_test.py --url http://127.0.0.1:8188 --ckpt v1-5-pruned-emaonly.safetensors

To test a small GPU, start ComfyUI with --reserve-vram so it sees only a few GB free, for example
`--reserve-vram 75` on an 80 GB card, and look for "Requested to load FalconPerception" in the
server log: with keep_model_loaded on, it appears again in the second run when ComfyUI had to
move Falcon Perception off the GPU to make room for SD.

Uses example.png, which ships in ComfyUI's input folder. The exit code is the number of failed runs.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_api import ComfyClient, output_images  # noqa: E402


def inpaint_prompt(ckpt: str, query: str, seed: int, keep: bool) -> dict:
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
        "2": {"class_type": "FalconPerceptionLoader",
              "inputs": {"revision": "main", "precision": "bfloat16", "compile": False}},
        "3": {"class_type": "FalconPerceptionSegment", "inputs": {
            "fp_model": ["2", 0], "image": ["1", 0], "query": query, "max_instances": 0,
            "sort_by": "model order", "mask_threshold": 0.5, "max_image_size": 1024, "crop_factor": 3.0,
            "keep_model_loaded": keep}},
        "4": {"class_type": "GrowMask", "inputs": {"mask": ["3", 0], "expand": 8, "tapered_corners": True}},
        "5": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "6": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["5", 1], "text": "a girl in a blue dress, children's crayon drawing"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 1], "text": "blurry, photo, realistic"}},
        "8": {"class_type": "VAEEncodeForInpaint",
              "inputs": {"pixels": ["1", 0], "vae": ["5", 2], "mask": ["4", 0], "grow_mask_by": 6}},
        "9": {"class_type": "KSampler", "inputs": {
            "model": ["5", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0],
            "seed": seed, "steps": 25, "cfg": 7.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["5", 2]}},
        "11": {"class_type": "PreviewImage", "inputs": {"images": ["10", 0]}},
        "12": {"class_type": "PreviewAny", "inputs": {"source": ["3", 5]}},  # count
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server address")
    parser.add_argument("--ckpt", default="v1-5-pruned-emaonly.safetensors",
                        help="SD 1.5 checkpoint in ComfyUI/models/checkpoints")
    args = parser.parse_args()

    client = ComfyClient(args.url)
    runs = [(keep, query, seed) for keep in (False, True) for query, seed in (("the pink dress", 42), ("the dress", 43))]
    failures = 0
    for keep, query, seed in runs:
        name = f"inpaint '{query}', keep_model_loaded={keep}"
        start = time.time()
        ok, entry, error = client.run(inpaint_prompt(args.ckpt, query, seed, keep))
        seconds = time.time() - start
        if not ok:
            failures += 1
            print(f"FAIL  {name} ({seconds:.1f} s)\n{error}")
        elif int(entry["outputs"]["12"]["text"][0]) < 1 or not output_images(entry, "11"):
            failures += 1
            print(f"FAIL  {name}: no dress found or no image produced ({seconds:.1f} s)")
        else:
            print(f"ok    {name} ({seconds:.1f} s)")
    print(f"\n{len(runs) - failures}/{len(runs)} passed")
    return failures


if __name__ == "__main__":
    sys.exit(main())
