"""End-to-end check of the Falcon Perception nodes on a running ComfyUI server.

Sends 24 segmentation workflows through ComfyUI's HTTP API with the real model and checks
that each one succeeds and finds the expected number of instances. Covers bf16 and fp32,
both model revisions, sorting and max_instances, an empty result, batches (with and without
keep_model_loaded), and five image sizes in one server process (to catch torch.compile
recompile-limit failures).

    python tests/e2e/run_e2e.py --url http://127.0.0.1:8188 [--impact]

--impact also sends the SEGS output through Impact Pack's SegsToCombinedMask (needs Impact Pack).
The exit code is the number of failed workflows.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_api import ComfyClient, output_text, prepare_test_images  # noqa: E402

CATS, STREET, PEOPLE = "fp_e2e_cats.jpg", "fp_e2e_street.jpg", "fp_e2e_people.jpg"


def segment_prompt(image: str, query: str, *, precision="bfloat16", revision="main", keep=True, max_instances=0,
                   sort_by="model order", batch=1, size=1024, impact=False) -> dict:
    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "2": {"class_type": "FalconPerceptionLoader",
              "inputs": {"revision": revision, "precision": precision, "compile": False}},
        "3": {"class_type": "FalconPerceptionSegment", "inputs": {
            "fp_model": ["2", 0], "image": ["1", 0] if batch == 1 else ["9", 0], "query": query,
            "max_instances": max_instances, "sort_by": sort_by, "mask_threshold": 0.5, "max_image_size": size,
            "crop_factor": 3.0, "keep_model_loaded": keep}},
        "4": {"class_type": "PreviewImage", "inputs": {"images": ["3", 2]}},
        "5": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
        "6": {"class_type": "PreviewImage", "inputs": {"images": ["5", 0]}},
        "7": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 1]}},
        "8": {"class_type": "PreviewImage", "inputs": {"images": ["7", 0]}},
        "10": {"class_type": "PreviewAny", "inputs": {"source": ["3", 4]}},  # boxes_json
        "11": {"class_type": "PreviewAny", "inputs": {"source": ["3", 5]}},  # count
    }
    if batch > 1:
        prompt["9"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["1", 0], "amount": batch}}
    if impact:
        prompt["12"] = {"class_type": "SegsToCombinedMask", "inputs": {"segs": ["3", 3]}}
        prompt["13"] = {"class_type": "MaskToImage", "inputs": {"mask": ["12", 0]}}
        prompt["14"] = {"class_type": "PreviewImage", "inputs": {"images": ["13", 0]}}
    return prompt


def cases(impact: bool):
    """(name, prompt, check on the instance count, what the check expects)."""
    p = lambda *a, **k: segment_prompt(*a, impact=impact, **k)  # noqa: E731
    yield "cats bf16", p(CATS, "cat"), lambda n: n == 2, "2"
    yield "remote control, largest 1", p(CATS, "remote control", max_instances=1, sort_by="largest first"), \
        lambda n: n == 1, "1"
    yield "empty result", p(CATS, "giraffe"), lambda n: n == 0, "0"
    yield "people batch 3, unload after run", p(PEOPLE, "person", batch=3, keep=False), lambda n: n >= 3, ">= 3"
    yield "street fp32", p(STREET, "person", precision="float32"), lambda n: n >= 1, ">= 1"
    yield "cats RL revision", p(CATS, "cat", revision="19-08-2026"), lambda n: n == 2, "2"
    for size in (512, 768, 896, 384, 1024):
        for image, query in ((STREET, "person"), (PEOPLE, "person"), (CATS, "cat")):
            yield f"size {size}: {image} {query}", p(image, query, revision="19-08-2026", size=size), \
                lambda n: n >= 1, ">= 1"
    for batch in (2, 5):
        yield f"street batch {batch}", p(STREET, "person", batch=batch), lambda n, b=batch: n >= b, f">= {batch}"
    yield "back to main fp32", p(CATS, "cat", precision="float32"), lambda n: n == 2, "2"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server address")
    parser.add_argument("--impact", action="store_true", help="also run Impact Pack's SegsToCombinedMask")
    parser.add_argument("--images-dir", type=Path, default=Path.home() / ".cache" / "comfyui-falcon-perception-e2e",
                        help="where the COCO test images are downloaded")
    args = parser.parse_args()

    client = ComfyClient(args.url)
    prepare_test_images(client, args.images_dir)

    failures = 0
    for name, prompt, check, expected in cases(args.impact):
        start = time.time()
        ok, entry, error = client.run(prompt)
        seconds = time.time() - start
        if not ok:
            failures += 1
            print(f"FAIL  {name} ({seconds:.1f} s)\n{error}")
            continue
        count = int(output_text(entry, "11"))
        if check(count):
            print(f"ok    {name}: {count} found ({seconds:.1f} s)")
        else:
            failures += 1
            print(f"FAIL  {name}: {count} found, expected {expected} ({seconds:.1f} s)")
    total = sum(1 for _ in cases(args.impact))
    print(f"\n{total - failures}/{total} passed")
    return failures


if __name__ == "__main__":
    sys.exit(main())
