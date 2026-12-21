"""Small client for a running ComfyUI server, used by the end-to-end scripts in this folder.

Standard library only, so the scripts run with any Python 3.10+, not only ComfyUI's.
"""

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# COCO val2017 images used by the tests, with the file name they get in ComfyUI's input folder.
TEST_IMAGES = {
    "fp_e2e_cats.jpg": "http://images.cocodataset.org/val2017/000000039769.jpg",  # two cats, two remotes
    "fp_e2e_street.jpg": "http://images.cocodataset.org/val2017/000000000785.jpg",  # skier, one person
    "fp_e2e_people.jpg": "http://images.cocodataset.org/val2017/000000000872.jpg",  # people
}


class ComfyClient:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _request(self, path: str, data: bytes | None = None, headers: dict | None = None) -> dict:
        req = urllib.request.Request(self.url + path, data=data, headers=headers or {})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def get(self, path: str) -> dict:
        return self._request(path)

    def post(self, path: str, payload: dict) -> dict:
        return self._request(path, json.dumps(payload).encode(), {"Content-Type": "application/json"})

    def upload_image(self, path: Path, name: str) -> str:
        """Upload a file to ComfyUI's input folder and return the name LoadImage should use."""
        boundary = uuid.uuid4().hex
        body = b"".join([
            f'--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n".encode(),
            path.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode(),
        ])
        resp = self._request("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        return resp["name"]

    def run(self, prompt: dict, timeout: float = 900) -> tuple[bool, dict, str]:
        """Queue an API-format prompt and wait for it. Returns (success, history entry, error text)."""
        try:
            prompt_id = self.post("/prompt", {"prompt": prompt, "client_id": uuid.uuid4().hex})["prompt_id"]
        except urllib.error.HTTPError as e:
            return False, {}, "rejected: " + e.read().decode()[:2000]
        start = time.time()
        while time.time() - start < timeout:
            history = self.get(f"/history/{prompt_id}")
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "success":
                    return True, entry, ""
                errors = [m[1] for m in status.get("messages", []) if m[0] == "execution_error"]
                text = "\n".join(
                    f"{e.get('exception_message')}\n{''.join(e.get('traceback', []))[-3000:]}" for e in errors
                )
                return False, entry, text or f"status {status.get('status_str')}"
            time.sleep(0.5)
        return False, {}, f"timed out after {timeout:.0f} s"


def output_text(entry: dict, node_id: str) -> str:
    """Text shown by a PreviewAny node."""
    return str(entry["outputs"][node_id]["text"][0])


def output_images(entry: dict, node_id: str) -> list[str]:
    return [image["filename"] for image in entry.get("outputs", {}).get(node_id, {}).get("images", [])]


def prepare_test_images(client: ComfyClient, cache_dir: Path) -> None:
    """Download the COCO test images once and upload them to the server's input folder."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, url in TEST_IMAGES.items():
        local = cache_dir / name
        if not local.exists():
            print(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as r:
                local.write_bytes(r.read())
        client.upload_image(local, name)
